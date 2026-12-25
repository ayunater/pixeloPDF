"""App-owned rebuilds and deletions for the derived indexes.

These operations back both the Settings buttons and the ``pixeloPDF`` command
line, so they never assume the caller's working directory or a source checkout.
Inputs are only the PDFs the app knows about:

* the bundled corpus manifest (``data/sources.json``) and its PDFs in the
  installed bundle, and
* PDFs recorded in ``index/library.json`` (the copies saved under
  ``index/uploads`` or the original path the user added them from).

A PDF that was moved or is not shipped (for example a non-redistributable
chapter) is reported as skipped instead of aborting the whole rebuild. Derived
files always land in the writable app index (``src.paths``).
"""

from __future__ import annotations

import json
import os
import secrets
import shutil
import time
import uuid
from pathlib import Path

from src import embed, library, paths, settings, vision_env
from src.chunker import chunk_document, index_path, parse_pages, write_jsonl
from src.corpus import load_sources, select_pages
from src.loader import PdfError, doc_id_for, load_pdf
from src.visual import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_DPI,
    DEFAULT_MODEL,
    ColSmolEmbedder,
    VisualError,
    VisualUnavailable,
    build_document,
)

log = __import__("logging").getLogger(__name__)


class RebuildError(Exception):
    """A rebuild or delete that could not be completed."""


class RebuildCancelled(Exception):
    """The user asked a running rebuild to stop."""


def _report(progress, stage: str, done: int, total: int, message: str = "") -> None:
    if progress is not None:
        progress(
            {
                "stage": stage,
                "done": int(done),
                "total": int(total),
                "percent": int(round(100 * done / total)) if total else 0,
                "message": message,
            }
        )


def pdf_targets() -> tuple[list[dict], list[dict]]:
    """Every PDF this app can rebuild from, plus the ones it cannot find."""
    targets: list[dict] = []
    missing: list[dict] = []
    seen: set[str] = set()

    try:
        sources = load_sources(paths.sources_file())
    except (OSError, ValueError, KeyError, TypeError) as exc:
        sources = []
        missing.append(
            {"doc_id": "", "path": str(paths.sources_file()), "reason": f"manifest unreadable: {exc}"}
        )

    for source in sources:
        pdf = paths.pdfs_dir() / source.file
        doc_id = doc_id_for(Path(source.file))
        if not pdf.is_file():
            missing.append(
                {
                    "doc_id": doc_id,
                    "path": str(pdf),
                    "reason": "bundled PDF is not present",
                }
            )
            continue
        targets.append(
            {
                "pdf": pdf,
                "doc_id": doc_id,
                "pages": str(source.pages or ""),
                "origin": "bundled",
            }
        )
        seen.add(doc_id)

    try:
        registry = library.read_registry()
    except library.LibraryError as exc:
        registry = {}
        missing.append(
            {"doc_id": "", "path": str(library.registry_file()), "reason": str(exc)}
        )
    for doc_id, entry in sorted(registry.items()):
        if doc_id in seen:
            continue
        raw_path = str(entry.get("path") or "")
        pdf = library.entry_path(entry)
        if pdf is None:
            missing.append(
                {
                    "doc_id": doc_id,
                    "path": raw_path or "(no recorded path)",
                    "reason": "added PDF is not on disk (moved or removed)",
                }
            )
            continue
        pages = str(entry.get("pages") or "")
        if pages.strip().lower() == "all":
            pages = ""
        targets.append(
            {
                "pdf": pdf,
                "doc_id": doc_id,
                "pages": pages,
                "origin": "added",
            }
        )
        seen.add(doc_id)
    return targets, missing


def _swap_text_index(staged_chunks: Path, staged_vectors: Path) -> None:
    """Swap staged chunks and vectors into the live index, keeping a rollback.

    The old folders are moved aside first and only deleted after both new
    folders are in place, so a failed swap restores the index that was live
    before the rebuild started.
    """
    index_root = staged_chunks.parent.parent
    backup = index_root / f".text-old-{secrets.token_hex(4)}"
    pairs = [
        (staged_chunks, paths.chunks_dir()),
        (staged_vectors, paths.vectors_dir()),
    ]
    moved: list[tuple[Path, Path | None]] = []
    try:
        backup.mkdir(parents=True, exist_ok=True)
        for position, (source, target) in enumerate(pairs):
            target.parent.mkdir(parents=True, exist_ok=True)
            old = None
            if target.exists():
                old = backup / f"{position}-{target.name}"
                os.replace(target, old)
            moved.append((target, old))
            if source.exists():
                os.replace(source, target)
    except OSError as exc:
        for target, old in reversed(moved):
            if target.exists():
                shutil.rmtree(target, ignore_errors=True)
            if old is not None and old.exists():
                os.replace(old, target)
        raise RebuildError(f"cannot swap the text index: {exc}") from exc
    finally:
        shutil.rmtree(backup, ignore_errors=True)


def rebuild_text(
    *,
    model: str | None = None,
    batch_size: int = 128,
    progress=None,
    cancel=None,
    force: bool = True,
    quiet: bool = True,
) -> dict:
    """Re-chunk every available PDF and embed all chunk files with the chosen model."""
    started = time.perf_counter()

    def check_cancel() -> None:
        if cancel is not None and cancel.is_set():
            raise RebuildCancelled("text rebuild cancelled")

    targets, missing = pdf_targets()
    index_root = paths.index_dir()
    index_root.mkdir(parents=True, exist_ok=True)
    staging = index_root / f".text-rebuild-{uuid.uuid4().hex[:10]}"
    staged_chunks = staging / "chunks"
    staged_vectors = staging / "vectors"
    staged_chunks.mkdir(parents=True, exist_ok=True)
    written: list[str] = []
    skipped = list(missing)

    try:
        for position, target in enumerate(targets, start=1):
            check_cancel()
            _report(progress, "chunks", position - 1, len(targets), target["doc_id"])
            pdf = Path(target["pdf"])
            try:
                document = load_pdf(pdf)
                selected = (
                    select_pages(document, target["pages"])
                    if target["pages"]
                    else list(document.pages)
                )
                chunks = chunk_document(document, pages=selected)
            except (PdfError, ValueError, OSError) as exc:
                skipped.append(
                    {"doc_id": target["doc_id"], "path": str(pdf), "reason": str(exc)}
                )
                _report(progress, "chunks", position, len(targets), target["doc_id"])
                continue
            if not chunks:
                skipped.append(
                    {
                        "doc_id": target["doc_id"],
                        "path": str(pdf),
                        "reason": "no extractable text on the selected pages",
                    }
                )
                _report(progress, "chunks", position, len(targets), target["doc_id"])
                continue
            write_jsonl(chunks, index_path(document, root=staged_chunks))
            written.append(target["doc_id"])
            _report(progress, "chunks", position, len(targets), target["doc_id"])

        chunk_files = sorted(staged_chunks.glob("*.jsonl"))
        if not chunk_files:
            raise RebuildError(
                "no PDFs with extractable text are available to rebuild; "
                + "; ".join(
                    f"{item['doc_id'] or item['path']}: {item['reason']}"
                    for item in skipped[:3]
                )
            )

        # Without --force, start the staged vectors from the live ones for the
        # same chunk files. embed.build_all then skips any document whose
        # chunks, model and prefix are unchanged and only embeds the rest.
        staged_vectors.mkdir(parents=True, exist_ok=True)
        live_vectors = paths.vectors_dir()
        if not force and live_vectors.is_dir():
            for chunk_file in chunk_files:
                existing = live_vectors / f"{chunk_file.stem}.npz"
                if existing.is_file():
                    shutil.copy2(existing, staged_vectors / existing.name)

        _report(progress, "embedding", 0, len(chunk_files), "starting text embeddings")

        def on_document(done, total, doc, status, index, error) -> None:
            check_cancel()
            label = doc if error is None else f"{doc}: {error}"
            _report(progress, "embedding", done, total, label)

        try:
            summary = embed.build_all(
                out_dir=staged_vectors,
                chunks_dir=staged_chunks,
                force=force,
                model=model,
                batch_size=batch_size,
                quiet=quiet,
                on_document=on_document,
            )
        except embed.EmbedError as exc:
            raise RebuildError(str(exc)) from exc
        check_cancel()
        _swap_text_index(staged_chunks, staged_vectors)
    finally:
        shutil.rmtree(staging, ignore_errors=True)

    return {
        "kind": "text",
        "chunks_written": len(written),
        "documents": written,
        "skipped": skipped,
        "summary": summary,
        "model": summary.get("model"),
        "seconds": round(time.perf_counter() - started, 1),
    }


def _page_count(pdf: Path) -> int:
    import pymupdf

    with pymupdf.open(str(pdf)) as document:
        return int(document.page_count)


def rebuild_visual(
    *,
    model: str | None = None,
    device: str | None = None,
    dpi: int = DEFAULT_DPI,
    batch_size: int = DEFAULT_BATCH_SIZE,
    progress=None,
    cancel=None,
) -> dict:
    """Rebuild the page-image index into a staged folder, then swap it in.

    A failure, cancellation or missing vision runtime leaves the existing
    page-image index untouched. Existing folders are kept only when their model
    matches the new selection and the source PDF could not be rebuilt.
    """
    started = time.perf_counter()
    model_name = (model or str(settings.get("vision_model") or "") or DEFAULT_MODEL).strip()
    device_name = (device or str(settings.get("vision_device") or "") or "auto").strip()
    targets, missing = pdf_targets()
    planned: list[dict] = []
    skipped = list(missing)
    total_pages = 0
    for target in targets:
        pdf = Path(target["pdf"])
        try:
            count = _page_count(pdf)
            pages = (
                parse_pages(target["pages"], count)
                if target["pages"]
                else list(range(1, count + 1))
            )
        except Exception as exc:
            skipped.append(
                {"doc_id": target["doc_id"], "path": str(pdf), "reason": str(exc)}
            )
            continue
        if not pages:
            skipped.append(
                {"doc_id": target["doc_id"], "path": str(pdf), "reason": "no pages selected"}
            )
            continue
        planned.append({**target, "pages_list": pages, "page_count": count})
        total_pages += len(pages)

    if not planned:
        raise RebuildError(
            "no PDFs are available to rebuild page images; "
            + "; ".join(
                f"{item['doc_id'] or item['path']}: {item['reason']}" for item in skipped[:3]
            )
        )

    visual_root = paths.visual_dir()
    visual_root.parent.mkdir(parents=True, exist_ok=True)
    staging = visual_root.parent / f".visual-rebuild-{uuid.uuid4().hex[:10]}"
    staging.mkdir(parents=True, exist_ok=True)
    embedder = ColSmolEmbedder(model_name, device=device_name)
    built: list[str] = []
    failed: list[dict] = []
    done_pages = 0

    def check_cancel() -> None:
        if cancel is not None and cancel.is_set():
            raise RebuildCancelled("page-image rebuild cancelled")

    try:
        _report(progress, "visual", 0, total_pages, f"loading {model_name}")
        for target in planned:
            check_cancel()
            pdf = Path(target["pdf"])
            pages = target["pages_list"]

            def page_progress(page, total, seconds, doc_id=target["doc_id"]) -> None:
                nonlocal done_pages
                check_cancel()
                done_pages += 1
                _report(
                    progress,
                    "visual",
                    done_pages,
                    total_pages,
                    f"{doc_id} p{page}",
                )

            try:
                summary = build_document(
                    pdf,
                    doc_id=target["doc_id"],
                    pages=pages,
                    dpi=dpi,
                    root=staging,
                    batch_size=batch_size,
                    force=True,
                    embedder=embedder,
                    progress=page_progress,
                )
            except VisualUnavailable:
                raise
            except VisualError as exc:
                # A single broken PDF must not drop the old index for the rest.
                failed.append(
                    {"doc_id": target["doc_id"], "path": str(pdf), "reason": str(exc)}
                )
                log.warning("page-image rebuild skipped %s: %s", target["doc_id"], exc)
                continue
            built.append(target["doc_id"])

        check_cancel()
        if not built and failed:
            raise RebuildError(
                "no page-image documents could be rebuilt: "
                + "; ".join(f"{item['doc_id']}: {item['reason']}" for item in failed[:3])
            )

        # Preserve vectors for documents whose PDF is unavailable only when
        # they were built with the same model, so the index stays consistent.
        built_ids = set(built)
        if visual_root.is_dir():
            for existing in sorted(path for path in visual_root.iterdir() if path.is_dir()):
                doc_id = existing.name
                if doc_id in built_ids:
                    continue
                meta_file = existing / "meta.json"
                try:
                    meta = json.loads(meta_file.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    meta = {}
                # Keep old vectors for a document we could not rebuild only
                # when they already use the selected model; old-model folders
                # must not be mixed into the new index.
                if meta.get("model") == model_name:
                    shutil.copytree(existing, staging / doc_id, dirs_exist_ok=True)

        backup = visual_root.with_name(f".visual-old-{secrets.token_hex(4)}")
        if visual_root.exists():
            os.replace(visual_root, backup)
        try:
            os.replace(staging, visual_root)
        except Exception:
            if backup.exists() and not visual_root.exists():
                os.replace(backup, visual_root)
            raise
        if backup.exists():
            shutil.rmtree(backup, ignore_errors=True)
    except RebuildCancelled:
        raise
    except RebuildError:
        raise
    except VisualUnavailable as exc:
        raise RebuildError(str(exc)) from exc
    except VisualError as exc:
        raise RebuildError(str(exc)) from exc
    except OSError as exc:
        raise RebuildError(f"cannot swap the page-image index: {exc}") from exc
    finally:
        embedder.close()
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)

    return {
        "kind": "visual",
        "model": model_name,
        "documents": built,
        "pages": sum(
            len(target["pages_list"])
            for target in planned
            if target["doc_id"] in set(built)
        ),
        "skipped": skipped,
        "failed": failed,
        "seconds": round(time.perf_counter() - started, 1),
    }


def delete_text_index() -> dict:
    """Delete saved text chunks and vectors. The PDFs and library list stay."""
    removed = 0
    freed = 0
    for folder in (paths.chunks_dir(), paths.vectors_dir()):
        if not folder.is_dir():
            continue
        for item in sorted(folder.rglob("*"), reverse=True):
            try:
                if item.is_file() or item.is_symlink():
                    freed += item.stat().st_size
                    item.unlink()
                    removed += 1
                elif item.is_dir():
                    item.rmdir()
            except OSError:
                pass
        try:
            folder.rmdir()
        except OSError:
            pass
    return {
        "kind": "text",
        "deleted": True,
        "removed_files": removed,
        "freed_bytes": freed,
        "path": str(paths.chunks_dir().parent),
    }


def delete_visual_index() -> dict:
    """Delete saved page-image patch vectors."""
    target = paths.visual_dir()
    freed = 0
    if target.is_dir():
        for item in target.rglob("*"):
            if item.is_file():
                try:
                    freed += item.stat().st_size
                except OSError:
                    pass
        shutil.rmtree(target)
    return {
        "kind": "visual",
        "deleted": True,
        "freed_bytes": freed,
        "path": str(target),
    }


def delete_cache() -> dict:
    """Delete the app-owned Hugging Face cache (never an external folder)."""
    try:
        result = vision_env.delete_app_cache()
    except (ValueError, OSError) as exc:
        raise RebuildError(str(exc)) from exc
    return {"kind": "cache", **result}
