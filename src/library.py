"""Add a PDF to the index without editing the curated corpus manifest.

`data/sources.json` describes the eight documents the report is about. A user's
own PDF does not belong there: the corpus should keep describing the report's
data even after someone drops a file into the app. So user documents are added
through this module instead:

    python -m src.library add "C:\\Users\\me\\paper.pdf"
    python -m src.library list
    python -m src.library remove my-paper
    python -m src.chat --doc my-paper

What `add` does, in order:

1. load the PDF (the loader raises a human-readable error for a bad file);
2. refuse if another PDF already owns the same ``doc_id`` with different bytes,
   because two documents with one id would merge silently in search;
3. chunk all pages (or ``--pages``), and refuse a document with no text layer;
4. write ``index/chunks/<sha>.jsonl`` and build its vectors, reusing the same
   hash cache as the corpus;
5. record the source path in ``index/library.json`` so the UI can reopen it.

Nothing is copied: the index refers to the file where it already lives. If the
file moves, search still works (the chunks are saved) but page rendering later
will not; re-add it from the new location.

Scope stays the same as the rest of the project: PDFs with a text layer. A
scanned PDF is reported, not OCR'd.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from src import embed, paths
from src.chunker import chunk_document, index_path, write_jsonl
from src.corpus import select_pages
from src.loader import Document, PdfError, load_pdf
from src.visual import VisualError, VisualUnavailable


class LibraryError(Exception):
    """A file that cannot be added, or a registry that cannot be read."""


def registry_file(root: str | Path | None = None) -> Path:
    base = Path(root) if root is not None else paths.index_dir()
    return base / "library.json"


def read_registry(root: str | Path | None = None) -> dict[str, dict]:
    path = registry_file(root)
    if not path.is_file():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise LibraryError(f"{path.name} is not readable: {exc}") from exc
    documents = raw.get("documents", {})
    if not isinstance(documents, dict):
        raise LibraryError(f"{path.name} has no 'documents' object")
    return documents


def entry_path(entry: dict) -> Path | None:
    """The PDF on disk for a registry entry, or ``None`` when it moved away.

    Uploaded PDFs are saved under the app's ``index/uploads`` folder and that
    folder can change (for example when the user data folder is migrated to a
    new app name). When the recorded path is gone, a file with the same name in
    the current uploads folder is the document the entry describes. A PDF the
    user added from elsewhere is never searched for by name outside that folder.
    """
    raw = str(entry.get("path") or "").strip()
    if not raw:
        return None
    candidate = Path(raw).expanduser()
    if candidate.is_file():
        return candidate
    name = candidate.name
    if name:
        try:
            local = paths.uploads_dir() / name
        except OSError:
            local = None
        if local is not None and local.is_file():
            return local
    return None


def write_registry(documents: dict[str, dict], root: str | Path | None = None) -> Path:
    path = registry_file(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(
        json.dumps({"documents": documents}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)
    return path


def document_conflict(document: Document, chunks_root: str | Path | None = None) -> Path | None:
    """The chunk file of a *different* PDF that already uses this doc_id."""
    root = Path(chunks_root) if chunks_root is not None else paths.chunks_dir()
    own = f"{document.sha256[:12]}.jsonl"
    for chunk_file in sorted(root.glob("*.jsonl")):
        if chunk_file.name == own:
            continue
        for record in embed.read_chunks(chunk_file):
            if record.get("doc_id") == document.doc_id:
                return chunk_file
    return None


def _visual_root(
    visual,
    root: str | Path | None = None,
) -> Path:
    if root is not None:
        return Path(root)
    if visual is not None:
        resolver = getattr(visual, "root", None)
        if callable(resolver):
            return Path(resolver())
    return paths.visual_dir()


def _restore_files(snapshot: dict[Path, bytes | None]) -> None:
    for path, data in snapshot.items():
        try:
            if data is None:
                path.unlink(missing_ok=True)
            else:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(data)
        except OSError:
            pass


def add_pdf(
    source: str | Path,
    *,
    pages: str = "",
    force: bool = False,
    chunks_root: str | Path | None = None,
    vectors_root: str | Path | None = None,
    registry_root: str | Path | None = None,
    visual_root: str | Path | None = None,
    visual=None,
    progress=None,
    visual_progress=None,
) -> tuple[Document, int, str]:
    """Index one PDF and record where it came from. Returns (document, chunks, status).

    Text vectors are built first, then the selected pages are encoded for
    page-image retrieval (ColSmol) when a user-managed vision interpreter is
    available. If the vision runtime is unavailable the PDF is still added as a
    text-only document and the registry records why page images were skipped.
    Any other page-image build failure rolls the whole upload back. ``visual``
    can be a ``VisualService`` (or test fake); without one the default service
    is used.
    """
    source = Path(source).expanduser()
    if not source.is_file():
        raise LibraryError(f"no such file: {source}")
    if source.suffix.lower() != ".pdf":
        raise LibraryError(f"not a PDF: {source.name}")

    document = load_pdf(source)  # raises PdfError with a readable message

    conflict = document_conflict(document, chunks_root)
    if conflict is not None:
        raise LibraryError(
            f"the document id {document.doc_id!r} is already used by {conflict.name} "
            f"for a different PDF; rename {source.name} and add it again"
        )

    selected = select_pages(document, pages)
    chunks = chunk_document(document, pages=selected)
    if not chunks:
        empty = [page.number for page in selected if page.is_empty]
        detail = f" ({len(empty)} of {len(selected)} pages have no text layer)" if empty else ""
        raise LibraryError(
            f"{source.name} has no extractable text{detail}; "
            "scanned PDFs are out of scope (see README)"
        )

    chunk_file = index_path(document, root=chunks_root)
    vector_file = embed.vectors_path(chunk_file, out_dir=vectors_root)
    # Keep any files a previous add of the same PDF produced, so a failed or
    # cancelled rebuild restores the earlier working text index.
    text_snapshot = {
        path: path.read_bytes() if path.is_file() else None
        for path in (chunk_file, vector_file)
    }
    chunk_file = write_jsonl(chunks, chunk_file)
    try:
        vector_index, status = embed.build_file(
            chunk_file,
            out_dir=vectors_root,
            force=force,
            progress=progress,
        )
    except Exception:
        # A cancelled or failed embedding must not leave an orphan chunk file
        # behind; vectors are only written once every batch succeeded.
        _restore_files(text_snapshot)
        raise

    target_root = _visual_root(visual, visual_root)
    service = visual
    if service is None:
        from src.retrieval import VisualService

        service = VisualService(root=target_root)

    stage_root: Path | None = None
    summary: dict | None = None
    visual_unavailable: str | None = None
    target_folder = target_root / document.doc_id
    backup: Path | None = None
    try:
        try:
            paths.ensure(target_root)
            stage_root = Path(
                tempfile.mkdtemp(prefix=".visual-stage-", dir=str(target_root.parent))
            )
            existing = target_folder
            if existing.is_dir() and not force:
                shutil.copytree(existing, stage_root / document.doc_id)

            visual_done = 0

            def report(page: int, total: int, seconds: float) -> None:
                nonlocal visual_done
                visual_done += 1
                if visual_progress is not None:
                    visual_progress(visual_done, int(total))

            if visual_progress is not None:
                # Announce the image stage before the model loads and the
                # first batch encodes, so the UI shows both embeddings:
                # text finished, page images starting at 0.
                visual_progress(0, len(selected))
            summary = service.build(
                source,
                doc_id=document.doc_id,
                pages=[page.number for page in selected],
                progress=report,
                force=force,
                root=stage_root,
            )
            if summary.get("stopped"):
                raise VisualError("page-image indexing stopped before all pages were encoded")
            built_folder = stage_root / document.doc_id
            if not (built_folder / "meta.json").is_file():
                raise VisualError("the page-image builder wrote no document metadata")
            backup = stage_root / "_previous"
            if target_folder.exists():
                os.replace(target_folder, backup)
            try:
                os.replace(built_folder, target_folder)
            except Exception:
                if backup.exists() and not target_folder.exists():
                    os.replace(backup, target_folder)
                raise
        except VisualUnavailable as exc:
            # The user has not set up a vision interpreter yet (or removed it):
            # keep the text index and record that page images were skipped.
            visual_unavailable = str(exc)
            summary = None
        except VisualError as exc:
            _restore_files(text_snapshot)
            raise LibraryError(f"page-image indexing failed: {exc}") from exc
        except Exception:
            _restore_files(text_snapshot)
            raise

        invalidate = getattr(service, "invalidate", None)
        if callable(invalidate):
            invalidate()

        try:
            if visual_unavailable is not None:
                visual_entry = {
                    "model": None,
                    "pages": 0,
                    "built": 0,
                    "skipped": 0,
                    "dim": 0,
                    "unavailable": visual_unavailable,
                }
            else:
                assert summary is not None
                visual_entry = {
                    "model": summary.get("model"),
                    "pages": int(summary.get("pages", len(selected))),
                    "built": int(summary.get("built", 0)),
                    "skipped": int(summary.get("skipped", 0)),
                    "dim": int(summary.get("dim", 0)),
                }
            entry = {
                "path": str(source.resolve()),
                "sha256": document.sha256,
                "pages": pages or "all",
                "chunks": len(chunks),
                "model": vector_index.model,
                "visual": visual_entry,
                "added_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            }
            documents = read_registry(registry_root)
            documents[document.doc_id] = entry
            write_registry(documents, registry_root)
        except Exception:
            _restore_files(text_snapshot)
            # The new visual folder may have replaced an older one (e.g. a
            # forced rebuild). Roll both the folder and the live cache back.
            if summary is not None:
                if target_folder.exists():
                    shutil.rmtree(target_folder, ignore_errors=True)
                if backup is not None and backup.exists():
                    os.replace(backup, target_folder)
            if callable(invalidate):
                invalidate()
            raise
    finally:
        if stage_root is not None:
            shutil.rmtree(stage_root, ignore_errors=True)
    return document, len(chunks), status


def _remove_visual_folder(visual, root: Path, doc_id: str) -> None:
    folder = root / doc_id
    if folder.is_dir():
        shutil.rmtree(folder, ignore_errors=True)
    invalidate = getattr(visual, "invalidate", None) if visual is not None else None
    if callable(invalidate):
        invalidate()


def remove_document(
    doc_id: str,
    *,
    chunks_root: str | Path | None = None,
    vectors_root: str | Path | None = None,
    registry_root: str | Path | None = None,
    visual_root: str | Path | None = None,
    visual=None,
) -> str:
    """Delete an imported document's index. Corpus documents are not in the registry."""
    documents = read_registry(registry_root)
    entry = documents.pop(doc_id, None)
    if entry is None:
        raise LibraryError(
            f"{doc_id!r} was not added through `src.library`; "
            "corpus documents are removed by editing data/sources.json"
        )

    stem = str(entry["sha256"])[:12]
    chunk_root = Path(chunks_root) if chunks_root is not None else paths.chunks_dir()
    vector_root = Path(vectors_root) if vectors_root is not None else paths.vectors_dir()
    for path in (chunk_root / f"{stem}.jsonl", vector_root / f"{stem}.npz"):
        if path.is_file():
            path.unlink()
    _remove_visual_folder(visual, _visual_root(visual, visual_root), doc_id)

    write_registry(documents, registry_root)
    return doc_id


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Add your own PDF to the index.")
    sub = parser.add_subparsers(dest="command", required=True)

    add = sub.add_parser("add", help="chunk and embed one PDF")
    add.add_argument("pdf", type=Path)
    add.add_argument("--pages", default="", help="page range, e.g. 1-20 (default: all)")
    add.add_argument("--force", action="store_true", help="rebuild vectors even if cached")

    sub.add_parser("list", help="show PDFs added with this command")

    drop = sub.add_parser("remove", help="delete an imported PDF's index")
    drop.add_argument("doc_id")

    args = parser.parse_args(argv)

    if args.command == "list":
        documents = read_registry()
        if not documents:
            print("No imported PDFs. `python -m src.search --docs` lists the whole index.")
            return 0
        for doc_id, entry in sorted(documents.items()):
            print(
                f"{doc_id:30} {entry.get('chunks', 0):>5} chunks  "
                f"{entry.get('pages', 'all'):>12}  {entry.get('path', '?')}"
            )
        return 0

    try:
        if args.command == "add":
            document, chunks, status = add_pdf(
                args.pdf, pages=args.pages, force=args.force
            )
            print(
                f"{document.doc_id}: {chunks} chunks, {document.page_count} pages, "
                f"vectors {status}"
            )
            print(f"ask it with: python -m src.chat --doc {document.doc_id}")
            return 0
        if args.command == "remove":
            doc_id = remove_document(args.doc_id)
            print(f"removed {doc_id} from the index")
            return 0
    except (LibraryError, PdfError, embed.EmbedError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    return 1


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    raise SystemExit(main())
