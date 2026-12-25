"""Encode corpus pages as ColSmol image vectors, one file per page.

This is the offline half of the page-image retriever. It is deliberately not
part of startup: one page costs ~12 s on CPU fp32 (measured 16 Dec, 120 DPI,
ColSmol-500M: 11.6-13.3 s), so the 1,712-page corpus is a roughly six-hour
job there, and an app that blocked on it would look broken. With an Intel XPU
(torch 2.16.0+xpu, bf16) the same page measured 0.46-0.90 s, so the encoder
picks XPU, then CUDA, then CPU automatically; ``--device`` and ``--dtype``
override the choice. Run it once, leave it, and ``src.visual`` reads the
result.

Each page is written to ``index/visual/<doc_id>/pNNNN.npy`` after encoding, so
Ctrl-C is safe: the next run skips what exists and continues. Up to
``--batch-size`` pages (default 2) are rendered and passed to the encoder per
call. ``--limit`` builds the first few pages of a document for a quick trial.

    python scripts/build_visual_index.py --doc liec-dc
    python scripts/build_visual_index.py --limit 8 --doc liec-dc
    python scripts/build_visual_index.py --no-confirm      # unattended run
    python scripts/build_visual_index.py                 # every corpus page
    python scripts/build_visual_index.py --device cpu --dtype float32
    python scripts/build_visual_index.py --pdf C:/tmp/x.pdf --doc-id my-notes

In a terminal the builder asks ``Should I start pages X? [y/N]`` before each
batch; answer ``n`` to stop after the pages already saved. A piped or
background run skips the question, and ``--no-confirm`` skips it explicitly.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

# Running `python scripts/...` puts scripts/ on sys.path, not the repo root.
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import paths  # noqa: E402
from src.chunker import parse_pages  # noqa: E402
from src.corpus import load_sources  # noqa: E402
from src.loader import doc_id_for  # noqa: E402
from src.pageimage import PageImageError  # noqa: E402
from src.visual import (  # noqa: E402
    DEFAULT_BATCH_SIZE,
    DEFAULT_DPI,
    DEFAULT_MODEL,
    DEVICE_CHOICES,
    DTYPE_CHOICES,
    ColSmolEmbedder,
    VisualError,
    build_document,
)


def human(seconds: float) -> str:
    """A duration a person can read: 41 s, 7.0 min, 5.9 h."""
    if seconds < 90:
        return f"{seconds:.0f} s"
    if seconds < 5400:
        return f"{seconds / 60:.1f} min"
    return f"{seconds / 3600:.1f} h"


def page_count(pdf: Path) -> int:
    import pymupdf

    with pymupdf.open(str(pdf)) as document:
        return document.page_count


def targets(args) -> list[tuple[Path, str, list[int] | None]]:
    """(pdf, doc id, pages) for this run, in a stable order."""
    if args.pdf:
        pdf = Path(args.pdf)
        if not pdf.is_file():
            raise VisualError(f"no such PDF: {pdf}")
        pages = (
            parse_pages(args.pages, page_count(pdf))
            if args.pages
            else None
        )
        return [(pdf, args.doc_id or doc_id_for(pdf), pages)]

    sources = load_sources()
    if args.doc:
        wanted = set(args.doc)
        unknown = wanted - {doc_id_for(Path(source.file)) for source in sources}
        if unknown:
            raise VisualError(
                f"no corpus document {', '.join(sorted(unknown))}; known: "
                + ", ".join(sorted(doc_id_for(Path(source.file)) for source in sources))
            )
        sources = [
            source
            for source in sources
            if doc_id_for(Path(source.file)) in wanted
        ]

    planned: list[tuple[Path, str, list[int] | None]] = []
    for source in sources:
        pdf = paths.pdfs_dir() / source.file
        if not pdf.is_file():
            print(f"skip {source.file}: not on disk (see data/sources.json)", flush=True)
            continue
        pages = parse_pages(source.pages, page_count(pdf))
        planned.append((pdf, doc_id_for(pdf), pages))
    if not planned:
        raise VisualError("no corpus PDFs found in data/pdfs")
    return planned


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build the page-image index (ColSmol, one file per page)."
    )
    parser.add_argument(
        "--doc",
        action="append",
        metavar="ID",
        help="only this corpus document id (repeatable); default is every source",
    )
    parser.add_argument("--pdf", metavar="PATH", help="a PDF outside the corpus manifest")
    parser.add_argument("--doc-id", help="document id for --pdf (default: from the file name)")
    parser.add_argument("--pages", help="page range for --pdf, e.g. 4,9-12")
    parser.add_argument("--limit", type=int, help="stop after this many pages per document")
    parser.add_argument("--dpi", type=int, default=DEFAULT_DPI)
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        metavar="N",
        help="pages passed to the encoder together (default: %(default)s)",
    )
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument(
        "--device",
        choices=DEVICE_CHOICES,
        default="auto",
        help="encoder device (default: auto - xpu, then cuda, then cpu)",
    )
    parser.add_argument(
        "--dtype",
        choices=DTYPE_CHOICES,
        default="auto",
        help="encoder precision (default: auto - bf16 on GPU, fp32 on cpu)",
    )
    parser.add_argument(
        "--force", action="store_true", help="re-encode pages that already exist"
    )
    parser.add_argument(
        "--no-confirm",
        action="store_true",
        help="do not ask before each batch (unattended runs)",
    )
    parser.add_argument("--root", metavar="DIR", help="index folder (default: index/visual)")
    args = parser.parse_args(argv)

    try:
        planned = targets(args)
    except (VisualError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    total_pages = sum(
        len(pages) if pages is not None else page_count(pdf) for pdf, _, pages in planned
    )
    if args.limit:
        total_pages = sum(
            min(args.limit, len(pages) if pages is not None else page_count(pdf))
            for pdf, _, pages in planned
        )

    embedder = ColSmolEmbedder(args.model, device=args.device, dtype=args.dtype)
    try:
        embedder.load()
    except VisualError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    runtime = f"{embedder.device}/{embedder.dtype}"
    print(
        f"{len(planned)} document(s), {total_pages} page(s), {args.model} at {args.dpi} DPI"
        f" on {runtime}",
        flush=True,
    )
    if embedder.device == "cpu":
        estimate = (
            f"up to about {human(total_pages * 12.4)} if none were cached "
            "(measured 12.4 s/page on CPU fp32)"
        )
    else:
        estimate = (
            f"up to about {human(total_pages * 0.9)} if none were cached "
            "(rough GPU estimate; XPU measured 0.46-0.90 s/page, CUDA not measured)"
        )
    print(estimate, flush=True)

    run_started = time.perf_counter()
    failures = 0
    encoded_total = 0
    stopped = False

    if args.no_confirm or not sys.stdin.isatty():
        confirm = None
    else:
        def confirm(pages: list[int]) -> bool:
            label = str(pages[0]) if len(pages) == 1 else f"{pages[0]}-{pages[-1]}"
            try:
                reply = input(f"Should I start pages {label}? [y/N] ")
            except EOFError:
                return False
            return reply.strip().lower() in {"y", "yes"}

    for pdf, doc_id, pages in planned:
        if args.limit and pages is not None:
            pages = pages[: args.limit]
        print(f"\n{doc_id}  ({pdf.name})", flush=True)
        done = 0

        def progress(page, total, seconds, doc_id=doc_id) -> None:
            nonlocal done
            done += 1
            state = "cached" if seconds == 0 else f"{seconds:5.1f} s"
            elapsed = time.perf_counter() - run_started
            rate = elapsed / max(1, done)
            eta = rate * (total - done)
            print(
                f"  p{page:<5} {state}  {done}/{total}  eta {human(eta)}",
                flush=True,
            )

        try:
            summary = build_document(
                pdf,
                doc_id=doc_id,
                pages=pages,
                dpi=args.dpi,
                root=args.root,
                batch_size=args.batch_size,
                force=args.force,
                embedder=embedder,
                progress=progress,
                confirm=confirm,
            )
        except (VisualError, PageImageError) as exc:
            failures += 1
            print(f"  error: {exc}", file=sys.stderr, flush=True)
            continue

        encoded_total += summary["built"]
        print(
            f"  done: {summary['built']} encoded, {summary['skipped']} already there, "
            f"{human(summary['seconds'])} this run",
            flush=True,
        )
        if summary.get("stopped"):
            stopped = True
            print("  stopped by user; completed pages are saved", flush=True)
            break

    print(
        f"\n{encoded_total} page(s) encoded in {human(time.perf_counter() - run_started)}"
        f"; index at {Path(args.root) if args.root else paths.visual_dir()}",
        flush=True,
    )
    if stopped:
        print("stopped by user; rerun the same command to continue", flush=True)
    if failures:
        print(f"{failures} document(s) failed", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    raise SystemExit(main())
