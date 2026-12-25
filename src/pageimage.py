"""Render one PDF page to a PNG, once, and reuse the pixels after that.

Why this file exists
--------------------
The page panel and the January page-image retriever both need the same thing:
an image of (document, page). Re-rendering on every request makes the panel
flicker and the retriever slow, so a render is cached on disk. The image is a
pure function of the PDF bytes, the page number and the DPI, which makes those
three the cache key: edit the PDF and the key changes, so a stale image cannot
survive.

Rendering, not harvesting
-------------------------
``Page.image_count`` counts raster images only. The process state-transition
figure on ``ostep-cpu-intro`` p6 is vector art - 17 drawing paths, 0 embedded
images - and two of the three figure questions are like that. So PyMuPDF draws
the page at a fixed DPI instead of collecting bitmaps. The embedded-image count
stays a hint about scans, never a figure detector.

    python -m src.pageimage data/pdfs/ostep-cpu-intro.pdf 6
    python -m src.pageimage data/pdfs/rp2040-datasheet.pdf 30,48 --dpi 150
"""

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import pymupdf

from src import paths
from src.chunker import parse_pages
from src.loader import doc_id_for, file_sha256

DEFAULT_DPI = 120
MIN_DPI = 36
MAX_DPI = 600
_PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


class PageImageError(Exception):
    """A page could not be rendered, with a reason a user can act on."""


@dataclass(frozen=True)
class RenderedPage:
    """Where one rendered page lives and what it cost."""

    doc_id: str
    page: int
    dpi: int
    path: Path
    width: int
    height: int
    byte_size: int
    cached: bool


def cache_key(sha256: str, page: int, dpi: int) -> str:
    """The file name for one render: document hash, page, DPI.

    Sixteen hex characters of the hash is plenty to tell the eight corpus PDFs
    and any user PDFs apart; the page and DPI keep two renders of the same
    document from colliding.
    """
    if page < 1:
        raise PageImageError(f"page numbers are 1-based, got {page}")
    if not MIN_DPI <= dpi <= MAX_DPI:
        raise PageImageError(f"dpi must be between {MIN_DPI} and {MAX_DPI}, got {dpi}")
    return f"{sha256[:16]}-p{page:04d}-d{dpi}.png"


def _is_png(path: Path) -> bool:
    """A non-empty file that starts with the PNG signature.

    Guards the cache against a half-written image left by a killed process; a
    truncated file must be redrawn, not handed to the panel.
    """
    try:
        with path.open("rb") as handle:
            return handle.read(len(_PNG_MAGIC)) == _PNG_MAGIC
    except OSError:
        return False


def render_page(
    pdf_path: str | Path,
    page: int,
    *,
    dpi: int = DEFAULT_DPI,
    cache_dir: str | Path | None = None,
    doc_id: str | None = None,
) -> RenderedPage:
    """Render ``page`` (1-based) of ``pdf_path`` and return the cached file.

    The second call for the same document, page and DPI does no drawing. An
    existing file that is not a valid PNG is treated as a miss and replaced.
    """
    path = Path(pdf_path)
    if not path.is_file():
        raise PageImageError(f"no such PDF: {path}")
    if path.suffix.lower() != ".pdf":
        raise PageImageError(f"not a PDF: {path}")

    sha256 = file_sha256(path)
    name = cache_key(sha256, page, dpi)
    directory = paths.ensure(Path(cache_dir) if cache_dir is not None else paths.pages_dir())
    target = directory / name

    try:
        document = pymupdf.open(str(path))
    except Exception as exc:  # PyMuPDF raises its own error types
        raise PageImageError(f"cannot open {path.name}: {exc}") from exc

    try:
        if not 1 <= page <= document.page_count:
            raise PageImageError(
                f"{path.name} has {document.page_count} pages, asked for {page}"
            )

        if _is_png(target):
            try:
                cached_image = pymupdf.Pixmap(str(target))
            except Exception:
                cached_image = None
            if cached_image is not None:
                return RenderedPage(
                    doc_id=doc_id or doc_id_for(path),
                    page=page,
                    dpi=dpi,
                    path=target,
                    width=cached_image.width,
                    height=cached_image.height,
                    byte_size=target.stat().st_size,
                    cached=True,
                )

        pix = document.load_page(page - 1).get_pixmap(dpi=dpi)
        data = pix.tobytes("png")
        if not data.startswith(_PNG_MAGIC):
            raise PageImageError(f"PyMuPDF returned no PNG for {path.name} p{page}")

        # Write, then rename: a crash leaves the old image or no image, never a
        # half-written file that the cache would later trust.
        temporary = target.with_name(target.name + ".tmp")
        temporary.write_bytes(data)
        os.replace(temporary, target)

        return RenderedPage(
            doc_id=doc_id or doc_id_for(path),
            page=page,
            dpi=dpi,
            path=target,
            width=pix.width,
            height=pix.height,
            byte_size=len(data),
            cached=False,
        )
    finally:
        document.close()


def render_pages(
    pdf_path: str | Path,
    pages: list[int] | tuple[int, ...],
    *,
    dpi: int = DEFAULT_DPI,
    cache_dir: str | Path | None = None,
    doc_id: str | None = None,
) -> list[RenderedPage]:
    """Render several pages of one PDF, in page order, without duplicates."""
    wanted = sorted({int(page) for page in pages})
    if not wanted:
        return []
    return [
        render_page(pdf_path, page, dpi=dpi, cache_dir=cache_dir, doc_id=doc_id)
        for page in wanted
    ]


def document_path(doc_id: str) -> Path:
    """Find the PDF behind a corpus or library document id.

    Corpus files come from the manifest in ``data/sources.json``; a user's own
    PDF comes from the library registry, which records the absolute path it was
    added from. A document can be indexed without its PDF on disk (the index
    travels in the repo), so this raises a readable error rather than guessing.
    """
    from src import corpus, library

    try:
        sources = corpus.load_sources()
    except (OSError, ValueError) as exc:
        raise PageImageError(f"cannot read the corpus manifest: {exc}") from exc

    for source in sources:
        candidate = paths.pdfs_dir() / source.file
        if doc_id_for(candidate) == doc_id and candidate.is_file():
            return candidate

    try:
        registry = library.read_registry()
    except Exception as exc:  # LibraryError, or a registry that is not JSON
        raise PageImageError(f"cannot read the library registry: {exc}") from exc

    for key, entry in registry.items():
        candidate = library.entry_path(entry)
        if candidate is not None and (
            key == doc_id or doc_id_for(candidate) == doc_id
        ):
            return candidate

    raise PageImageError(
        f"no PDF on disk for {doc_id!r}; the index can travel without the files"
    )


def render_sources(
    sources,
    *,
    dpi: int = DEFAULT_DPI,
    cache_dir: str | Path | None = None,
    pdf_for=document_path,
) -> list[RenderedPage]:
    """Render every page an answer cited, grouped by document.

    ``sources`` is anything with ``doc_id`` and ``page`` (the answer's
    ``Source`` objects); ``pdf_for`` is injectable so tests need no corpus.
    """
    by_doc: dict[str, set[int]] = {}
    for source in sources:
        by_doc.setdefault(source.doc_id, set()).add(int(source.page))

    rendered: list[RenderedPage] = []
    for doc_id in sorted(by_doc):
        rendered.extend(
            render_pages(
                pdf_for(doc_id),
                sorted(by_doc[doc_id]),
                dpi=dpi,
                cache_dir=cache_dir,
                doc_id=doc_id,
            )
        )
    return rendered


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Render PDF pages to cached PNGs for the page panel."
    )
    parser.add_argument("pdf", help="path to the PDF")
    parser.add_argument("pages", help="page numbers, e.g. 6 or 30,48 or 9-12")
    parser.add_argument("--dpi", type=int, default=DEFAULT_DPI)
    parser.add_argument("--out", metavar="DIR", help="cache folder (default: index/pages)")
    args = parser.parse_args(argv)

    try:
        with pymupdf.open(args.pdf) as document:
            total = document.page_count
        wanted = parse_pages(args.pages, total)
        if not wanted:
            print(
                f"no pages selected from {args.pdf}: it has {total} pages",
                file=sys.stderr,
            )
            return 2
        rendered = render_pages(
            args.pdf, wanted, dpi=args.dpi, cache_dir=args.out
        )
    except (PageImageError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    for item in rendered:
        state = "cached" if item.cached else "rendered"
        print(
            f"{item.doc_id} p{item.page}  {item.width}x{item.height}  "
            f"{item.byte_size / 1024:.0f} KiB  {state}  {item.path}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
