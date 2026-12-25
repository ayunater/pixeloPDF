"""The corpus: which PDFs count, and which pages of them.

`data/sources.json` is the single place that decides what gets indexed. Keeping it
separate from the PDFs means the committed repo still says exactly what the index was
built from, even though the PDFs themselves are too large to commit.

Page ranges exist for two reasons:
  * a 615-page datasheet is mostly peripheral register dumps you never ask about;
  * CC BY-ND forbids shipping a trimmed copy, but indexing a page range is our business.

    python -m src.corpus --list            # what would be indexed
    python -m src.corpus --build           # write index/chunks/<hash>.jsonl for each
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

from src import paths
from src.chunker import chunk_document, index_path, parse_pages, write_jsonl
from src.loader import Document, doc_id_for, load_pdf

DATA_DIR = paths.pdfs_dir()
SOURCES_FILE = paths.sources_file()


@dataclass(frozen=True)
class Source:
    file: str
    title: str
    licence: str
    topic: str
    pages: str
    # False for documents the installer must not redistribute (for example,
    # copyrighted chapters); see THIRD_PARTY.md and src/packaging.py. The local
    # index is unaffected.
    bundle: bool = True


def load_sources(path: str | Path = SOURCES_FILE) -> list[Source]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return [Source(**entry) for entry in raw["sources"]]


def document_titles(path: str | Path = SOURCES_FILE) -> dict[str, str]:
    """Human titles by document id, for the prompt.

    ``cn-systems-approach`` is a stable id while the manifest carries the full
    title "Computer Networks: A Systems Approach, v6.1". The mapping is
    best-effort: a missing or malformed manifest falls back to the ids rather
    than stopping an answer, and user PDFs have no manifest entry.
    """
    try:
        sources = load_sources(path)
    except (OSError, ValueError, KeyError, TypeError):
        return {}
    return {
        doc_id_for(Path(source.file)): source.title
        for source in sources
        if source.title
    }


def select_pages(document: Document, spec: str) -> list:
    """The pages this source contributes, in document order."""
    wanted = set(parse_pages(spec, document.page_count))
    return [page for page in document.pages if page.number in wanted]


def build_source(source: Source, root: str | Path = DATA_DIR):
    """Load one PDF, keep the selected pages, and return the chunks."""
    document = load_pdf(Path(root) / source.file)
    pages = select_pages(document, source.pages)
    return document, chunk_document(document, pages=pages)


def empty_text_pages(pages: list) -> list[int]:
    """Page numbers with no extractable text: the scope boundary, made visible."""
    return [page.number for page in pages if not page.text.strip()]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Inspect or build the chunk files for the corpus.")
    parser.add_argument("--list", action="store_true", help="show what would be indexed")
    parser.add_argument("--build", action="store_true", help="write one jsonl per document")
    args = parser.parse_args(argv)

    if not (args.list or args.build):
        parser.print_help()
        return 1

    total_pages = total_chunks = 0
    for source in load_sources():
        document, chunks = build_source(source, root=DATA_DIR)
        pages = select_pages(document, source.pages)
        total_pages += len(pages)
        total_chunks += len(chunks)
        label = source.pages or "all"
        print(f"{source.file:26} {len(pages):>4}p of {document.page_count:<4} "
              f"({label:>15}) -> {len(chunks):>5} chunks  {source.licence}")

        empty = empty_text_pages(pages)
        if empty:
            shown = ", ".join(str(number) for number in empty[:8])
            more = "" if len(empty) <= 8 else f" and {len(empty) - 8} more"
            print(f"{'':26} ! {len(empty)} of {len(pages)} selected pages have no text "
                  f"layer: {shown}{more}")

        if args.build:
            if not chunks:
                print(f"{'':26} ! no text to index; skipped writing (text-layer PDFs only)")
                continue
            path = write_jsonl(chunks, index_path(document))
            print(f"{'':26} wrote {path}")

    print(f"\n{total_pages} pages, {total_chunks} chunks")
    if not args.build:
        print("(dry run: pass --build to write index/chunks/)")
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    raise SystemExit(main())
