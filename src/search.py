"""Top-k search over the saved vectors, by cosine or by hybrid ranking.

Why cosine and not a vector database
------------------------------------
There are 5,988 vectors of 768 dimensions: 18.9 MB, one matrix. A single
``matrix @ query`` in NumPy is a few milliseconds, so a database would add an
install, a service and a failure mode without making anything faster. This is
also the honest answer to "why not use Chroma/FAISS" in the viva: at this size
the index is a file and the search is one multiply.

The vectors are L2-normalised on load, so the dot product is the cosine
similarity. Query vectors are normalised the same way. Normalising at load, not
at query time, also makes any future non-normalised embedder safe.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src import lexical, paths, settings
from src.embed import (
    document_prefix,
    embed_texts,
    load_vectors,
    query_prefix,
    read_chunks,
)
from src.llm import LLMError

# Hybrid ranking constants. The pool is 50 pages per list because the fusion
# only needs enough candidates to let a page that one ranker missed into the
# other's neighbourhood; 50 is ~3x the largest k the CLI uses.
POOL = 50
RRF_K = 60
# BM25 is weighted above cosine in the fusion. Measured on the process-state
# questions: equal weight puts the figure page (p6) at rank 6, 1.5 puts it at 3.
# The cost is that a query without a distinctive word can drift one page; the
# tagged set is where that gets re-checked, not another guess here.
LEXICAL_WEIGHT = 1.5


class SearchError(Exception):
    """No usable index, or a query that cannot be searched."""


@dataclass(frozen=True)
class SearchHit:
    chunk_id: str
    doc_id: str
    page: int  # 1-based, same number the PDF viewer shows
    text: str
    score: float  # cosine similarity, higher is closer


@dataclass(frozen=True)
class PageHit:
    """One whole page, put forward by its best-ranked chunk.

    Ranking happens on chunks because a question and an 800-character excerpt
    are comparable in size. Answering happens on pages because a list, a table
    or a procedure is often split across several chunks of the same page; a
    chunk that says "see the list above" is useless alone.
    """

    chunk_id: str  # the best-ranked chunk that put this page in the set
    doc_id: str
    page: int
    text: str  # every chunk on the page, in reading order
    score: float  # that chunk's cosine similarity
    anchor: str = ""  # the best-ranked chunk's text, for centring a long page


class SearchIndex:
    """The whole corpus in memory: one normalised matrix plus chunk records."""

    def __init__(
        self, vectors: np.ndarray, records: list[dict], *, model: str | None = None
    ) -> None:
        matrix = np.asarray(vectors, dtype=np.float32)
        if matrix.ndim != 2:
            raise SearchError(f"vectors must be 2-D, got shape {matrix.shape}")
        if len(records) != matrix.shape[0]:
            raise SearchError(
                f"{len(records)} chunk records but {matrix.shape[0]} vectors"
            )

        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        self.vectors = matrix / norms
        self.records = records
        # Set by load_index from the vector files; direct test fixtures may
        # omit it, in which case query-time model compatibility is not checked.
        self.model = model

        # Page -> its chunks, in chunk order. Built once so expanding a hit to a
        # whole page never rescans the 5,988 records.
        self._by_page: dict[tuple[str, int], list[dict]] = {}
        self._positions: dict[str, list[int]] = {}
        for position, record in enumerate(records):
            key = (record["doc_id"], int(record["page"]))
            self._by_page.setdefault(key, []).append(record)
            self._positions.setdefault(record["doc_id"], []).append(position)

        # Document -> its row numbers, for `--doc` scoped search. Kept as an
        # array so a scoped query is a submatrix multiply, not a mask over all.
        self._by_doc = {
            doc_id: np.asarray(rows, dtype=np.intp)
            for doc_id, rows in self._positions.items()
        }

        # Built on the first hybrid query: tokenising 5,988 pages costs about
        # 0.3 s, which a cosine-only caller should not pay.
        self._lexical: lexical.LexicalIndex | None = None
        self._page_keys: list[tuple[str, int]] = []
        self._page_of_row = np.zeros(len(records), dtype=np.intp)

    def __len__(self) -> int:
        return len(self.records)

    @property
    def dim(self) -> int:
        return int(self.vectors.shape[1])

    def documents(self) -> list[str]:
        """Document ids in the index, sorted, for `--doc` and the UI."""
        return sorted(self._by_doc)

    def unknown_document(self, doc_id: str) -> str:
        known = ", ".join(self.documents())
        return f"no document {doc_id!r}; indexed documents: {known}"

    def search_vector(
        self, query: np.ndarray, k: int = 5, doc_id: str | None = None
    ) -> list[SearchHit]:
        vector = np.asarray(query, dtype=np.float32).reshape(-1)
        if vector.shape[0] != self.dim:
            raise SearchError(
                f"query has {vector.shape[0]} dimensions, index has {self.dim}"
            )
        norm = float(np.linalg.norm(vector))
        if norm == 0:
            raise SearchError("query vector is all zeros")

        query_vector = vector / norm
        if doc_id is None:
            scores = self.vectors @ query_vector
            rows = None
        else:
            rows = self._by_doc.get(doc_id)
            if rows is None or rows.size == 0:
                raise SearchError(self.unknown_document(doc_id))
            scores = self.vectors[rows] @ query_vector

        count = len(self.records) if rows is None else int(rows.size)
        k = max(1, min(int(k), count))
        # argpartition finds the top k without sorting every score.
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top])]

        hits: list[SearchHit] = []
        for local in top:
            record = self.records[int(local) if rows is None else int(rows[local])]
            hits.append(
                SearchHit(
                    chunk_id=record["chunk_id"],
                    doc_id=record["doc_id"],
                    page=int(record["page"]),
                    text=record["text"],
                    score=float(scores[local]),
                )
            )
        return hits

    def page_hit(self, hit: SearchHit) -> PageHit:
        """Expand one chunk hit to every chunk of its page, in reading order."""
        records = self._by_page.get((hit.doc_id, hit.page), [])
        return PageHit(
            chunk_id=hit.chunk_id,
            doc_id=hit.doc_id,
            page=hit.page,
            text="\n".join(record["text"] for record in records) or hit.text,
            score=hit.score,
            anchor=hit.text,
        )

    def page_text(self, doc_id: str, page: int) -> tuple[str, str]:
        """``(first chunk id, every chunk of the page)``, or two empty strings.

        The image index finds pages the text index may not know: a scanned page
        or a figure-only page has no chunks at all. Returning empty strings
        keeps that page in the result instead of raising, so the caller can
        still show its number and image.
        """
        records = self._by_page.get((doc_id, int(page)))
        if not records:
            return "", ""
        return records[0]["chunk_id"], "\n".join(record["text"] for record in records)

    def lexical_index(self) -> lexical.LexicalIndex:
        """The page-level BM25 index, built once and kept."""
        if self._lexical is None:
            self._page_keys = sorted(self._by_page)
            self._lexical = lexical.LexicalIndex.build(self.records, self._page_keys)
            positions = self._lexical.row_of
            self._page_of_row = np.fromiter(
                (
                    positions[(record["doc_id"], int(record["page"]))]
                    for record in self.records
                ),
                dtype=np.intp,
                count=len(self.records),
            )
        return self._lexical

    def page_scores(
        self, scores: np.ndarray, rows: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Best chunk score per page, and the row that produced it."""
        page_index = self._page_of_row[rows]
        best = np.full(len(self._page_keys), -np.inf, dtype=np.float64)
        np.maximum.at(best, page_index, scores)
        is_best = scores == best[page_index]
        best_row = np.full(len(self._page_keys), -1, dtype=np.intp)
        best_row[page_index[is_best]] = rows[is_best]
        return best, best_row

    def hybrid_pages(
        self,
        question: str,
        vector: np.ndarray,
        *,
        k: int = 5,
        doc_id: str | None = None,
    ) -> list[PageHit]:
        """Cosine and BM25 fused by rank over pages, with the repeated-term gate.

        Cosine supplies meaning; BM25 supplies the words it ignores. Fusion is
        reciprocal-rank, not a weighted sum, because the two score scales are
        not comparable (cosine spans 0.03 on a query, BM25 tens) and calibrating
        them per query would be another knob to justify.
        """
        lex = self.lexical_index()
        if doc_id is None:
            rows = np.arange(len(self.records), dtype=np.intp)
        else:
            rows = self._by_doc.get(doc_id)
            if rows is None or rows.size == 0:
                raise SearchError(self.unknown_document(doc_id))

        query_vector = np.asarray(vector, dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(query_vector))
        if norm == 0:
            raise SearchError("query vector is all zeros")
        scores = self.vectors[rows] @ (query_vector / norm)
        best, best_row = self.page_scores(scores, rows)

        allowed = best_row >= 0
        gate = lex.focus(question)
        if gate:
            gated = allowed.copy()
            for term in gate:
                gated &= lex.contains(term)
            # Only an empty result is a reason to ignore the gate. A partial
            # result is still the right answer: `--doc` scopes and small corpora
            # legitimately leave fewer pages than k.
            if gated.any():
                allowed = gated

        candidates = np.flatnonzero(allowed)
        if candidates.size == 0:
            return []

        bm25 = lex.scores(question)
        cosine_rank = candidates[np.argsort(-best[candidates], kind="stable")][:POOL]
        lexical_rank = candidates[
            np.argsort(-bm25[candidates], kind="stable")
        ][:POOL]

        fused: dict[int, float] = {}
        for position, page in enumerate(cosine_rank):
            page = int(page)
            fused[page] = fused.get(page, 0.0) + 1.0 / (RRF_K + position + 1)
        for position, page in enumerate(lexical_rank):
            page = int(page)
            fused[page] = (
                fused.get(page, 0.0) + LEXICAL_WEIGHT / (RRF_K + position + 1)
            )

        limit = max(1, min(int(k), len(fused)))
        chosen = sorted(fused, key=lambda page: (-fused[page], -best[page]))[:limit]

        pages: list[PageHit] = []
        for page in chosen:
            record = self.records[int(best_row[page])]
            pages.append(
                self.page_hit(
                    SearchHit(
                        chunk_id=record["chunk_id"],
                        doc_id=record["doc_id"],
                        page=int(record["page"]),
                        text=record["text"],
                        score=float(best[page]),
                    )
                )
            )
        return pages


def load_index(
    vectors_dir: str | Path | None = None,
    chunks_dir: str | Path | None = None,
) -> SearchIndex:
    """Load every vector file and join it back to its chunk records by id."""
    vector_root = Path(vectors_dir) if vectors_dir is not None else paths.vectors_dir()
    chunk_root = Path(chunks_dir) if chunks_dir is not None else paths.chunks_dir()

    vector_files = sorted(vector_root.glob("*.npz"))
    if not vector_files:
        raise SearchError(
            f"no vectors in {vector_root}; rebuild the text index from Settings or run "
            "`pixeloPDF rebuild-text --force`"
        )

    matrices: list[np.ndarray] = []
    records: list[dict] = []
    models: set[str] = set()
    for vector_file in vector_files:
        index = load_vectors(vector_file)
        if index.doc_prefix != document_prefix(index.model):
            raise SearchError(
                f"{vector_file.name} was embedded without the task prefix "
                f"{index.model!r} expects; rebuild the text index from Settings or "
                "run `pixeloPDF rebuild-text --force`"
            )
        models.add(index.model)
        chunk_file = chunk_root / f"{vector_file.stem}.jsonl"
        if not chunk_file.is_file():
            raise SearchError(
                f"{vector_file.name} has no matching {chunk_file.name}; rebuild the chunks"
            )
        by_id = {record["chunk_id"]: record for record in read_chunks(chunk_file)}
        missing = [chunk_id for chunk_id in index.chunk_ids if chunk_id not in by_id]
        if missing:
            raise SearchError(
                f"{vector_file.name} references {len(missing)} chunks not in "
                f"{chunk_file.name}; rebuild the text index from Settings or run "
                "`pixeloPDF rebuild-text --force`"
            )
        records.extend(by_id[chunk_id] for chunk_id in index.chunk_ids)
        matrices.append(index.vectors)

    if len(models) > 1:
        raise SearchError(
            "vector files mix embedding models ("
            + ", ".join(sorted(models))
            + "); rebuild the text index from Settings or run "
            "`pixeloPDF rebuild-text --force`"
        )
    return SearchIndex(np.vstack(matrices), records, model=next(iter(models)))


def _query_vector(question: str, model_name: str) -> np.ndarray:
    if not question.strip():
        raise SearchError("question is empty")
    text = query_prefix(model_name) + question.strip()
    return embed_texts([text], model=model_name)[0]


def _check_embedding_model(index: SearchIndex, model_name: str) -> None:
    """Refuse a query model that does not match the vectors on disk.

    Changing provider/model in Settings must not silently rank the corpus with
    a different embedding space. A rebuild with the new model is the explicit
    way to switch.
    """
    expected = getattr(index, "model", None)
    if expected is not None and expected != model_name:
        raise SearchError(
            f"the saved vectors were built with {expected!r}, but the configured "
            f"embedding model is {model_name!r}; restore embed_model or rebuild the "
            "text index from Settings or run `pixeloPDF rebuild-text --force`"
        )


def search(
    question: str,
    *,
    k: int = 5,
    index: SearchIndex | None = None,
    model: str | None = None,
    doc_id: str | None = None,
) -> list[SearchHit]:
    """Embed the question once, then rank the saved vectors (or one document)."""
    index = index if index is not None else load_index()
    model_name = model or settings.get("embed_model")
    _check_embedding_model(index, model_name)
    vector = _query_vector(question, model_name)
    return index.search_vector(vector, k=k, doc_id=doc_id)


def expand_pages(
    hits: list[SearchHit], index: SearchIndex, *, limit: int | None = None
) -> list[PageHit]:
    """Group ranked chunks by page, keeping rank order and the best score.

    The first hit for a page is its highest-scoring chunk, because ``hits`` is
    already sorted. Deduplicating before applying ``limit`` means five hits on
    one page cost one page of context, not five copies of it.
    """
    pages: list[PageHit] = []
    seen: set[tuple[str, int]] = set()
    for hit in hits:
        key = (hit.doc_id, hit.page)
        if key in seen:
            continue
        seen.add(key)
        pages.append(index.page_hit(hit))
    if limit is not None:
        pages = pages[: max(1, limit)]
    return pages


def search_pages(
    question: str,
    *,
    k: int = 5,
    index: SearchIndex | None = None,
    model: str | None = None,
    doc_id: str | None = None,
    hybrid: bool | None = None,
) -> list[PageHit]:
    """Rank pages for the prompt, by cosine alone or by hybrid ranking.

    ``hybrid=None`` follows the saved setting; ``--no-hybrid`` passes False to
    reproduce the pre-hybrid ranking exactly, which is how the two are compared.
    """
    index = index if index is not None else load_index()
    if hybrid is None:
        hybrid = bool(settings.get("hybrid", True))
    model_name = model or settings.get("embed_model")
    _check_embedding_model(index, model_name)
    vector = _query_vector(question, model_name)

    if hybrid:
        return index.hybrid_pages(question, vector, k=k, doc_id=doc_id)

    hits = index.search_vector(vector, k=k, doc_id=doc_id)
    return expand_pages(hits, index, limit=k)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Search the saved vectors for a question.")
    parser.add_argument("question", nargs="*", help="the question to search for")
    parser.add_argument("-k", type=int, default=5, help="how many chunks to show")
    parser.add_argument("--chars", type=int, default=200, help="snippet length per hit")
    parser.add_argument("--doc", help="only search this document id")
    parser.add_argument("--docs", action="store_true", help="list indexed document ids")
    args = parser.parse_args(argv)

    if args.docs:
        for doc_id in load_index().documents():
            print(doc_id)
        return 0

    if not args.question:
        parser.print_help()
        return 1

    question = " ".join(args.question)
    try:
        hits = search(question, k=args.k, doc_id=args.doc)
    except (SearchError, LLMError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    for rank, hit in enumerate(hits, start=1):
        print(f"{rank}. {hit.score:.3f}  {hit.doc_id} p{hit.page}  {hit.chunk_id}")
        print(f"   {hit.text[: args.chars].replace(chr(10), ' ')}")
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    raise SystemExit(main())
