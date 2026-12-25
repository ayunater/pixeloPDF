"""Cosine ranking and the vector-to-chunk join, without an embedding server."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from src import embed
from src.search import (
    SearchError,
    SearchHit,
    SearchIndex,
    expand_pages,
    load_index,
    search,
    search_pages,
)


def write_chunks(path: Path, records: list[dict]) -> Path:
    path.write_text(
        "\n".join(json.dumps(record) for record in records) + "\n", encoding="utf-8"
    )
    return path


def record(chunk_id: str, page: int, text: str) -> dict:
    doc_id, _, _ = chunk_id.partition(":")
    return {
        "chunk_id": chunk_id,
        "doc_id": doc_id,
        "page": page,
        "ordinal": 1,
        "text": text,
    }


class SearchTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)
        self.vectors = self.tmp / "vectors"
        self.chunks = self.tmp / "chunks"
        self.chunks.mkdir()

    def write_pair(self, ids: list[str], vectors: list[list[float]], records: list[dict]) -> None:
        write_chunks(self.chunks / "abc123.jsonl", records)
        embed.write_index(
            self.vectors / "abc123.npz",
            chunk_ids=ids,
            vectors=np.asarray(vectors, dtype=np.float32),
            model="test-model",
            chunks_sha256="hash",
        )

    def test_ranking_is_by_cosine_similarity(self) -> None:
        self.write_pair(
            ["doc:10:1", "doc:20:1"],
            [[3.0, 0.0], [0.0, 2.0]],
            [record("doc:10:1", 10, "process"), record("doc:20:1", 20, "thread")],
        )
        index = load_index(self.vectors, self.chunks)
        hits = index.search_vector(np.array([1.0, 0.0]), k=2)

        self.assertEqual([hit.page for hit in hits], [10, 20])
        self.assertAlmostEqual(hits[0].score, 1.0, places=5)
        self.assertAlmostEqual(hits[1].score, 0.0, places=5)

    def test_a_long_query_is_normalised_before_comparison(self) -> None:
        self.write_pair(
            ["doc:1:1", "doc:2:1"],
            [[1.0, 0.0], [0.0, 1.0]],
            [record("doc:1:1", 1, "a"), record("doc:2:1", 2, "b")],
        )
        index = load_index(self.vectors, self.chunks)
        hits = index.search_vector(np.array([100.0, 0.0]))

        self.assertEqual(hits[0].page, 1)
        self.assertAlmostEqual(hits[0].score, 1.0, places=5)

    def test_k_larger_than_the_index_returns_everything(self) -> None:
        self.write_pair(
            ["doc:1:1"],
            [[1.0, 0.0]],
            [record("doc:1:1", 1, "only chunk")],
        )
        index = load_index(self.vectors, self.chunks)
        self.assertEqual(len(index.search_vector(np.array([1.0, 0.0]), k=10)), 1)

    def test_records_are_joined_by_chunk_id_not_by_file_order(self) -> None:
        # The vectors deliberately list the second chunk first.
        self.write_pair(
            ["doc:20:1", "doc:10:1"],
            [[0.0, 1.0], [1.0, 0.0]],
            [record("doc:10:1", 10, "process"), record("doc:20:1", 20, "thread")],
        )
        index = load_index(self.vectors, self.chunks)
        hits = index.search_vector(np.array([1.0, 0.0]), k=1)

        self.assertEqual(hits[0].chunk_id, "doc:10:1")
        self.assertEqual(hits[0].text, "process")
        self.assertEqual(hits[0].page, 10)

    def test_a_missing_chunk_file_is_a_clear_error(self) -> None:
        embed.write_index(
            self.vectors / "orphan.npz",
            chunk_ids=["doc:1:1"],
            vectors=np.ones((1, 2), dtype=np.float32),
            model="m",
            chunks_sha256="h",
        )
        with self.assertRaises(SearchError):
            load_index(self.vectors, self.chunks)

    def test_search_embeds_the_question_then_ranks(self) -> None:
        self.write_pair(
            ["doc:1:1", "doc:2:1"],
            [[1.0, 0.0], [0.0, 1.0]],
            [record("doc:1:1", 1, "a"), record("doc:2:1", 2, "b")],
        )
        index = SearchIndex(
            np.array([[1.0, 0.0], [0.0, 1.0]]),
            [record("doc:1:1", 1, "a"), record("doc:2:1", 2, "b")],
        )

        with mock.patch("src.search.embed_texts", return_value=np.array([[0.0, 5.0]])):
            hits = search("anything", index=index, k=1)

        self.assertEqual(hits[0].page, 2)
        self.assertEqual(hits[0].chunk_id, "doc:2:1")

    def test_question_gets_the_query_prefix_for_nomic_only(self) -> None:
        index = SearchIndex(np.array([[1.0, 0.0]]), [record("doc:1:1", 1, "a")])

        with mock.patch(
            "src.search.embed_texts", return_value=np.array([[1.0, 0.0]])
        ) as model:
            search("  what is a process? ", index=index, k=1, model="nomic-embed-text")
            search("what is a process?", index=index, k=1, model="another-embedder")

        self.assertEqual(model.call_args_list[0].args[0], ["search_query: what is a process?"])
        self.assertEqual(model.call_args_list[1].args[0], ["what is a process?"])

    def test_an_index_built_without_the_document_prefix_is_refused(self) -> None:
        write_chunks(self.chunks / "abc123.jsonl", [record("doc:1:1", 1, "a")])
        embed.write_index(
            self.vectors / "abc123.npz",
            chunk_ids=["doc:1:1"],
            vectors=np.ones((1, 2), dtype=np.float32),
            model="nomic-embed-text",
            chunks_sha256="hash",
        )  # the old index: right model, no document prefix

        with self.assertRaises(SearchError) as caught:
            load_index(self.vectors, self.chunks)
        self.assertIn("rebuild-text", str(caught.exception))
        self.assertIn("Settings", str(caught.exception))

    def test_an_index_built_with_the_document_prefix_loads(self) -> None:
        write_chunks(self.chunks / "abc123.jsonl", [record("doc:1:1", 1, "a")])
        embed.write_index(
            self.vectors / "abc123.npz",
            chunk_ids=["doc:1:1"],
            vectors=np.ones((1, 2), dtype=np.float32),
            model="nomic-embed-text",
            chunks_sha256="hash",
            doc_prefix="search_document: ",
        )
        index = load_index(self.vectors, self.chunks)
        self.assertEqual(len(index), 1)
        self.assertEqual(index.model, "nomic-embed-text")

    def test_query_model_must_match_the_saved_vectors(self) -> None:
        self.write_pair(
            ["doc:1:1"],
            [[1.0, 0.0]],
            [record("doc:1:1", 1, "a")],
        )
        index = load_index(self.vectors, self.chunks)

        with mock.patch("src.search.embed_texts") as embedded:
            with self.assertRaises(SearchError) as caught:
                search("question", index=index, model="another-model")

        self.assertIn("test-model", str(caught.exception))
        self.assertIn("another-model", str(caught.exception))
        self.assertIn("rebuild-text --force", str(caught.exception))
        self.assertIn("Settings", str(caught.exception))
        embedded.assert_not_called()

    def test_vector_files_with_mixed_models_are_refused(self) -> None:
        write_chunks(self.chunks / "abc123.jsonl", [record("doc:1:1", 1, "a")])
        write_chunks(self.chunks / "def456.jsonl", [record("doc:2:1", 1, "b")])
        for stem, model in (("abc123", "model-a"), ("def456", "model-b")):
            embed.write_index(
                self.vectors / f"{stem}.npz",
                chunk_ids=[f"doc:{1 if stem == 'abc123' else 2}:1"],
                vectors=np.ones((1, 2), dtype=np.float32),
                model=model,
                chunks_sha256="hash",
            )

        with self.assertRaises(SearchError) as caught:
            load_index(self.vectors, self.chunks)

        self.assertIn("mix embedding models", str(caught.exception))
        self.assertIn("rebuild-text --force", str(caught.exception))
        self.assertIn("Settings", str(caught.exception))

    def test_empty_question_is_rejected(self) -> None:
        with self.assertRaises(SearchError):
            search("   ")

    def test_zero_query_vector_is_rejected(self) -> None:
        index = SearchIndex(np.ones((1, 2)), [record("doc:1:1", 1, "a")])
        with self.assertRaises(SearchError):
            index.search_vector(np.zeros(2))


def hit(chunk_id: str, page: int, text: str, score: float) -> SearchHit:
    return SearchHit(
        chunk_id=chunk_id,
        doc_id=chunk_id.partition(":")[0],
        page=page,
        text=text,
        score=score,
    )


class PageExpansionTest(unittest.TestCase):
    """Chunk ranking, page context: the small-to-big step between them."""

    def setUp(self) -> None:
        self.records = [
            record("doc:5:1", 5, "first part,"),
            record("doc:5:2", 5, "second part."),
            record("doc:9:1", 9, "a different page"),
        ]
        self.index = SearchIndex(np.ones((3, 2)), self.records)

    def test_a_hit_is_expanded_to_every_chunk_on_its_page(self) -> None:
        pages = expand_pages([hit("doc:5:2", 5, "second part.", 0.7)], self.index)

        self.assertEqual(len(pages), 1)
        self.assertEqual(pages[0].text, "first part,\nsecond part.")
        self.assertEqual(pages[0].page, 5)

    def test_the_best_chunk_on_a_page_is_kept_as_provenance(self) -> None:
        pages = expand_pages([hit("doc:5:2", 5, "second part.", 0.7)], self.index)

        self.assertEqual(pages[0].chunk_id, "doc:5:2")
        self.assertAlmostEqual(pages[0].score, 0.7, places=5)

    def test_repeat_hits_on_one_page_cost_one_source(self) -> None:
        hits = [
            hit("doc:5:1", 5, "first part,", 0.9),
            hit("doc:5:2", 5, "second part.", 0.8),
            hit("doc:9:1", 9, "a different page", 0.7),
        ]
        pages = expand_pages(hits, self.index)

        self.assertEqual([page.page for page in pages], [5, 9])
        self.assertAlmostEqual(pages[0].score, 0.9, places=5)

    def test_the_limit_counts_pages_not_chunks(self) -> None:
        hits = [
            hit("doc:5:1", 5, "first part,", 0.9),
            hit("doc:5:2", 5, "second part.", 0.8),
            hit("doc:9:1", 9, "a different page", 0.7),
        ]

        self.assertEqual([page.page for page in expand_pages(hits, self.index, limit=1)], [5])

    def test_search_pages_ranks_chunks_then_widens_the_winners(self) -> None:
        index = SearchIndex(
            np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]]), self.records
        )

        with mock.patch("src.search.embed_texts", return_value=np.array([[0.0, 5.0]])):
            pages = search_pages("anything", k=1, index=index, hybrid=False)

        self.assertEqual(len(pages), 1)
        self.assertEqual(pages[0].page, 5)
        self.assertEqual(pages[0].text, "first part,\nsecond part.")


class HybridRankingTest(unittest.TestCase):
    """Cosine and BM25 fused by rank, with the repeated-term gate."""

    def index(self) -> SearchIndex:
        return SearchIndex(
            np.array(
                [
                    [1.00, 0.00],  # p1: closest to the query, wrong topic
                    [0.85, 0.15],  # p2: the right topic
                    [0.80, 0.20],  # p2, second chunk
                    [0.70, 0.30],  # p3
                    [0.60, 0.40],  # p4
                    [0.50, 0.50],  # p5
                ],
                dtype=np.float32,
            ),
            [
                record("alpha:1:1", 1, "button circuit state diagram"),
                record("alpha:2:1", 2, "process states running ready blocked"),
                record("alpha:2:2", 2, "blocked waiting for io"),
                record("alpha:3:1", 3, "process creation fork exec"),
                record("alpha:4:1", 4, "process scheduling"),
                record("alpha:5:1", 5, "process memory"),
            ],
        )

    def pages(self, question: str, *, k: int = 5, hybrid: bool = True, **kwargs):
        with mock.patch("src.search.embed_texts", return_value=np.array([[1.0, 0.0]])):
            return search_pages(question, k=k, index=self.index(), hybrid=hybrid, **kwargs)

    def test_the_cosine_winner_is_not_automatically_first(self) -> None:
        pages = self.pages("process states")

        self.assertNotEqual(pages[0].page, 1)
        self.assertIn(1, [page.page for page in pages])

    def test_turning_hybrid_off_reproduces_the_cosine_order(self) -> None:
        pages = self.pages("process states", hybrid=False)

        self.assertEqual(pages[0].page, 1)

    def test_a_repeated_term_removes_pages_without_it(self) -> None:
        pages = self.pages("process process states", k=5)

        self.assertNotIn(1, [page.page for page in pages])
        self.assertEqual(len(pages), 4)

    def test_the_gate_is_ignored_when_it_would_leave_too_few_pages(self) -> None:
        pages = self.pages("flux capacitor flux capacitor", k=5)

        self.assertEqual(len(pages), 5)

    def test_a_page_with_several_chunks_appears_once(self) -> None:
        pages = self.pages("process blocked")

        self.assertEqual([page.page for page in pages].count(2), 1)
        page_two = next(page for page in pages if page.page == 2)
        self.assertIn("process states running ready blocked", page_two.text)
        self.assertIn("blocked waiting for io", page_two.text)

    def test_document_scope_applies_before_the_rankings(self) -> None:
        index = SearchIndex(
            np.array([[1.0, 0.0], [0.8, 0.2], [0.9, 0.1]], dtype=np.float32),
            [
                record("alpha:1:1", 1, "process states"),
                record("alpha:2:1", 2, "process creation"),
                record("beta:1:1", 1, "process states"),
            ],
        )
        with mock.patch("src.search.embed_texts", return_value=np.array([[1.0, 0.0]])):
            pages = search_pages(
                "process states", k=5, index=index, doc_id="beta", hybrid=True
            )

        self.assertEqual([page.doc_id for page in pages], ["beta"])

    def test_an_unknown_document_is_still_an_error(self) -> None:
        with mock.patch("src.search.embed_texts", return_value=np.array([[1.0, 0.0]])):
            with self.assertRaises(SearchError) as caught:
                search_pages("q", index=self.index(), doc_id="gamma", hybrid=True)

        self.assertIn("gamma", str(caught.exception))


class DocumentScopeTest(unittest.TestCase):
    """`--doc` is a submatrix multiply: only that document's rows are ranked."""

    def setUp(self) -> None:
        self.index = SearchIndex(
            np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]]),
            [
                record("alpha:1:1", 1, "alpha page"),
                record("alpha:2:1", 2, "alpha page two"),
                record("beta:1:1", 1, "beta page"),
            ],
        )

    def test_documents_are_listed_sorted(self) -> None:
        self.assertEqual(self.index.documents(), ["alpha", "beta"])

    def test_a_scoped_query_returns_only_that_document(self) -> None:
        hits = self.index.search_vector(np.array([1.0, 0.0]), k=5, doc_id="beta")

        self.assertEqual([hit.doc_id for hit in hits], ["beta"])

    def test_a_scoped_query_ranks_within_the_document(self) -> None:
        hits = self.index.search_vector(np.array([1.0, 0.0]), k=1, doc_id="alpha")

        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].doc_id, "alpha")

    def test_an_unknown_document_names_the_known_ones(self) -> None:
        with self.assertRaises(SearchError) as caught:
            self.index.search_vector(np.array([1.0, 0.0]), doc_id="gamma")

        self.assertIn("gamma", str(caught.exception))
        self.assertIn("alpha, beta", str(caught.exception))

    def test_search_passes_the_document_filter_through(self) -> None:
        with mock.patch("src.search.embed_texts", return_value=np.array([[1.0, 0.0]])):
            hits = search("anything", index=self.index, k=1, doc_id="beta")

        self.assertEqual([hit.doc_id for hit in hits], ["beta"])


if __name__ == "__main__":
    unittest.main()
