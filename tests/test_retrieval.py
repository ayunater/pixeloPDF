"""Rank fusion and the optional page-image retrieval service."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

from src import retrieval
from src.retrieval import (
    VisualService,
    fuse_pages,
    retrieve_pages,
)
from src.search import PageHit, SearchIndex
from src.visual import (
    VisualError,
    VisualIndex,
    VisualUnavailable,
    build_document,
)
from tests.helpers import make_pdf
from tests.test_visual import FakeEmbedder


def page(doc_id: str, number: int, text: str = "page text", score: float = 0.5) -> PageHit:
    return PageHit(
        chunk_id=f"{doc_id}:{number}:1",
        doc_id=doc_id,
        page=number,
        text=text,
        score=score,
    )


class FusionTest(unittest.TestCase):
    def test_pages_in_both_lists_get_both_reciprocal_rank_contributions(self) -> None:
        text = [page("d", 1), page("d", 2)]
        visual = [page("d", 3, "seen"), page("d", 2, "seen")]

        fused = fuse_pages(text, visual, k=3)

        self.assertEqual([hit.page for hit in fused], [2, 1, 3])
        self.assertEqual(fused[0].text, "page text")  # text hit object kept
        self.assertEqual(fused[0].score, 0.5)

    def test_equal_text_only_and_visual_only_scores_keep_the_text_page_first(self) -> None:
        fused = fuse_pages([page("d", 1)], [page("d", 2, "seen")], k=2)
        self.assertEqual([hit.page for hit in fused], [1, 2])

    def test_visual_only_pages_without_text_are_not_sent_to_the_prompt(self) -> None:
        fused = fuse_pages(
            [page("d", 1)],
            [page("d", 9, ""), page("d", 3, "   "), page("d", 4, "figure words")],
            k=3,
        )
        self.assertEqual([hit.page for hit in fused], [1, 4])

    def test_duplicates_within_one_list_are_ignored(self) -> None:
        fused = fuse_pages(
            [page("d", 1), page("d", 1)],
            [page("d", 2, "seen"), page("d", 2, "seen")],
            k=2,
        )
        self.assertEqual([hit.page for hit in fused], [1, 2])

    def test_k_limits_the_fused_result(self) -> None:
        text = [page("d", n) for n in range(1, 6)]
        self.assertEqual(len(fuse_pages(text, [], k=2)), 2)
        self.assertEqual(len(fuse_pages(text, [], k=0)), 1)


class RetrievePagesTest(unittest.TestCase):
    def test_no_visual_index_returns_text_hits_unchanged(self) -> None:
        text = [page("d", 1)]
        self.assertEqual(
            retrieve_pages("q", k=5, text_hits=text, visual=None), text
        )

    def test_missing_runtime_degrades_to_text_hits(self) -> None:
        class Unavailable:
            def search(self, *args, **kwargs):
                raise VisualUnavailable("needs torch in the selected interpreter")

        text = [page("d", 1)]
        hits = retrieve_pages(
            "q", k=5, text_hits=text, visual=Unavailable(), index=object()
        )
        self.assertEqual(hits, text)

    def test_a_real_index_failure_is_not_hidden(self) -> None:
        class Broken:
            def search(self, *args, **kwargs):
                raise VisualError("bad vectors")

        with self.assertRaises(VisualError):
            retrieve_pages(
                "q",
                k=5,
                text_hits=[page("d", 1)],
                visual=Broken(),
                index=object(),
            )

    def test_doc_scope_and_pool_are_forwarded_to_the_visual_index(self) -> None:
        class Recording:
            def __init__(self) -> None:
                self.kwargs = None

            def search(self, question, **kwargs):
                self.kwargs = kwargs
                return []

        visual = Recording()
        retrieve_pages(
            "q",
            k=4,
            text_hits=[],
            visual=visual,
            index=object(),
            doc_id="paper",
            visual_pool=7,
        )
        self.assertEqual(visual.kwargs, {"k": 7, "doc_id": "paper", "embedder": None})

    def test_fuses_visual_pages_with_text_pages(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "visual"
            pdf = make_pdf(Path(tmp) / "notes.pdf", ["one", "two", "three"])
            build_document(
                pdf,
                doc_id="notes",
                root=root,
                cache_dir=Path(tmp) / "pages",
                embedder=FakeEmbedder(),
            )
            visual = VisualIndex.load(root)
            records = [
                {"chunk_id": "notes:1:1", "doc_id": "notes", "page": 1, "text": "one"},
                {"chunk_id": "notes:2:1", "doc_id": "notes", "page": 2, "text": "two"},
            ]
            text_index = SearchIndex(np.ones((2, 4), dtype=np.float32), records)
            hits = retrieve_pages(
                "anything",
                k=3,
                text_hits=[page("notes", 1)],
                visual=visual,
                visual_embedder=FakeEmbedder(),
                index=text_index,
            )

        # p3 is the best image match but has no text record, so the prompt
        # cannot use it; p2 enters from its image score and p1 keeps its text.
        self.assertEqual([hit.page for hit in hits], [1, 2])
        self.assertEqual(hits[0].text, "page text")
        self.assertEqual(hits[1].text, "two")


class VisualServiceTest(unittest.TestCase):
    def test_missing_root_degrades_without_calling_the_embedder(self) -> None:
        called = []
        service = VisualService(
            root=Path(tempfile.gettempdir()) / "definitely-not-a-visual-index",
            embedder_factory=lambda name: called.append(name),
        )
        self.assertEqual(service.search_components(), (None, None))
        self.assertEqual(called, [])

    def test_corrupt_index_is_reported_not_swallowed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "broken"
            folder.mkdir()
            (folder / "meta.json").write_text("{bad json", encoding="utf-8")
            (folder / "p0001.npy").write_bytes(b"x")
            service = VisualService(root=root)
            with self.assertRaises(VisualError):
                service.search_components()

    def test_index_and_embedder_are_cached(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "visual"
            pdf = make_pdf(Path(tmp) / "notes.pdf", ["one"])
            build_document(
                pdf,
                doc_id="notes",
                root=root,
                cache_dir=Path(tmp) / "pages",
                embedder=FakeEmbedder(),
            )
            factory = mock.Mock(side_effect=lambda model: FakeEmbedder(model))
            service = VisualService(
                root=root, embedder_factory=factory, model="fake-colsmol"
            )

            first = service.search_components()
            second = service.search_components()

            self.assertIs(first[0], second[0])
            self.assertIs(first[1], second[1])
            self.assertEqual(first[0].documents(), ["notes"])
            factory.assert_called_once()

    def test_a_model_mismatch_degrades_to_text_instead_of_using_wrong_vectors(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "visual"
            pdf = make_pdf(Path(tmp) / "notes.pdf", ["one"])
            build_document(
                pdf,
                doc_id="notes",
                root=root,
                cache_dir=Path(tmp) / "pages",
                embedder=FakeEmbedder("old-model"),
            )
            called = []
            service = VisualService(
                root=root,
                embedder_factory=lambda name: called.append(name),
                model="new-model",
            )
            with self.assertLogs("src.retrieval", level="WARNING") as logs:
                self.assertEqual(service.search_components(), (None, None))
            self.assertEqual(called, [])
            self.assertTrue(any("old-model" in line for line in logs.output))

    def test_missing_embedder_runtime_degrades(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "visual"
            pdf = make_pdf(Path(tmp) / "notes.pdf", ["one"])
            build_document(
                pdf,
                doc_id="notes",
                root=root,
                cache_dir=Path(tmp) / "pages",
                embedder=FakeEmbedder(),
            )

            def unavailable(name):
                raise VisualUnavailable("install torch")

            service = VisualService(root=root, embedder_factory=unavailable)
            self.assertEqual(service.search_components(), (None, None))

    def test_build_uses_a_staged_root_and_does_not_touch_the_live_cache(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "visual"
            pdf = make_pdf(Path(tmp) / "notes.pdf", ["one"])
            first = make_pdf(Path(tmp) / "first.pdf", ["alpha"])
            build_document(
                first,
                doc_id="first",
                root=root,
                cache_dir=Path(tmp) / "pages",
                embedder=FakeEmbedder("fake-colsmol"),
            )
            service = VisualService(
                root=root,
                embedder_factory=lambda model: FakeEmbedder(model),
            )
            live = service.search_index()
            self.assertEqual(live.documents(), ["first"])

            stage = Path(tmp) / "stage"
            stage.mkdir()
            summary = service.build(
                pdf,
                doc_id="notes",
                root=stage,
                progress=lambda *args: None,
            )

            self.assertEqual(summary["built"], 1)
            self.assertTrue((stage / "notes" / "meta.json").is_file())
            self.assertFalse((root / "notes").exists())
            self.assertIs(service.search_index(), live)
            service.invalidate()
            self.assertEqual(service.search_index().documents(), ["first"])

    def test_build_checks_the_live_model_against_staged_uploads(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "visual"
            old = make_pdf(Path(tmp) / "old.pdf", ["alpha"])
            new = make_pdf(Path(tmp) / "new.pdf", ["beta"])
            build_document(
                old,
                doc_id="old",
                root=root,
                cache_dir=Path(tmp) / "pages",
                embedder=FakeEmbedder("fake-colsmol"),
            )
            service = VisualService(
                root=root,
                model="fake-colsmol",
                embedder_factory=lambda model: FakeEmbedder(model),
            )
            stage = Path(tmp) / "stage"
            stage.mkdir()
            service.build(new, doc_id="new", root=stage)
            self.assertTrue((stage / "new" / "meta.json").is_file())

    def test_check_available_gives_the_install_hint(self) -> None:
        attempts = [
            {
                "python": "C:/fake/python.exe",
                "ok": False,
                "missing": ["torch"],
                "error": "missing: torch",
            }
        ]
        service = VisualService()
        with mock.patch(
            "src.retrieval.vision_env.select_interpreter",
            return_value=(None, None, attempts),
        ):
            with self.assertRaises(VisualUnavailable) as caught:
                service.check_available()
        message = str(caught.exception)
        self.assertIn("Settings -> Page-image retrieval", message)
        self.assertIn("torch", message)

    def test_reset_closes_cached_embedders_and_drops_the_index(self) -> None:
        closed = []

        class Fake:
            def close(self):
                closed.append(True)

        service = VisualService(root=Path(tempfile.gettempdir()), model="m")
        service._embedders["m"] = Fake()
        service._index = object()
        service._index_loaded = True
        service.reset()
        self.assertEqual(closed, [True])
        self.assertEqual(service._embedders, {})
        self.assertIsNone(service._index)

    def test_unavailable_build_records_the_reason_for_the_upload_ui(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pdf = make_pdf(Path(tmp) / "notes.pdf", ["one"])
            stage = Path(tmp) / "stage"
            stage.mkdir()

            def unavailable(name):
                raise VisualUnavailable("install torch first")

            service = VisualService(
                root=Path(tmp) / "visual", embedder_factory=unavailable, model="m"
            )
            with self.assertRaises(VisualUnavailable):
                service.build(pdf, doc_id="notes", root=stage)
            self.assertEqual(service.last_visual, {"unavailable": "install torch first"})


if __name__ == "__main__":
    unittest.main()
