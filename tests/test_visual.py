"""Page-image retrieval: MaxSim maths, resumable page files, ranking order.

No torch and no model download: a fake embedder gives each page number a known
patch matrix, so the expected ranking is arithmetic. The renderer is the real
one on a three-page test PDF, so the path convention is exercised too.
"""

from __future__ import annotations

import json
import os
import re
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

from src.search import SearchIndex
from src import paths
from src import visual as visual_module
from src.visual import (
    ColSmolEmbedder,
    VisualError,
    VisualIndex,
    VisualUnavailable,
    build_document,
    main,
    max_sim,
    resolve_runtime,
    visual_pages,
)
from tests.helpers import make_pdf

_PAGE = re.compile(r"-p(\d+)-d\d+\.png$")


class FakeEmbedder:
    """Query is two patches (e0, e1); a page's patches depend on its number.

    p1 has neither query direction (0.0), p2 has the first (1.0), p3 has both
    (2.0), so the only correct ranking is p3, p2, p1.
    """

    def __init__(self, model_name: str = "fake-colsmol", dim: int = 4) -> None:
        self.model_name = model_name
        self.dim = dim
        self.encoded: list[str] = []
        self.batches: list[list[str]] = []
        self.queries: list[str] = []

    def encode_query(self, texts) -> list[np.ndarray]:
        self.queries.extend(texts)
        query = np.zeros((2, self.dim), dtype=np.float32)
        query[0, 0] = 1.0
        query[1, 1] = 1.0
        return [query.copy() for _ in texts]

    def encode_document(self, images) -> list[np.ndarray]:
        self.batches.append([Path(image).name for image in images])
        out = []
        for image in images:
            self.encoded.append(Path(image).name)
            match = _PAGE.search(Path(image).name)
            if match is None:
                raise AssertionError(f"unexpected render name {image}")
            page = int(match.group(1))
            vectors = np.zeros((2, self.dim), dtype=np.float32)
            if page == 1:
                vectors[0, 2] = 1.0
                vectors[1, 3] = 1.0
            elif page == 2:
                vectors[0, 0] = 1.0
                vectors[1, 2] = 1.0
            else:
                vectors[0, 0] = 1.0
                vectors[1, 1] = 1.0
            out.append(vectors)
        return out


class MaxSimTest(unittest.TestCase):
    def test_sums_the_best_match_per_query_patch(self) -> None:
        query = np.array([[1, 0], [0, 1]], dtype=np.float32)
        page = np.array([[1, 0], [0.5, 0.5]], dtype=np.float32)
        # patch 0 best = 1.0 (row 0), patch 1 best = 0.5 (row 1 or 2)
        self.assertAlmostEqual(max_sim(query, page), 1.5)

    def test_rejects_mismatched_dimensions(self) -> None:
        with self.assertRaises(VisualError):
            max_sim(np.ones((2, 3)), np.ones((2, 4)))

    def test_rejects_empty_or_wrong_rank(self) -> None:
        with self.assertRaises(VisualError):
            max_sim(np.ones((0, 4)), np.ones((2, 4)))
        with self.assertRaises(VisualError):
            max_sim(np.ones((4,)), np.ones((2, 4)))

    def test_multi_token_page_beats_a_single_match(self) -> None:
        query = np.array([[1, 0], [0, 1]], dtype=np.float32)
        both = np.array([[1, 0], [0, 1]], dtype=np.float32)
        one = np.array([[1, 0], [1, 0], [1, 0]], dtype=np.float32)
        self.assertGreater(max_sim(query, both), max_sim(query, one))


class VisualIndexTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)
        self.pdf = make_pdf(self.tmp / "notes.pdf", ["one", "two", "three"])
        self.root = self.tmp / "visual"
        self.cache = self.tmp / "pages"
        self.embedder = FakeEmbedder()
        self.summary = build_document(
            self.pdf,
            doc_id="notes",
            root=self.root,
            cache_dir=self.cache,
            embedder=self.embedder,
        )

    def index(self) -> VisualIndex:
        return VisualIndex.load(self.root)

    def test_writes_one_file_per_page_and_metadata(self) -> None:
        self.assertEqual(self.summary["built"], 3)
        self.assertEqual(self.summary["skipped"], 0)
        folder = self.root / "notes"
        files = sorted(path.name for path in folder.glob("p*.npy"))
        self.assertEqual(files, ["p0001.npy", "p0002.npy", "p0003.npy"])
        meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
        self.assertEqual(meta["format"], 1)
        self.assertEqual(meta["doc_id"], "notes")
        self.assertEqual(meta["model"], "fake-colsmol")
        self.assertEqual(meta["pages"], 3)
        self.assertEqual(meta["dim"], 4)
        loaded = np.load(folder / "p0003.npy", allow_pickle=False)
        self.assertEqual(loaded.dtype, np.float16)
        self.assertEqual(loaded.shape, (2, 4))

    def test_search_ranks_by_maxsim(self) -> None:
        hits = self.index().search("anything", k=3, embedder=FakeEmbedder())
        self.assertEqual([hit.page for hit in hits], [3, 2, 1])
        self.assertAlmostEqual(hits[0].score, 2.0)
        self.assertAlmostEqual(hits[1].score, 1.0)
        self.assertAlmostEqual(hits[2].score, 0.0)
        self.assertTrue(all(hit.doc_id == "notes" for hit in hits))

    def test_k_limits_the_result(self) -> None:
        hits = self.index().search("anything", k=1, embedder=FakeEmbedder())
        self.assertEqual([hit.page for hit in hits], [3])

    def test_empty_question_is_refused(self) -> None:
        with self.assertRaises(VisualError):
            self.index().search("   ", embedder=FakeEmbedder())

    def test_searches_only_the_built_document(self) -> None:
        index = self.index()
        hits = index.search("anything", k=3, doc_id="notes", embedder=FakeEmbedder())
        self.assertEqual(len(hits), 3)
        with self.assertRaises(VisualError):
            index.search("anything", doc_id="elsewhere", embedder=FakeEmbedder())

    def test_resume_skips_pages_that_already_exist(self) -> None:
        embedder = FakeEmbedder()
        again = build_document(
            self.pdf,
            doc_id="notes",
            root=self.root,
            cache_dir=self.cache,
            embedder=embedder,
        )
        self.assertEqual(again["built"], 0)
        self.assertEqual(again["skipped"], 3)
        self.assertEqual(embedder.encoded, [])

    def test_a_partial_build_finishes_only_the_missing_pages(self) -> None:
        (self.root / "notes" / "p0002.npy").unlink()
        embedder = FakeEmbedder()
        again = build_document(
            self.pdf,
            doc_id="notes",
            root=self.root,
            cache_dir=self.cache,
            embedder=embedder,
        )
        self.assertEqual(again["built"], 1)
        self.assertEqual(again["skipped"], 2)
        self.assertEqual(len(embedder.encoded), 1)

    def test_force_re_encodes_every_page(self) -> None:
        embedder = FakeEmbedder()
        again = build_document(
            self.pdf,
            doc_id="notes",
            root=self.root,
            cache_dir=self.cache,
            embedder=embedder,
            force=True,
        )
        self.assertEqual(again["built"], 3)
        self.assertEqual(len(embedder.encoded), 3)

    def test_a_changed_pdf_needs_force(self) -> None:
        edited = make_pdf(self.tmp / "notes.pdf", ["one", "two", "three!"])
        with self.assertRaises(VisualError):
            build_document(
                edited,
                doc_id="notes",
                root=self.root,
                cache_dir=self.cache,
                embedder=FakeEmbedder(),
            )
        forced = build_document(
            edited,
            doc_id="notes",
            root=self.root,
            cache_dir=self.cache,
            embedder=FakeEmbedder(),
            force=True,
        )
        self.assertEqual(forced["built"], 3)

    def test_a_different_model_needs_force(self) -> None:
        with self.assertRaises(VisualError):
            build_document(
                self.pdf,
                doc_id="notes",
                root=self.root,
                cache_dir=self.cache,
                embedder=FakeEmbedder("other-colsmol"),
            )

    def test_search_refuses_an_encoder_for_another_model(self) -> None:
        with self.assertRaises(VisualError):
            self.index().search("anything", embedder=FakeEmbedder("other-colsmol"))

    def test_missing_index_names_the_rebuild_command(self) -> None:
        with self.assertRaises(VisualError) as caught:
            VisualIndex.load(self.tmp / "nowhere")
        self.assertIn("rebuild-visual", str(caught.exception))
        self.assertIn("Settings", str(caught.exception))

    def test_unknown_document_lists_the_built_ones(self) -> None:
        with self.assertRaises(VisualError) as caught:
            VisualIndex.load(self.root, doc_id="other")
        self.assertIn("notes", str(caught.exception))

    def test_pages_limit_builds_a_subset(self) -> None:
        summary = build_document(
            self.pdf,
            doc_id="first-two",
            pages=[1, 2],
            root=self.root,
            cache_dir=self.cache,
            embedder=FakeEmbedder(),
        )
        self.assertEqual(summary["pages"], 2)
        hits = VisualIndex.load(self.root).search(
            "anything", k=5, doc_id="first-two", embedder=FakeEmbedder()
        )
        self.assertEqual([hit.page for hit in hits], [2, 1])

    def test_out_of_range_pages_are_refused(self) -> None:
        with self.assertRaises(VisualError):
            build_document(
                self.pdf,
                doc_id="bad",
                pages=[4],
                root=self.root,
                cache_dir=self.cache,
                embedder=FakeEmbedder(),
            )

    def test_progress_is_called_once_per_page(self) -> None:
        seen = []
        build_document(
            self.pdf,
            doc_id="progress",
            root=self.root,
            cache_dir=self.cache,
            embedder=FakeEmbedder(),
            progress=lambda page, total, seconds: seen.append((page, total)),
        )
        self.assertEqual(seen, [(1, 3), (2, 3), (3, 3)])

    def test_pages_are_encoded_in_batches(self) -> None:
        pdf = make_pdf(
            self.tmp / "five.pdf", ["one", "two", "three", "four", "five"]
        )
        embedder = FakeEmbedder()
        seen = []
        summary = build_document(
            pdf,
            doc_id="batched",
            root=self.root,
            cache_dir=self.cache,
            embedder=embedder,
            batch_size=2,
            progress=lambda page, total, seconds: seen.append((page, total)),
        )
        self.assertEqual(summary["built"], 5)
        self.assertEqual([len(batch) for batch in embedder.batches], [2, 2, 1])
        self.assertEqual(
            seen, [(1, 5), (2, 5), (3, 5), (4, 5), (5, 5)]
        )

    def test_a_short_batch_reply_is_refused(self) -> None:
        class ShortEmbedder(FakeEmbedder):
            def encode_document(self, images):
                return super().encode_document(images)[:1]

        with self.assertRaises(VisualError) as caught:
            build_document(
                self.pdf,
                doc_id="short",
                root=self.root,
                cache_dir=self.cache,
                embedder=ShortEmbedder(),
                batch_size=3,
            )
        self.assertIn("3 images", str(caught.exception))

    def test_batch_size_must_be_positive(self) -> None:
        with self.assertRaises(VisualError):
            build_document(
                self.pdf,
                doc_id="badbatch",
                root=self.root,
                cache_dir=self.cache,
                embedder=FakeEmbedder(),
                batch_size=0,
            )

    def test_confirm_false_stops_before_the_first_batch(self) -> None:
        embedder = FakeEmbedder()
        asked = []
        summary = build_document(
            self.pdf,
            doc_id="no-start",
            root=self.root,
            cache_dir=self.cache,
            embedder=embedder,
            batch_size=2,
            confirm=lambda pages: asked.append(pages) or False,
        )
        self.assertTrue(summary["stopped"])
        self.assertEqual(summary["built"], 0)
        self.assertEqual(embedder.batches, [])
        self.assertEqual(asked, [[1, 2]])
        self.assertFalse((self.root / "no-start" / "p0001.npy").exists())

    def test_confirm_no_stops_between_batches(self) -> None:
        embedder = FakeEmbedder()
        answers = iter([True, False])
        asked = []

        def confirm(pages):
            asked.append(pages)
            return next(answers)

        summary = build_document(
            self.pdf,
            doc_id="second-no",
            root=self.root,
            cache_dir=self.cache,
            embedder=embedder,
            batch_size=2,
            confirm=confirm,
        )
        self.assertTrue(summary["stopped"])
        self.assertEqual(summary["built"], 2)
        self.assertEqual(asked, [[1, 2], [3]])
        self.assertEqual([len(batch) for batch in embedder.batches], [2])
        self.assertTrue((self.root / "second-no" / "p0002.npy").exists())
        self.assertFalse((self.root / "second-no" / "p0003.npy").exists())


class VisualPagesTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)
        self.pdf = make_pdf(self.tmp / "notes.pdf", ["one", "two", "three"])
        self.root = self.tmp / "visual"
        build_document(
            self.pdf,
            doc_id="notes",
            root=self.root,
            cache_dir=self.tmp / "pages",
            embedder=FakeEmbedder(),
        )

    def test_joins_the_page_text_and_keeps_pages_without_text(self) -> None:
        records = [
            {"chunk_id": "c1", "doc_id": "notes", "page": 1, "text": "first chunk"},
            {"chunk_id": "c2", "doc_id": "notes", "page": 1, "text": "second chunk"},
            {"chunk_id": "c3", "doc_id": "notes", "page": 2, "text": "page two"},
        ]
        vectors = np.ones((3, 4), dtype=np.float32)
        text_index = SearchIndex(vectors, records)
        visual = VisualIndex.load(self.root, doc_id="notes")
        pages = visual_pages(
            "anything",
            k=3,
            index=text_index,
            visual=visual,
            embedder=FakeEmbedder(),
        )
        self.assertEqual([page.page for page in pages], [3, 2, 1])
        by_page = {page.page: page for page in pages}
        self.assertEqual(by_page[1].text, "first chunk\nsecond chunk")
        self.assertEqual(by_page[1].chunk_id, "c1")
        self.assertEqual(by_page[3].text, "")
        self.assertEqual(by_page[3].chunk_id, "")
        self.assertAlmostEqual(by_page[3].score, 2.0)

    def test_cli_prints_rank_score_and_page(self) -> None:
        from io import StringIO
        from unittest import mock

        visual = VisualIndex.load(self.root, doc_id="notes")
        with mock.patch.object(
            VisualIndex, "load", return_value=visual
        ), mock.patch.object(
            visual_module, "ColSmolEmbedder", lambda model: FakeEmbedder(model)
        ), mock.patch("sys.stdout", new=StringIO()) as out:
            code = main(["anything", "-k", "2", "--doc", "notes"])
        self.assertEqual(code, 0)
        text = out.getvalue()
        self.assertIn("1.   2.00  notes p3", text)
        self.assertIn("2.   1.00  notes p2", text)
        self.assertNotIn("p1", text)


class ColSmolEmbedderTest(unittest.TestCase):
    def test_constructing_does_not_load_torch(self) -> None:
        embedder = ColSmolEmbedder("vidore/colSmol-500M")
        self.assertEqual(embedder.model_name, "vidore/colSmol-500M")
        self.assertEqual(embedder.device, "auto")
        self.assertEqual(embedder.dtype, "auto")
        self.assertIsNone(embedder._model)

    def _fake_worker(self, tmp: Path, script: str) -> Path:
        path = tmp / "fake_worker.py"
        path.write_text(script, encoding="utf-8")
        return path

    _WORKER = r'''
import json, os, sys
import numpy as np

mode = os.environ.get("FAKE_WORKER_MODE", "ok")
for line in sys.stdin:
    request = json.loads(line)
    op = request.get("op")
    if op == "load":
        if mode == "unavailable":
            print(json.dumps({"ok": False, "code": "unavailable", "error": "missing torch"}), flush=True)
        elif mode == "error":
            print(json.dumps({"ok": False, "code": "error", "error": "weights corrupt"}), flush=True)
        else:
            print(json.dumps({"ok": True, "op": "load", "model": request.get("model"), "device": "xpu", "dtype": "bfloat16"}), flush=True)
    elif op == "encode":
        if mode == "crash":
            sys.exit(3)
        names = request.get("texts") if request.get("kind") == "query" else request.get("images")
        count = len(names or [])
        if mode == "short":
            count = max(0, count - 1)
        arrays = {str(i): np.full((2, 3), i + 1, dtype=np.float32) for i in range(count)}
        np.savez(request["out"], **arrays)
        print(json.dumps({"ok": True, "op": "encode", "count": count, "dim": 3}), flush=True)
    elif op == "shutdown":
        print(json.dumps({"ok": True, "op": "shutdown"}), flush=True)
        break
    else:
        print(json.dumps({"ok": False, "code": "error", "error": "bad op"}), flush=True)
'''

    def test_missing_worker_runtime_becomes_a_setup_hint(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            worker = self._fake_worker(Path(tmp), self._WORKER)
            embedder = ColSmolEmbedder(
                "vidore/colSmol-500M", python=sys.executable, worker_script=worker
            )
            self.addCleanup(embedder.close)
            with mock.patch.dict(os.environ, {"FAKE_WORKER_MODE": "unavailable"}):
                with self.assertRaises(VisualUnavailable) as caught:
                    embedder.encode_query(["x"])
        self.assertIn("Settings -> Page-image retrieval", str(caught.exception))
        self.assertIn("missing torch", str(caught.exception))

    def test_worker_load_error_is_a_visual_error_not_unavailable(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            worker = self._fake_worker(Path(tmp), self._WORKER)
            embedder = ColSmolEmbedder(
                "vidore/colSmol-500M", python=sys.executable, worker_script=worker
            )
            self.addCleanup(embedder.close)
            with mock.patch.dict(os.environ, {"FAKE_WORKER_MODE": "error"}):
                with self.assertRaises(VisualError) as caught:
                    embedder.encode_query(["x"])
        self.assertIn("weights corrupt", str(caught.exception))

    def test_worker_round_trip_returns_query_and_document_vectors(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            worker = self._fake_worker(Path(tmp), self._WORKER)
            embedder = ColSmolEmbedder(
                "vidore/colSmol-500M", python=sys.executable, worker_script=worker
            )
            self.addCleanup(embedder.close)
            with mock.patch.dict(os.environ, {"FAKE_WORKER_MODE": "ok"}):
                queries = embedder.encode_query(["first", "second"])
                pages = embedder.encode_document(["p1.png", "p2.png", "p3.png"])
                process = embedder._process
            self.assertEqual([array.shape for array in queries], [(2, 3), (2, 3)])
            self.assertEqual(len(pages), 3)
            self.assertEqual(embedder.device, "xpu")
            self.assertEqual(embedder.dtype, "bfloat16")
            self.assertEqual(embedder._python_path, sys.executable)
            embedder.close()
            self.assertIsNotNone(process)
            self.assertIsNotNone(process.poll())
            self.assertIsNone(embedder._process)

    def test_worker_short_reply_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            worker = self._fake_worker(Path(tmp), self._WORKER)
            embedder = ColSmolEmbedder(
                "vidore/colSmol-500M", python=sys.executable, worker_script=worker
            )
            self.addCleanup(embedder.close)
            with mock.patch.dict(os.environ, {"FAKE_WORKER_MODE": "short"}):
                with self.assertRaises(VisualError) as caught:
                    embedder.encode_query(["first", "second"])
        self.assertIn("1 arrays for 2 inputs", str(caught.exception))

    def test_worker_crash_is_reported_as_a_visual_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            worker = self._fake_worker(Path(tmp), self._WORKER)
            embedder = ColSmolEmbedder(
                "vidore/colSmol-500M", python=sys.executable, worker_script=worker
            )
            self.addCleanup(embedder.close)
            with mock.patch.dict(os.environ, {"FAKE_WORKER_MODE": "crash"}):
                with self.assertRaises(VisualError) as caught:
                    embedder.encode_query(["x"])
        self.assertIn("vision worker", str(caught.exception))

    def test_missing_interpreter_is_unavailable_with_hint(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            embedder = ColSmolEmbedder(
                "vidore/colSmol-500M",
                python=str(Path(tmp) / "no-such-python.exe"),
            )
            self.addCleanup(embedder.close)
            with self.assertRaises(VisualUnavailable) as caught:
                embedder.encode_query(["x"])
        self.assertIn("Settings -> Page-image retrieval", str(caught.exception))
        self.assertIn("no-such-python.exe", str(caught.exception))

    def test_frozen_bundle_dir_is_added_to_path_for_xpu_adapters(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "ur_adapter_level_zero.dll").write_bytes(b"adapter")
            env = {"PATH": r"C:\Windows\System32"}
            with mock.patch.object(visual_module.sys, "frozen", True, create=True), \
                 mock.patch.object(paths, "resource_root", return_value=root), \
                 mock.patch.dict(os.environ, env, clear=False):
                visual_module._add_frozen_runtime_to_path()
                entries = os.environ["PATH"].split(os.pathsep)
                self.assertEqual(entries[0], str(root))
                self.assertEqual(entries[1], r"C:\Windows\System32")
                visual_module._add_frozen_runtime_to_path()
                self.assertEqual(os.environ["PATH"].split(os.pathsep), entries)

    def test_source_checkout_does_not_rewrite_path_for_xpu_adapters(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "ur_adapter_level_zero.dll").write_bytes(b"adapter")
            env = {"PATH": r"C:\Windows\System32"}
            with mock.patch.object(visual_module.sys, "frozen", False, create=True), \
                 mock.patch.object(paths, "resource_root", return_value=root), \
                 mock.patch.dict(os.environ, env, clear=False):
                visual_module._add_frozen_runtime_to_path()
                self.assertEqual(os.environ["PATH"], r"C:\Windows\System32")

    def test_worker_uses_the_app_cache_and_migrates_existing_weights(self) -> None:
        from src import vision_env

        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp) / "home"
            donor = Path(tmp) / "donor"
            snapshot = (
                donor
                / "hub"
                / "models--vidore--colSmol-500M"
                / "snapshots"
                / "rev1"
            )
            snapshot.mkdir(parents=True)
            (snapshot / "config.json").write_text("{}", encoding="utf-8")
            (snapshot / "model.safetensors").write_bytes(b"weights")
            expected = home / "cache" / "huggingface"
            embedder = ColSmolEmbedder("vidore/colSmol-500M")
            env = {paths.HOME_ENV: str(home)}
            with mock.patch.dict(os.environ, env, clear=False), mock.patch.object(
                vision_env, "_default_cache_homes", return_value=[]
            ):
                self.assertEqual(embedder._hf_cache()["path"], str(expected))
                self.assertFalse(embedder._hf_offline())
            with mock.patch.dict(os.environ, env, clear=False), mock.patch.object(
                vision_env, "_default_cache_homes",
                return_value=[(donor, donor / "hub")],
            ):
                self.assertEqual(embedder._hf_home(), str(expected))
                self.assertTrue(embedder._hf_offline())
            copied = (
                expected
                / "hub"
                / "models--vidore--colSmol-500M"
                / "snapshots"
                / "rev1"
                / "model.safetensors"
            )
            self.assertEqual(copied.read_bytes(), b"weights")


def make_fake_torch(*, xpu=False, cuda=False, bf16=True, version="test"):
    class Xpu:
        @staticmethod
        def is_available():
            return xpu

    class Cuda:
        @staticmethod
        def is_available():
            return cuda

        @staticmethod
        def is_bf16_supported():
            return bf16

    return SimpleNamespace(
        xpu=Xpu,
        cuda=Cuda,
        __version__=version,
        float32="float32",
        float16="float16",
        bfloat16="bfloat16",
    )


class RuntimeSelectionTest(unittest.TestCase):
    def test_auto_prefers_xpu_then_cuda_then_cpu(self) -> None:
        self.assertEqual(
            resolve_runtime(make_fake_torch(xpu=True, cuda=True)), ("xpu", "bfloat16")
        )
        self.assertEqual(
            resolve_runtime(make_fake_torch(cuda=True, bf16=True)),
            ("cuda", "bfloat16"),
        )
        self.assertEqual(
            resolve_runtime(make_fake_torch(cuda=True, bf16=False)),
            ("cuda", "float16"),
        )
        self.assertEqual(resolve_runtime(make_fake_torch()), ("cpu", "float32"))

    def test_explicit_cpu_and_dtype_are_honoured(self) -> None:
        runtime = resolve_runtime(make_fake_torch(xpu=True), "cpu", "float32")
        self.assertEqual(runtime, ("cpu", "float32"))
        runtime = resolve_runtime(make_fake_torch(xpu=True), "xpu", "float16")
        self.assertEqual(runtime, ("xpu", "float16"))

    def test_an_unavailable_explicit_device_is_refused_not_silently_downgraded(self) -> None:
        with self.assertRaises(VisualError) as caught:
            resolve_runtime(make_fake_torch(xpu=False), "xpu")
        self.assertIn("xpu", str(caught.exception))
        self.assertIn("Settings -> Page-image retrieval", str(caught.exception))

    def test_unknown_device_or_dtype_is_refused(self) -> None:
        with self.assertRaises(VisualError):
            resolve_runtime(make_fake_torch(), "metal")
        with self.assertRaises(VisualError):
            resolve_runtime(make_fake_torch(), "cpu", "int8")


if __name__ == "__main__":
    unittest.main()
