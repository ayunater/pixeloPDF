"""Rebuilds, deletes and the app CLI run from app storage, not a checkout."""

from __future__ import annotations

import contextlib
import io
import json
import os
import shutil
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from src import cli, embed, paths, rebuild, settings
from src.server import Api, ApiError
from src.visual import VisualUnavailable
from tests.helpers import make_pdf


class FakeEmbedder:
    def __init__(self, *args, **kwargs) -> None:
        self.closed = False

    def close(self) -> None:
        self.closed = True


class RebuildTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.home = self.root / "home"
        self.bundle = self.root / "bundle"
        pdf = self.bundle / "data" / "pdfs" / "paper.pdf"
        pdf.parent.mkdir(parents=True)
        make_pdf(pdf, ["Alpha one two", "Beta three four"])
        manifest = {
            "sources": [
                {
                    "file": "paper.pdf",
                    "title": "Paper",
                    "licence": "test",
                    "topic": "test",
                    "pages": "",
                }
            ]
        }
        (self.bundle / "data" / "sources.json").write_text(
            json.dumps(manifest), encoding="utf-8"
        )
        self.index = self.home / "index"
        patches = [
            mock.patch.object(paths, "resource_root", return_value=self.bundle),
            mock.patch.object(paths, "is_frozen", return_value=True),
            mock.patch.dict(os.environ, {paths.HOME_ENV: str(self.home)}, clear=False),
        ]
        for patcher in patches:
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_added_pdfs_with_a_stale_registry_path_are_found_in_app_uploads(self) -> None:
        uploads = paths.uploads_dir()
        uploads.mkdir(parents=True)
        shutil.copy(self.bundle / "data" / "pdfs" / "paper.pdf", uploads / "notes.pdf")
        (self.index / "library.json").write_text(
            json.dumps(
                {
                    "documents": {
                        "notes": {
                            "path": r"C:\Users\someone\AppData\Local\capstone-rag\index\uploads\notes.pdf",
                            "pages": "all",
                            "title": "Notes",
                        }
                    }
                }
            ),
            encoding="utf-8",
        )

        targets, missing = rebuild.pdf_targets()

        self.assertEqual([item["doc_id"] for item in targets], ["paper", "notes"])
        notes = next(item for item in targets if item["doc_id"] == "notes")
        self.assertEqual(notes["pdf"], uploads / "notes.pdf")
        self.assertEqual(notes["pages"], "")
        self.assertEqual(notes["origin"], "added")
        self.assertEqual(missing, [])

    def test_a_pdf_that_is_gone_is_reported_not_guessed(self) -> None:
        self.index.mkdir(parents=True)
        (self.index / "library.json").write_text(
            json.dumps(
                {
                    "documents": {
                        "gone": {
                            "path": r"C:\nowhere\elsewhere\gone.pdf",
                            "pages": "",
                        }
                    }
                }
            ),
            encoding="utf-8",
        )

        targets, missing = rebuild.pdf_targets()

        self.assertEqual([item["doc_id"] for item in targets], ["paper"])
        self.assertEqual([item["doc_id"] for item in missing], ["gone"])
        self.assertIn("not on disk", missing[0]["reason"])

    def test_a_bundled_pdf_missing_from_the_bundle_is_reported(self) -> None:
        (self.bundle / "data" / "pdfs" / "paper.pdf").unlink()

        targets, missing = rebuild.pdf_targets()

        self.assertEqual(targets, [])
        self.assertEqual(missing[0]["doc_id"], "paper")
        self.assertEqual(missing[0]["reason"], "bundled PDF is not present")

    def test_text_rebuild_swaps_staged_chunks_and_vectors(self) -> None:
        old_chunks = paths.chunks_dir()
        old_chunks.mkdir(parents=True)
        (old_chunks / "stale.jsonl").write_text(
            json.dumps({"chunk_id": "stale:1:1"}) + "\n", encoding="utf-8"
        )
        old_vectors = paths.vectors_dir()
        old_vectors.mkdir(parents=True)
        (old_vectors / "stale.npz").write_bytes(b"old")

        def fake_embed(texts, **kwargs):
            return np.ones((len(texts), 4), dtype=np.float32)

        with mock.patch("src.embed.embed_texts", side_effect=fake_embed):
            result = rebuild.rebuild_text(force=True)

        chunk_files = sorted(paths.chunks_dir().glob("*.jsonl"))
        self.assertEqual(len(chunk_files), 1)
        self.assertNotEqual(chunk_files[0].name, "stale.jsonl")
        self.assertEqual(result["chunks_written"], 1)
        self.assertEqual(result["documents"], ["paper"])
        self.assertEqual(result["skipped"], [])
        self.assertEqual(result["summary"]["files"], 1)
        self.assertEqual(result["summary"]["chunks"], 2)
        vectors = sorted(paths.vectors_dir().glob("*.npz"))
        self.assertEqual([item.stem for item in vectors], [chunk_files[0].stem])
        self.assertEqual(
            sorted(item.name for item in self.index.iterdir()), ["chunks", "vectors"]
        )
        records = embed.read_chunks(chunk_files[0])
        saved = embed.load_vectors(vectors[0])
        self.assertEqual(saved.chunk_ids, [item["chunk_id"] for item in records])
        self.assertEqual(saved.model, result["model"])

    def test_text_rebuild_without_force_reuses_matching_vectors(self) -> None:
        with mock.patch(
            "src.embed.embed_texts",
            side_effect=lambda texts, **kwargs: np.ones(
                (len(texts), 4), dtype=np.float32
            ),
        ):
            first = rebuild.rebuild_text(force=True)
        self.assertEqual(first["summary"]["built"], 1)
        self.assertEqual(first["summary"]["cached"], 0)

        with mock.patch("src.embed.embed_texts") as called:
            second = rebuild.rebuild_text(force=False)

        called.assert_not_called()
        self.assertEqual(second["summary"]["built"], 0)
        self.assertEqual(second["summary"]["cached"], 1)
        self.assertEqual(second["summary"]["chunks"], 2)

    def test_text_rebuild_without_force_embeds_when_the_model_changed(self) -> None:
        with mock.patch(
            "src.embed.embed_texts",
            side_effect=lambda texts, **kwargs: np.ones(
                (len(texts), 4), dtype=np.float32
            ),
        ):
            first = rebuild.rebuild_text(force=True)

        with mock.patch(
            "src.embed.embed_texts",
            side_effect=lambda texts, **kwargs: np.ones(
                (len(texts), 4), dtype=np.float32
            ),
        ) as called:
            second = rebuild.rebuild_text(model="another-embedding-model", force=False)

        called.assert_called()
        self.assertEqual(first["model"], settings.DEFAULTS["embed_model"])
        self.assertEqual(second["model"], "another-embedding-model")
        self.assertEqual(second["summary"]["built"], 1)
        self.assertEqual(second["summary"]["cached"], 0)

    def test_a_cancelled_text_rebuild_keeps_the_previous_index(self) -> None:
        old_chunks = paths.chunks_dir()
        old_chunks.mkdir(parents=True)
        (old_chunks / "old.jsonl").write_text(
            json.dumps({"chunk_id": "old:1:1"}) + "\n", encoding="utf-8"
        )
        old_vectors = paths.vectors_dir()
        old_vectors.mkdir(parents=True)
        (old_vectors / "old.npz").write_bytes(b"old")
        cancel = threading.Event()

        def fake_embed(texts, **kwargs):
            cancel.set()
            return np.ones((len(texts), 3), dtype=np.float32)

        with mock.patch("src.embed.embed_texts", side_effect=fake_embed):
            with self.assertRaises(rebuild.RebuildCancelled):
                rebuild.rebuild_text(cancel=cancel)

        self.assertEqual(
            (old_chunks / "old.jsonl").read_text(encoding="utf-8"),
            json.dumps({"chunk_id": "old:1:1"}) + "\n",
        )
        self.assertEqual((old_vectors / "old.npz").read_bytes(), b"old")
        self.assertEqual(
            sorted(item.name for item in self.index.iterdir()), ["chunks", "vectors"]
        )

    def test_a_failed_embedding_keeps_the_previous_index(self) -> None:
        old_chunks = paths.chunks_dir()
        old_chunks.mkdir(parents=True)
        (old_chunks / "old.jsonl").write_text(
            json.dumps({"chunk_id": "old:1:1"}) + "\n", encoding="utf-8"
        )
        old_vectors = paths.vectors_dir()
        old_vectors.mkdir(parents=True)
        (old_vectors / "old.npz").write_bytes(b"old")

        with mock.patch(
            "src.embed.embed_texts",
            side_effect=embed.EmbedUnavailable("embedding server is down"),
        ):
            with self.assertRaises(rebuild.RebuildError) as caught:
                rebuild.rebuild_text()

        self.assertIn("embedding server is down", str(caught.exception))
        self.assertEqual(
            sorted(item.name for item in paths.chunks_dir().iterdir()),
            ["old.jsonl"],
        )
        self.assertEqual(
            sorted(item.name for item in paths.vectors_dir().iterdir()), ["old.npz"]
        )
        self.assertEqual(
            sorted(item.name for item in self.index.iterdir()), ["chunks", "vectors"]
        )

    def test_no_available_pdf_is_a_readable_error(self) -> None:
        (self.bundle / "data" / "pdfs" / "paper.pdf").unlink()
        with self.assertRaises(rebuild.RebuildError) as caught:
            rebuild.rebuild_text()
        self.assertIn("no PDFs with extractable text", str(caught.exception))
        self.assertIn("paper", str(caught.exception))

    def _fake_build_document(self, *, keep_model: str = "vidore/colSmol-500M"):
        calls: list[dict] = []

        def fake(pdf, *, doc_id, pages, root, progress=None, **kwargs):
            calls.append({"doc_id": doc_id, "pages": list(pages), "root": Path(root)})
            folder = Path(root) / doc_id
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "meta.json").write_text(
                json.dumps({"model": keep_model, "pages": len(pages)}),
                encoding="utf-8",
            )
            for page in pages:
                if progress is not None:
                    progress(page, len(pages), 0.01)
            return {"doc_id": doc_id, "pages": len(pages)}

        return fake, calls

    def test_visual_rebuild_stages_then_swaps_and_drops_other_models(self) -> None:
        old = paths.visual_dir()
        for name, model in (("old-doc", "vidore/colSmol-500M"), ("other", "some/model")):
            (old / name).mkdir(parents=True)
            (old / name / "meta.json").write_text(
                json.dumps({"model": model}), encoding="utf-8"
            )
        fake, calls = self._fake_build_document()
        with mock.patch.object(rebuild, "ColSmolEmbedder", FakeEmbedder), mock.patch.object(
            rebuild, "build_document", side_effect=fake
        ):
            result = rebuild.rebuild_visual()

        self.assertEqual(result["documents"], ["paper"])
        self.assertEqual(result["pages"], 2)
        self.assertEqual(result["model"], settings.DEFAULTS["vision_model"])
        self.assertEqual([item["doc_id"] for item in calls], ["paper"])
        self.assertNotEqual(calls[0]["root"], old)
        self.assertEqual(
            sorted(item.name for item in paths.visual_dir().iterdir()),
            ["old-doc", "paper"],
        )
        self.assertEqual(
            sorted(item.name for item in self.index.iterdir()), ["visual"]
        )

    def test_visual_rebuild_without_vision_keeps_the_old_index(self) -> None:
        old = paths.visual_dir()
        (old / "old-doc").mkdir(parents=True)
        (old / "old-doc" / "meta.json").write_text(
            json.dumps({"model": settings.DEFAULTS["vision_model"]}), encoding="utf-8"
        )

        with mock.patch.object(rebuild, "ColSmolEmbedder", FakeEmbedder), mock.patch.object(
            rebuild, "build_document", side_effect=VisualUnavailable("needs torch")
        ):
            with self.assertRaises(rebuild.RebuildError) as caught:
                rebuild.rebuild_visual()

        self.assertIn("needs torch", str(caught.exception))
        self.assertEqual(
            sorted(item.name for item in paths.visual_dir().iterdir()), ["old-doc"]
        )
        self.assertEqual(
            sorted(item.name for item in self.index.iterdir()), ["visual"]
        )

    def test_deletes_clear_only_their_own_index_files(self) -> None:
        paths.chunks_dir().mkdir(parents=True)
        (paths.chunks_dir() / "a.jsonl").write_text("{}\n", encoding="utf-8")
        paths.vectors_dir().mkdir(parents=True)
        (paths.vectors_dir() / "a.npz").write_bytes(b"1234")
        paths.uploads_dir().mkdir(parents=True)
        (paths.uploads_dir() / "mine.pdf").write_bytes(b"pdf")
        visual = paths.visual_dir() / "doc"
        visual.mkdir(parents=True)
        (visual / "meta.json").write_text("{}", encoding="utf-8")

        text = rebuild.delete_text_index()
        self.assertTrue(text["deleted"])
        self.assertEqual(text["removed_files"], 2)
        self.assertGreater(text["freed_bytes"], 0)
        self.assertFalse(paths.chunks_dir().exists())
        self.assertFalse(paths.vectors_dir().exists())
        self.assertTrue((paths.uploads_dir() / "mine.pdf").is_file())

        seen = rebuild.delete_visual_index()
        self.assertTrue(seen["deleted"])
        self.assertFalse(paths.visual_dir().exists())
        self.assertTrue((paths.uploads_dir() / "mine.pdf").is_file())


class RebuildApiTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.home = Path(self.tmp.name)
        self.env = mock.patch.dict(
            os.environ, {paths.HOME_ENV: str(self.home)}, clear=False
        )
        self.env.start()
        self.addCleanup(self.env.stop)
        frozen = mock.patch.object(paths, "is_frozen", return_value=True)
        frozen.start()
        self.addCleanup(frozen.stop)
        # No seed bundle in tests: index_dir() must never read the checkout's
        # real index while a test rebuilds or deletes files.
        bundle = self.home / "bundle"
        bundle.mkdir()
        root = mock.patch.object(paths, "resource_root", return_value=bundle)
        root.start()
        self.addCleanup(root.stop)
        self.api = Api(load=lambda: mock.Mock())

    def wait(self, job_id: str, timeout: float = 5.0) -> dict:
        deadline = time.time() + timeout
        while time.time() < deadline:
            snapshot = self.api.upload_status(job_id)
            if snapshot["state"] != "running":
                return snapshot
            time.sleep(0.01)
        self.fail("rebuild job did not finish")

    def test_text_rebuild_job_reports_progress_result_and_reloads(self) -> None:
        release = threading.Event()
        started = threading.Event()
        seen: dict = {}

        def fake_rebuild(*, progress=None, cancel=None, **kwargs):
            seen["cancel"] = cancel
            progress(
                {
                    "stage": "embedding",
                    "done": 1,
                    "total": 2,
                    "percent": 50,
                    "message": "paper",
                }
            )
            started.set()
            release.wait(5)
            progress({"stage": "embedding", "done": 2, "total": 2, "percent": 100})
            return {"kind": "text", "documents": ["paper"], "summary": {"files": 1}}

        with mock.patch.object(rebuild, "rebuild_text", side_effect=fake_rebuild):
            job = self.api.start_rebuild("text")
            self.assertEqual(job["name"], "rebuild text index")
            self.assertEqual(job["message"], "")
            self.assertTrue(started.wait(5))
            running = self.api.upload_status(job["job"])
            self.assertEqual(running["state"], "running")
            self.assertEqual(running["stage"], "embedding")
            self.assertEqual(running["message"], "paper")
            self.assertEqual(running["done"], 1)
            self.assertEqual(running["percent"], 50)
            self.assertEqual(running["phases"]["image"]["state"], "skipped")
            # Settings asks for the active rebuild when it opens again.
            active = self.api.current_rebuild()
            self.assertEqual(active["job"], job["job"])
            self.assertEqual(active["message"], "paper")
            with self.assertRaises(ApiError) as busy:
                self.api.start_rebuild("visual")
            self.assertEqual(busy.exception.status, 409)
            release.set()
            final = self.wait(job["job"])

        self.assertEqual(final["state"], "done")
        self.assertEqual(final["result"]["summary"], {"files": 1})
        self.assertEqual(final["phases"]["text"]["state"], "done")
        self.assertEqual(self.api.current_rebuild(), {})
        self.assertTrue(seen["cancel"] is not None)

    def test_a_running_rebuild_can_be_cancelled_and_frees_the_gate(self) -> None:
        started = threading.Event()
        saw_cancel = threading.Event()

        def fake_rebuild(*, progress=None, cancel=None, **kwargs):
            started.set()
            cancel.wait(5)
            saw_cancel.set()
            raise rebuild.RebuildCancelled("text rebuild cancelled")

        with mock.patch.object(rebuild, "rebuild_text", side_effect=fake_rebuild):
            job = self.api.start_rebuild("text")
            self.assertTrue(started.wait(5))
            asked = self.api.cancel_upload(job["job"])
            self.assertTrue(asked["cancelling"])
            final = self.wait(job["job"])

        self.assertEqual(final["state"], "cancelled")
        self.assertEqual(final["phases"]["text"]["state"], "cancelled")
        self.assertIsNone(final["result"])
        self.assertTrue(saw_cancel.wait(5))
        self.api._upload_gate.acquire(timeout=1)
        self.api._upload_gate.release()

    def test_a_failed_rebuild_reports_the_error_and_frees_the_gate(self) -> None:
        with mock.patch.object(
            rebuild, "rebuild_text", side_effect=rebuild.RebuildError("no PDFs")
        ):
            job = self.api.start_rebuild("text")
            final = self.wait(job["job"])
        self.assertEqual(final["state"], "error")
        self.assertEqual(final["error"], "no PDFs")
        self.assertEqual(final["phases"]["text"]["state"], "failed")
        self.api._upload_gate.acquire(timeout=1)
        self.api._upload_gate.release()

    def test_rebuild_rejects_unknown_kinds(self) -> None:
        with self.assertRaises(ApiError) as caught:
            self.api.start_rebuild("everything")
        self.assertEqual(caught.exception.status, 400)

    def test_read_settings_exposes_ready_to_copy_commands(self) -> None:
        with mock.patch.object(
            paths, "rebuild_commands", return_value={"text": "pixeloPDF rebuild-text --force"}
        ):
            payload = self.api.read_settings()
        self.assertEqual(payload["commands"]["text"], "pixeloPDF rebuild-text --force")

    def test_delete_index_removes_the_app_owned_cache_but_refuses_external(self) -> None:
        cache = paths.vision_cache_dir()
        (cache / "hub" / "models--x").mkdir(parents=True)
        (cache / "hub" / "models--x" / "weights.bin").write_bytes(b"123456")

        result = self.api.delete_index("cache")

        self.assertTrue(result["deleted"])
        self.assertEqual(result["freed_bytes"], 6)
        self.assertFalse((cache / "hub" / "models--x").exists())
        # The empty folder stays behind as a marker so the app does not copy
        # the old cache back on the next status check.
        self.assertTrue(cache.is_dir())

        external = Path(self.tmp.name) / "elsewhere"
        external.mkdir()
        (external / "model.bin").write_bytes(b"123")
        settings.save({"vision_cache": str(external)})
        with self.assertRaises(ApiError) as caught:
            self.api.delete_index("cache")
        self.assertEqual(caught.exception.status, 400)
        self.assertIn("external folder", str(caught.exception))
        self.assertTrue((external / "model.bin").is_file())

    def test_delete_text_index_reloads_sessions(self) -> None:
        paths.chunks_dir().mkdir(parents=True)
        (paths.chunks_dir() / "a.jsonl").write_text("{}\n", encoding="utf-8")
        with mock.patch.object(self.api, "_reload_library") as reloaded:
            result = self.api.delete_index("text")
        self.assertTrue(result["deleted"])
        self.assertFalse(paths.chunks_dir().exists())
        reloaded.assert_called_once()


class CliTest(unittest.TestCase):
    def run_cli(self, *argv: str) -> tuple[int, str, str]:
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = cli.main(list(argv))
        return code, out.getvalue(), err.getvalue()

    def test_rebuild_text_and_visual_print_a_summary(self) -> None:
        with mock.patch.object(
            rebuild,
            "rebuild_text",
            return_value={
                "summary": {"files": 2, "chunks": 10},
                "model": "text-model",
                "chunks_written": 2,
                "seconds": 1.5,
                "skipped": [{"doc_id": "gone", "reason": "not on disk"}],
            },
        ) as text:
            code, out, err = self.run_cli("rebuild-text", "--force")
        self.assertEqual(code, 0, err)
        text.assert_called_once_with(
            model=None, batch_size=128, force=True, quiet=False
        )
        self.assertIn("2 document(s), 10 chunks embedded with text-model", out)
        self.assertIn("skipped gone: not on disk", out)

        with mock.patch.object(
            rebuild,
            "rebuild_visual",
            return_value={
                "documents": ["paper"],
                "pages": 3,
                "model": "vidore/colSmol-500M",
                "seconds": 9.0,
                "skipped": [],
                "failed": [],
            },
        ) as visual:
            code, out, err = self.run_cli(
                "rebuild-visual", "--force", "--model", "vidore/colSmol-256M", "--dpi", "96"
            )
        self.assertEqual(code, 0, err)
        kwargs = visual.call_args.kwargs
        self.assertEqual(kwargs["model"], "vidore/colSmol-256M")
        self.assertEqual(kwargs["dpi"], 96)
        self.assertIsNotNone(kwargs["progress"])
        self.assertIn("1 document(s), 3 page(s) encoded with vidore/colSmol-500M", out)

    def test_a_rebuild_error_returns_a_nonzero_code(self) -> None:
        with mock.patch.object(
            rebuild, "rebuild_text", side_effect=rebuild.RebuildError("no PDFs")
        ):
            code, out, err = self.run_cli("rebuild-text", "--force")
        self.assertEqual(code, 2)
        self.assertIn("error: no PDFs", err)
        self.assertEqual(out, "")

    def test_delete_cache_runs_for_real_in_an_isolated_home(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp) / "cache" / "huggingface" / "hub" / "models--m"
            cache.mkdir(parents=True)
            (cache / "weights.bin").write_bytes(b"x" * (2 * 1024 * 1024))
            with mock.patch.dict(os.environ, {paths.HOME_ENV: tmp}, clear=False):
                code, out, err = self.run_cli("delete-cache")
        self.assertEqual(code, 0, err)
        self.assertIn("deleted cache index", out)
        self.assertIn("2.0 MB freed", out)

    def test_cache_info_reports_where_the_image_model_is_stored(self) -> None:
        from src import vision_env

        info = {
            "path": r"D:\weights\hf_home",
            "hub": r"D:\weights\hf_home\hub",
            "model_present": True,
            "offline": True,
            "error": "",
        }
        with mock.patch.object(
            vision_env, "resolve_vision_cache", return_value=info
        ) as resolve:
            code, out, err = self.run_cli("cache-info")
        self.assertEqual(code, 0, err)
        self.assertEqual(json.loads(out), info)
        self.assertEqual(resolve.call_args.args[0], settings.DEFAULTS["vision_model"])


if __name__ == "__main__":
    unittest.main()
