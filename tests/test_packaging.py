"""Version and packaging honesty: one version string, no non-redistributable PDFs.

The base bundle is the self-contained text app. The user-managed vision runtime
(PyTorch packages, ColSmol weights and built page-image vectors) must stay out
of the installer; only the standalone worker data script travels with the app.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from src import packaging, version
from src.server import SERVER_VERSION


class VersionTest(unittest.TestCase):
    def test_read_version_trims_and_falls_back(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "VERSION").write_text("1.2.3\n", encoding="utf-8")
            self.assertEqual(version.read_version(root), "1.2.3")
            self.assertEqual(version.read_version(root / "missing"), "0.0")
            (root / "VERSION").write_text("   \n", encoding="utf-8")
            self.assertEqual(version.read_version(root), "0.0")

    def test_server_and_installer_read_the_root_version_file(self) -> None:
        root = Path(__file__).resolve().parent.parent
        expected = (root / "VERSION").read_text(encoding="utf-8").strip()
        self.assertEqual(SERVER_VERSION, expected)
        installer = (root / "installer.iss").read_text(encoding="utf-8")
        self.assertIn('FileOpen("VERSION")', installer)
        self.assertNotIn('#define AppVersion "', installer)


class PackagingTest(unittest.TestCase):
    def make_tree(self, root: Path) -> None:
        (root / "web" / "dist").mkdir(parents=True)
        (root / "web" / "dist" / "index.html").write_text("<html></html>", encoding="utf-8")
        (root / "VERSION").write_text("9.9\n", encoding="utf-8")
        (root / "pixeloPDF.cmd").write_text("@echo off\n", encoding="utf-8")
        (root / "data" / "pdfs").mkdir(parents=True)
        (root / "data" / "sources.json").write_text(
            json.dumps(
                {
                    "sources": [
                        {"file": "keep.pdf", "title": "Keep", "licence": "CC BY",
                         "topic": "test", "pages": "", "bundle": True},
                        {"file": "closed.pdf", "title": "Closed", "licence": "free PDF",
                         "topic": "test", "pages": "", "bundle": False},
                    ]
                }
            ),
            encoding="utf-8",
        )
        (root / "data" / "pdfs" / "keep.pdf").write_bytes(b"%PDF-keep")
        (root / "data" / "pdfs" / "closed.pdf").write_bytes(b"%PDF-closed")
        (root / "data" / "questions.jsonl").write_text("{}\n", encoding="utf-8")
        (root / "src").mkdir(parents=True)
        (root / "src" / "vision_worker.py").write_text("# worker\n", encoding="utf-8")
        (root / "index" / "chunks").mkdir(parents=True)
        (root / "index" / "vectors").mkdir(parents=True)
        for name, doc_id in (("aaa", "keep"), ("bbb", "closed")):
            (root / "index" / "chunks" / f"{name}.jsonl").write_text(
                json.dumps({"doc_id": doc_id}) + "\n", encoding="utf-8"
            )
            (root / "index" / "vectors" / f"{name}.npz").write_bytes(b"vectors")
            folder = root / "index" / "visual" / doc_id
            folder.mkdir(parents=True)
            (folder / "meta.json").write_text(
                json.dumps({"doc_id": doc_id}), encoding="utf-8"
            )
            (folder / "p0001.npy").write_bytes(b"page vectors")

    def make_hf_cache(self, cache: Path) -> None:
        for repo in (
            "vidore/ColSmolVLM-Instruct-500M-base",
            "vidore/colSmol-500M",
        ):
            folder = cache / ("models--" + repo.replace("/", "--"))
            (folder / "refs").mkdir(parents=True)
            (folder / "refs" / "main").write_text("rev123\n", encoding="utf-8")
            snapshot = folder / "snapshots" / "rev123"
            snapshot.mkdir(parents=True)
            (snapshot / "config.json").write_text("{}", encoding="utf-8")
            (snapshot / "model.safetensors").write_bytes(b"weights")

    def test_bundled_datas_skips_non_bundled_pdf_and_its_index(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.make_tree(root)
            datas = packaging.bundled_datas(root)
            sources = [Path(src) for src, _ in datas]
            names = {p.name for p in sources}
            self.assertIn("keep.pdf", names)
            self.assertIn("VERSION", names)
            self.assertIn("pixeloPDF.cmd", names)
            self.assertIn("questions.jsonl", names)
            self.assertIn("aaa.jsonl", names)
            self.assertIn("aaa.npz", names)
            self.assertIn("vision_worker.py", names)
            self.assertNotIn("closed.pdf", names)
            self.assertNotIn("bbb.jsonl", names)
            self.assertNotIn("bbb.npz", names)
            # The built window ships as a folder; each file lands under the folder the app expects.
            self.assertIn((str(root / "web" / "dist"), "web/dist"), datas)
            by_name = {Path(src).name: dest for src, dest in datas if Path(src).is_file()}
            self.assertEqual(by_name["keep.pdf"], "data/pdfs")
            self.assertEqual(by_name["VERSION"], ".")
            self.assertEqual(by_name["aaa.npz"], "index/vectors")
            self.assertEqual(by_name["vision_worker.py"], "src")

    def test_bundled_datas_leaves_out_hf_cache_and_visual_vectors(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.make_tree(root)
            cache = root / "hf"
            self.make_hf_cache(cache)
            # Remaining index visuals and an old bundled cache next to the app
            # are the two things the split removed from the installer.
            (root / "vision" / "hf_home").mkdir(parents=True)
            (root / "vision" / "hf_home" / "marker").write_bytes(b"old")

            datas = packaging.bundled_datas(root)
            destinations = {dest for _, dest in datas}
            sources = [str(src) for src, _ in datas]
            self.assertNotIn("vision/hf_home", destinations)
            self.assertNotIn("vision/hf_home/hub", destinations)
            self.assertFalse(any(dest.startswith("index/visual") for dest in destinations))
            self.assertFalse(any("model.safetensors" in path for path in sources))
            self.assertFalse(any("p0001.npy" in path for path in sources))
            self.assertFalse(any(".dll" in path.lower() for path in sources))

    def test_check_base_bundle_refuses_missing_app_inputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            problems = packaging.base_bundle_problems(root)
            joined = " ".join(problems)
            self.assertIn("web/dist/index.html", joined)
            self.assertIn("VERSION", joined)
            self.assertIn("pixeloPDF.cmd", joined)
            self.assertIn("vision_worker.py", joined)
            with self.assertRaises(packaging.PackagingError):
                packaging.check_base_bundle(root)

            self.make_tree(root)
            packaging.check_base_bundle(root)
            (root / "src" / "vision_worker.py").unlink()
            with self.assertRaises(packaging.PackagingError) as caught:
                packaging.check_base_bundle(root)
            self.assertIn("vision_worker.py", str(caught.exception))

    def test_pyinstaller_spec_bundles_only_the_base_app(self) -> None:
        spec = (Path(__file__).resolve().parent.parent / "pixelopdf.spec").read_text(
            encoding="utf-8"
        )
        self.assertIn("bundled_datas(SPEC_ROOT)", spec)
        self.assertIn("check_base_bundle(SPEC_ROOT)", spec)
        self.assertIn("binaries=[]", spec)
        # None of the old vision runtime collection belongs in the base app:
        # torch/transformers come from the user's interpreter via the worker.
        for forbidden in (
            "vision_binaries",
            "xpu_runtime_binaries",
            "TRANSFORMERS_RUNTIME_MODULES",
            "collect_submodules",
            "copy_metadata",
            "collect_data_files(\"kernels\")",
            "collect_data_files('kernels')",
        ):
            self.assertNotIn(forbidden, spec)
        for excluded in (
            '"torch"',
            '"torchvision"',
            '"transformers"',
            '"sentence_transformers"',
            '"huggingface_hub"',
        ):
            self.assertIn(excluded, spec)

    def test_real_manifest_excludes_ostep_from_the_bundle(self) -> None:
        root = Path(__file__).resolve().parent.parent
        bundled = packaging.bundled_doc_ids(root)
        self.assertFalse(any(doc.startswith("ostep-") for doc in bundled))
        self.assertTrue({"liec-dc", "liec-digital", "cn-systems-approach", "rp2040-datasheet"} <= bundled)


if __name__ == "__main__":
    unittest.main()
