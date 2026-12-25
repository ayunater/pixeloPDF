"""The standalone vision worker: protocol, runtime choice and error codes."""

from __future__ import annotations

import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

from src import vision_worker as worker


def fake_torch(*, xpu: bool = False, cuda: bool = False, bf16: bool = True, version: str = "9.9"):
    def device(count_names):
        return SimpleNamespace(
            is_available=lambda: count_names is not None,
            device_count=lambda: 1 if count_names else 0,
            get_device_name=lambda index: count_names,
        )

    return SimpleNamespace(
        __version__=version,
        xpu=device("Intel Arc 140V" if xpu else None),
        cuda=SimpleNamespace(
            is_available=lambda: cuda,
            is_bf16_supported=lambda: bf16,
            device_count=lambda: 1 if cuda else 0,
            get_device_name=lambda index: "Fake NVIDIA",
        ),
        bfloat16="dtype-bf16",
        float16="dtype-fp16",
        float32="dtype-fp32",
        version=SimpleNamespace(xpu="xpu" if xpu else None, cuda="cuda" if cuda else None),
    )


class RuntimeChoiceTest(unittest.TestCase):
    def test_auto_prefers_xpu_then_cuda_then_cpu_with_matching_dtypes(self) -> None:
        self.assertEqual(worker.resolve_runtime(fake_torch(xpu=True, cuda=True)), ("xpu", "bfloat16"))
        self.assertEqual(worker.resolve_runtime(fake_torch(cuda=True, bf16=True)), ("cuda", "bfloat16"))
        self.assertEqual(worker.resolve_runtime(fake_torch(cuda=True, bf16=False)), ("cuda", "float16"))
        self.assertEqual(worker.resolve_runtime(fake_torch()), ("cpu", "float32"))

    def test_explicit_device_and_dtype_overrides(self) -> None:
        self.assertEqual(worker.resolve_runtime(fake_torch(xpu=True), "cpu"), ("cpu", "float32"))
        self.assertEqual(
            worker.resolve_runtime(fake_torch(xpu=True), "auto", "float16"),
            ("xpu", "float16"),
        )
        with self.assertRaises(worker.WorkerError) as caught:
            worker.resolve_runtime(fake_torch(), "xpu")
        self.assertIn("cannot use it", str(caught.exception))
        with self.assertRaises(worker.WorkerError):
            worker.resolve_runtime(fake_torch(), "quantum")
        with self.assertRaises(worker.WorkerError):
            worker.resolve_runtime(fake_torch(), "cpu", "int8")

    def test_probe_reports_missing_packages_and_never_raises(self) -> None:
        def fake_import(name):
            if name == "torch":
                return fake_torch(xpu=True)
            raise ModuleNotFoundError(f"No module named {name!r}", name=name)

        with mock.patch.object(worker.importlib, "import_module", side_effect=fake_import):
            info = worker.probe()
        self.assertFalse(info["ok"])
        self.assertIn("torchvision", info["missing"])
        self.assertEqual(info["versions"]["torch"], "9.9")
        self.assertTrue(info["devices"]["xpu"])
        self.assertEqual(info["recommended_device"], "xpu")
        self.assertIn("missing vision packages", info["error"])
        self.assertTrue(info["error"].count("torchvision") >= 1)

    def test_probe_reports_a_ready_interpreter(self) -> None:
        modules = {name: SimpleNamespace(__version__="1.0") for name in worker.REQUIRED_MODULES}
        modules["torch"] = fake_torch(xpu=True)
        with mock.patch.object(
            worker.importlib, "import_module", side_effect=lambda name: modules[name]
        ):
            info = worker.probe()
        self.assertTrue(info["ok"])
        self.assertEqual(info["missing"], [])
        self.assertEqual(info["recommended_dtype"], "bfloat16")
        self.assertEqual(info["device_names"]["xpu"], ["Intel Arc 140V"])


class HandleTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)
        worker._MODELS.clear()
        self.addCleanup(worker._MODELS.clear)

    def test_probe_op_keeps_the_request_id(self) -> None:
        with mock.patch.object(worker, "probe", return_value={"ok": True}):
            reply = worker.handle({"op": "probe", "id": 7})
        self.assertTrue(reply["ok"])
        self.assertEqual(reply["op"], "probe")
        self.assertEqual(reply["id"], 7)

    def test_unknown_op_is_an_error_with_id(self) -> None:
        with self.assertRaises(worker.WorkerError) as caught:
            worker.handle({"op": "dance", "id": "a"})
        self.assertEqual(caught.exception.code, "error")

    def test_missing_packages_on_load_are_unavailable(self) -> None:
        hf_home = self.tmp / "hf"
        hf_home.mkdir()
        with mock.patch.dict(sys.modules, {"torch": None, "sentence_transformers": None}):
            with self.assertRaises(worker.WorkerError) as caught:
                worker.load_model("vidore/colSmol-500M", "auto", "auto", str(hf_home))
        self.assertEqual(caught.exception.code, "unavailable")
        self.assertIn("lacks the page-image packages", str(caught.exception))
        self.assertEqual(worker._MODELS, {})

    def test_load_caches_the_encoder_and_applies_the_hf_home_offline(self) -> None:
        seen: list[dict] = []

        class FakeEncoder:
            def __init__(self, name, *, device=None, model_kwargs=None, **kwargs):
                seen.append(
                    {
                        "name": name,
                        "device": device,
                        "model_kwargs": model_kwargs,
                        **kwargs,
                    }
                )

        torch = fake_torch(xpu=True)
        fake_st = SimpleNamespace(MultiVectorEncoder=FakeEncoder)
        hf_home = self.tmp / "hf"
        (hf_home / "hub").mkdir(parents=True)
        env = {"HF_HOME": "old", "HF_HUB_OFFLINE": "0", "TRANSFORMERS_OFFLINE": "0"}
        with mock.patch.dict(sys.modules, {"torch": torch, "sentence_transformers": fake_st}), \
             mock.patch.dict(os.environ, env, clear=False):
            first = worker.load_model(
                "vidore/colSmol-500M", "auto", "auto", str(hf_home), True
            )
            second = worker.load_model(
                "vidore/colSmol-500M", "auto", "auto", str(hf_home), True
            )
            self.assertEqual(os.environ["HF_HOME"], str(hf_home))
            self.assertEqual(os.environ["HF_HUB_CACHE"], str(hf_home / "hub"))
            self.assertEqual(os.environ["HF_HUB_OFFLINE"], "1")
            self.assertEqual(os.environ["TRANSFORMERS_OFFLINE"], "1")
        self.assertIs(first, second)
        self.assertEqual(len(seen), 1)
        self.assertEqual(seen[0]["name"], "vidore/colSmol-500M")
        self.assertEqual(seen[0]["device"], "xpu")
        self.assertEqual(seen[0]["model_kwargs"], {"dtype": "dtype-bf16"})
        self.assertEqual(seen[0]["cache_folder"], str(hf_home / "hub"))
        self.assertTrue(seen[0]["local_files_only"])
        self.assertEqual(first[1:], ("xpu", "bfloat16"))

    def test_an_empty_app_cache_stays_online_so_first_load_can_download(self) -> None:
        seen: list[dict] = []

        class FakeEncoder:
            def __init__(self, name, **kwargs):
                seen.append(kwargs)

        hf_home = self.tmp / "fresh"
        (hf_home / "hub").mkdir(parents=True)
        env = {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
        with mock.patch.dict(
            sys.modules,
            {
                "torch": fake_torch(),
                "sentence_transformers": SimpleNamespace(MultiVectorEncoder=FakeEncoder),
            },
        ), mock.patch.dict(os.environ, env, clear=False):
            worker.load_model("m", "cpu", "float32", str(hf_home), False)
            self.assertEqual(os.environ["HF_HOME"], str(hf_home))
            self.assertEqual(os.environ["HF_HUB_CACHE"], str(hf_home / "hub"))
            self.assertEqual(os.environ["HF_HUB_OFFLINE"], "0")
            self.assertEqual(os.environ["TRANSFORMERS_OFFLINE"], "0")
        self.assertEqual(seen[0]["cache_folder"], str(hf_home / "hub"))
        self.assertFalse(seen[0]["local_files_only"])

    def test_a_missing_hf_home_falls_back_to_the_default_cache_online(self) -> None:
        seen: list[dict] = []

        class FakeEncoder:
            def __init__(self, name, **kwargs):
                seen.append(kwargs)

        with mock.patch.dict(
            sys.modules,
            {
                "torch": fake_torch(),
                "sentence_transformers": SimpleNamespace(MultiVectorEncoder=FakeEncoder),
            },
        ):
            worker.load_model("m", "cpu", "float32", str(self.tmp / "missing"))
            self.assertEqual(os.environ["HF_HUB_OFFLINE"], "0")
        self.assertEqual(seen, [{"device": "cpu", "model_kwargs": {"dtype": "dtype-fp32"}}])

    def test_load_errors_are_worker_errors_not_unavailable(self) -> None:
        class BrokenEncoder:
            def __init__(self, name, **kwargs):
                raise OSError("bad weights")

        with mock.patch.dict(
            sys.modules,
            {
                "torch": fake_torch(),
                "sentence_transformers": SimpleNamespace(MultiVectorEncoder=BrokenEncoder),
            },
        ):
            with self.assertRaises(worker.WorkerError) as caught:
                worker.load_model("m", "auto", "auto", "")
        self.assertEqual(caught.exception.code, "error")
        self.assertIn("cannot load 'm'", str(caught.exception))

    def test_encode_writes_indexed_npz_for_queries_and_documents(self) -> None:
        class FakeEncoder:
            def encode_query(self, texts):
                return [np.ones((2, 3), dtype=np.float32) for _ in texts]

            def encode_document(self, images):
                return [np.full((4, 3), index + 1, dtype=np.float32) for index, _ in enumerate(images)]

        out_query = self.tmp / "q.npz"
        out_docs = self.tmp / "d.npz"
        with mock.patch.object(
            worker, "load_model", return_value=(FakeEncoder(), "xpu", "bfloat16")
        ) as loaded:
            query = worker.handle(
                {
                    "op": "encode",
                    "kind": "query",
                    "texts": ["a", "b"],
                    "out": str(out_query),
                    "model": "m",
                }
            )
            docs = worker.handle(
                {
                    "op": "encode",
                    "kind": "document",
                    "images": ["p1.png", "p2.png", "p3.png"],
                    "out": str(out_docs),
                    "model": "m",
                }
            )
        self.assertEqual(loaded.call_count, 2)
        self.assertEqual(query["count"], 2)
        self.assertEqual(query["shapes"], [[2, 3], [2, 3]])
        self.assertEqual(query["dim"], 3)
        self.assertEqual(query["device"], "xpu")
        self.assertEqual(query["dtype"], "bfloat16")
        self.assertEqual(docs["count"], 3)
        with np.load(out_query) as data:
            self.assertEqual(sorted(data.files), ["0", "1"])
        with np.load(out_docs) as data:
            self.assertEqual(data["2"][0, 0], 3.0)

    def test_encode_rejects_bad_counts_kinds_and_output_paths(self) -> None:
        class ShortEncoder:
            def encode_query(self, texts):
                return [np.ones((2, 3), dtype=np.float32)]

            def encode_document(self, images):
                return [np.ones((2, 3), dtype=np.float32)]

        with mock.patch.object(
            worker, "load_model", return_value=(ShortEncoder(), "cpu", "float32")
        ):
            with self.assertRaises(worker.WorkerError) as caught:
                worker.handle(
                    {
                        "op": "encode",
                        "kind": "query",
                        "texts": ["a", "b"],
                        "out": str(self.tmp / "x.npz"),
                        "model": "m",
                    }
                )
            self.assertIn("1 arrays for 2 inputs", str(caught.exception))
            with self.assertRaises(worker.WorkerError):
                worker.handle({"op": "encode", "kind": "other", "model": "m"})
            with self.assertRaises(worker.WorkerError):
                worker.handle(
                    {"op": "encode", "kind": "query", "texts": ["a"], "model": "m"}
                )


class ProtocolTest(unittest.TestCase):
    def test_main_probe_prints_one_json_object(self) -> None:
        buffer = io.StringIO()
        with mock.patch.object(worker, "probe", return_value={"ok": False, "missing": ["torch"]}), \
             redirect_stdout(buffer):
            code = worker.main(["--probe"])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(buffer.getvalue()), {"ok": False, "missing": ["torch"]})

    def test_drop_script_dir_removes_only_the_workers_own_folder(self) -> None:
        original = list(sys.path)
        own = str(Path(worker.__file__).resolve().parent)
        other = str(Path(tempfile.gettempdir()) / "other")
        try:
            sys.path[:] = [own, other]
            worker._drop_script_dir()
            self.assertNotIn(own, sys.path)
            self.assertIn(other, sys.path)
        finally:
            sys.path[:] = original


if __name__ == "__main__":
    unittest.main()
