"""Vision interpreter discovery, probe caching, hardware plan and index status."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from src import paths, vision_env

FAKE_PROBE = r'''
import json, os, sys
line = sys.stdin.readline()
request = json.loads(line or "{}")
counter = os.environ.get("FAKE_COUNT_FILE")
if counter:
    with open(counter, "a", encoding="utf-8") as fh:
        fh.write(request.get("op", "") + "\n")
if request.get("op") == "probe":
    if os.environ.get("FAKE_OK") == "1":
        print(json.dumps({
            "ok": True,
            "missing": [],
            "errors": {},
            "versions": {"torch": "9.9.9+xpu", "torchvision": "1", "sentence_transformers": "9",
                         "transformers": "9", "peft": "9", "accelerate": "9"},
            "devices": {"cpu": True, "cuda": False, "xpu": True},
            "device_names": {"cpu": [], "cuda": [], "xpu": ["Fake Arc GPU"]},
            "recommended_device": "xpu",
            "recommended_dtype": "bfloat16",
        }))
    else:
        print(json.dumps({
            "ok": False,
            "missing": ["torch"],
            "errors": {"torch": "ModuleNotFoundError: No module named 'torch'"},
            "error": "missing vision packages (torch): torch: ModuleNotFoundError",
        }))
'''


class ProbeTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)
        home = self.tmp / "home"
        home.mkdir()
        self.env = mock.patch.dict(
            os.environ,
            {
                paths.HOME_ENV: str(home),
                "FAKE_OK": "0",
            },
            clear=False,
        )
        self.env.start()
        self.addCleanup(self.env.stop)
        # clear=True in tests could drop PIXELOPDF_*; keep other vars for Python.
        self.worker = self.tmp / "worker.py"
        self.worker.write_text(FAKE_PROBE, encoding="utf-8")
        self.patch = mock.patch.object(paths, "vision_worker", return_value=self.worker)
        self.patch.start()
        self.addCleanup(self.patch.stop)
        vision_env.clear_probe_cache()
        self.addCleanup(vision_env.clear_probe_cache)

    def test_failed_probe_is_not_cached_or_persisted(self) -> None:
        counter = self.tmp / "calls.txt"
        with mock.patch.dict(os.environ, {"FAKE_COUNT_FILE": str(counter)}):
            first = vision_env.probe(sys.executable)
            self.assertFalse(first["ok"])
            self.assertEqual(first["missing"], ["torch"])
            self.assertIn("No module named 'torch'", first["errors"]["torch"])
            self.assertEqual(first["python"], str(Path(sys.executable)))
            self.assertFalse((paths.data_dir() / "vision_probe.json").exists())

            # Installing / switching the interpreter takes effect on the next
            # call: a failure never satisfies a later probe.
            with mock.patch.dict(os.environ, {"FAKE_OK": "1"}):
                second = vision_env.probe(sys.executable)
        self.assertTrue(second["ok"])
        self.assertEqual(second["recommended_device"], "xpu")
        self.assertIn("fake arc gpu", second["device_names"]["xpu"][0].lower())
        self.assertEqual(len(counter.read_text(encoding="utf-8").splitlines()), 2)

    def test_successful_probe_is_cached_and_refresh_replaces_it(self) -> None:
        counter = self.tmp / "calls.txt"
        with mock.patch.dict(
            os.environ, {"FAKE_OK": "1", "FAKE_COUNT_FILE": str(counter)}
        ):
            first = vision_env.probe(sys.executable)
        self.assertTrue(first["ok"])
        self.assertTrue((paths.data_dir() / "vision_probe.json").is_file())
        calls = len(counter.read_text(encoding="utf-8").splitlines())

        # The in-memory and on-disk caches answer without another subprocess.
        with mock.patch.dict(os.environ, {"FAKE_OK": "0"}):
            self.assertTrue(vision_env.probe(sys.executable)["ok"])
            vision_env._PROBE_CACHE.clear()
            self.assertTrue(vision_env.probe(sys.executable)["ok"])
        self.assertEqual(len(counter.read_text(encoding="utf-8").splitlines()), calls)

        # refresh ignores both caches; the new (failing) answer is not kept and
        # also removes the stale persisted success.
        with mock.patch.dict(os.environ, {"FAKE_OK": "0"}):
            refreshed = vision_env.probe(sys.executable, refresh=True)
            self.assertFalse(refreshed["ok"])
            stored = json.loads(
                (paths.data_dir() / "vision_probe.json").read_text(encoding="utf-8")
            )
        self.assertEqual(stored, {})

    def test_missing_interpreter_is_reported_without_starting_it(self) -> None:
        missing = self.tmp / "no-such-python.exe"
        with mock.patch("src.vision_env.subprocess.run") as run:
            result = vision_env.probe(str(missing))
        self.assertFalse(result["ok"])
        self.assertIn("interpreter not found", result["error"])
        run.assert_not_called()

    def test_select_interpreter_returns_the_first_usable_candidate(self) -> None:
        calls: list[str] = []

        def fake_probe(path: str, *, refresh: bool = False):
            calls.append(path)
            return {"ok": path.endswith("second.exe"), "python": path}

        with mock.patch.object(
            vision_env, "candidate_interpreters", return_value=["first.exe", "second.exe", "third.exe"]
        ), mock.patch.object(vision_env, "probe", side_effect=fake_probe):
            selected, info, attempts = vision_env.select_interpreter("")
        self.assertEqual(selected, "second.exe")
        self.assertTrue(info["ok"])
        self.assertEqual([item["python"] for item in attempts], ["first.exe", "second.exe"])
        self.assertEqual(calls, ["first.exe", "second.exe"])

    def test_configured_interpreter_is_the_only_candidate(self) -> None:
        self.assertEqual(
            vision_env.candidate_interpreters(r"C:\custom\python.exe"),
            [r"C:\custom\python.exe"],
        )
        with mock.patch.object(
            vision_env, "candidate_interpreters", return_value=["only.exe"]
        ), mock.patch.object(
            vision_env, "probe", return_value={"ok": False, "python": "only.exe"}
        ):
            selected, info, attempts = vision_env.select_interpreter("only.exe")
        self.assertIsNone(selected)
        self.assertIsNone(info)
        self.assertEqual(len(attempts), 1)


class HardwareTest(unittest.TestCase):
    def test_choose_plan_prefers_nvidia_then_recent_intel_arc_then_cpu(self) -> None:
        arc = [{"Name": "Intel(R) Arc(TM) 140V GPU (8GB)", "DriverVersion": "32.0.101.9033"}]
        old_arc = [{"Name": "Intel(R) Arc(TM) A370M", "DriverVersion": "30.0.101.1000"}]
        igpu = [{"Name": "Intel(R) UHD Graphics 620", "DriverVersion": "31.0.101.2130"}]
        self.assertEqual(vision_env.choose_plan(arc), "xpu")
        self.assertEqual(vision_env.choose_plan(old_arc), "cpu")
        self.assertEqual(vision_env.choose_plan(igpu), "cpu")
        self.assertEqual(vision_env.choose_plan(arc, nvidia=True), "cuda")
        self.assertEqual(vision_env.choose_plan(arc, override="cpu"), "cpu")
        self.assertEqual(vision_env.choose_plan([], override="cuda"), "cuda")

    def test_install_commands_match_each_wheel_family(self) -> None:
        xpu = vision_env.install_commands("xpu", "C:/py/python.exe")
        self.assertIn("download.pytorch.org/whl/xpu", xpu["torch"])
        self.assertIn('"torch==2.16.0+xpu"', xpu["torch"])
        self.assertIn('"torchvision==0.29.2+xpu"', xpu["torch"])
        self.assertIn('"C:/py/python.exe" -m pip install', xpu["torch"])
        cuda = vision_env.install_commands("cuda", "python")
        self.assertIn("download.pytorch.org/whl/cu132", cuda["torch"])
        self.assertIn("--extra-index-url https://pypi.org/simple", cuda["torch"])
        cpu = vision_env.install_commands("cpu", "python")
        self.assertIn("download.pytorch.org/whl/cpu", cpu["torch"])
        for commands in (xpu, cuda, cpu):
            self.assertIn('"sentence-transformers[image]>=6.0"', commands["packages"])
            self.assertIn("peft accelerate", commands["packages"])
            self.assertEqual(commands["url"], vision_env.PYTORCH_SELECTOR_URL)

    def test_compatibility_notes_cover_ready_mismatched_and_missing(self) -> None:
        hardware = {
            "plan": "xpu",
            "cpu": "Fake CPU",
            "gpus": [{"name": "Intel Arc 140V", "driver": "32.0.101.9033", "vendor": "Intel"}],
            "url": vision_env.PYTORCH_SELECTOR_URL,
        }
        ready = {
            "ok": True,
            "python": "C:/py/python.exe",
            "versions": {"torch": "2.16.0+xpu"},
            "devices": {"cpu": True, "cuda": False, "xpu": True},
            "device_names": {"xpu": ["Intel Arc 140V"]},
            "recommended_dtype": "bfloat16",
        }
        note = vision_env.compatibility(hardware, ready)
        self.assertEqual(note["level"], "ok")
        self.assertEqual(note["target"], "Intel GPU (XPU)")
        self.assertIn("2.16.0+xpu", note["message"])
        self.assertIn("Intel Arc 140V", note["message"])

        # Intel GPU detected, but the interpreter's torch reports no XPU.
        no_xpu = {**ready, "devices": {"cpu": True, "cuda": False, "xpu": False}}
        warning = vision_env.compatibility(hardware, no_xpu)
        self.assertEqual(warning["level"], "warning")
        self.assertIn("no usable XPU", warning["message"])
        self.assertIn("download.pytorch.org/whl/xpu", warning["torch_command"])

        missing = {
            "ok": False,
            "python": "C:/py/python.exe",
            "missing": ["torch", "peft"],
        }
        note = vision_env.compatibility(hardware, missing)
        self.assertEqual(note["level"], "unavailable")
        self.assertIn("torch, peft", note["message"])
        self.assertIn("Intel Arc 140V", note["message"])

        none = vision_env.compatibility(hardware, None)
        self.assertEqual(none["level"], "unavailable")
        self.assertIn("No usable vision Python", none["message"])

    def test_hardware_info_lists_gpu_names_and_honours_torch_override(self) -> None:
        with mock.patch.object(
            vision_env,
            "video_controllers",
            return_value=[
                {"Name": "Intel(R) Arc(TM) 140V GPU (8GB)", "DriverVersion": "32.0.101.9033"}
            ],
        ), mock.patch.object(vision_env, "nvidia_gpus", return_value=[]), mock.patch.object(
            vision_env,
            "_HARDWARE_CACHE",
            None,
        ), mock.patch.dict(os.environ, {"PIXELOPDF_VISION_TORCH": "cpu"}):
            info = vision_env.hardware_info(refresh=True)
        self.assertEqual(info["plan"], "cpu")
        self.assertEqual(info["gpus"][0]["name"], "Intel(R) Arc(TM) 140V GPU (8GB)")
        self.assertEqual(info["url"], vision_env.PYTORCH_SELECTOR_URL)

    def test_unavailable_message_names_the_install_paths(self) -> None:
        message = vision_env.unavailable_message(
            [{"python": "C:/py/python.exe", "ok": False, "error": "missing torch"}],
            configured="C:/py/python.exe",
        )
        self.assertIn("C:/py/python.exe", message)
        self.assertIn("missing torch", message)
        self.assertNotIn("setup-vision.bat", message)
        self.assertIn("sentence-transformers[image]", message)
        self.assertIn(vision_env.PYTORCH_SELECTOR_URL, message)
        self.assertIn("Settings -> Page-image retrieval", message)
        self.assertIn("PyTorch build matching this machine", message)


class IndexStatusTest(unittest.TestCase):
    def make_index(self, root: Path, doc_id: str, model: str, pages: int = 2) -> None:
        folder = root / doc_id
        folder.mkdir(parents=True)
        (folder / "meta.json").write_text(
            json.dumps({"doc_id": doc_id, "model": model, "pages": pages}),
            encoding="utf-8",
        )
        for number in range(1, pages + 1):
            (folder / f"p{number:04d}.npy").write_bytes(b"vectors")

    def test_absent_matching_and_mismatched_index(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "visual"
            with mock.patch.object(paths, "visual_dir", return_value=root):
                empty = vision_env.index_status("m")
                self.assertFalse(empty["present"])
                self.assertFalse(empty["needs_rebuild"])

                self.make_index(root, "a", "m", pages=3)
                matched = vision_env.index_status("m")
                self.assertTrue(matched["present"])
                self.assertTrue(matched["matches_model"])
                self.assertFalse(matched["needs_rebuild"])
                self.assertEqual(matched["pages"], 3)
                self.assertEqual(matched["documents"][0]["doc_id"], "a")

                mismatched = vision_env.index_status("other-model")
                self.assertTrue(mismatched["present"])
                self.assertFalse(mismatched["matches_model"])
                self.assertTrue(mismatched["needs_rebuild"])
                self.assertIn("m", mismatched["detail"])
                self.assertIn("other-model", mismatched["detail"])

                # Folders with no page vectors do not count as an index.
                (root / "a" / "p0001.npy").unlink()
                (root / "a" / "p0002.npy").unlink()
                (root / "a" / "p0003.npy").unlink()
                gone = vision_env.index_status("m")
                self.assertFalse(gone["present"])


class VisionCacheTest(unittest.TestCase):
    MODEL = "vidore/colSmol-500M"

    def make_repo(self, hub: Path, model: str = MODEL, payload: bytes = b"weights") -> Path:
        folder = hub / ("models--" + model.replace("/", "--"))
        snapshot = folder / "snapshots" / "rev1"
        snapshot.mkdir(parents=True)
        (snapshot / "config.json").write_text("{}", encoding="utf-8")
        (snapshot / "model.safetensors").write_bytes(payload)
        return folder

    BASE = "vidore/ColSmolVLM-Instruct-500M-base"

    def make_adapter(
        self, hub: Path, model: str = MODEL, base: str = BASE
    ) -> Path:
        folder = hub / ("models--" + model.replace("/", "--"))
        snapshot = folder / "snapshots" / "rev1"
        snapshot.mkdir(parents=True)
        (snapshot / "adapter_config.json").write_text(
            json.dumps({"peft_type": "LORA", "base_model_name_or_path": base}),
            encoding="utf-8",
        )
        (snapshot / "adapter_model.safetensors").write_bytes(b"adapter")
        return folder

    def test_adapter_migration_copies_the_base_model_too(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp) / "home"
            donor = Path(tmp) / "donor"
            self.make_adapter(donor / "hub")
            self.make_repo(donor / "hub", self.BASE, payload=b"base weights")
            with mock.patch.dict(
                os.environ, {paths.HOME_ENV: str(home)}, clear=False
            ), mock.patch.object(
                vision_env, "_default_cache_homes",
                return_value=[(donor, donor / "hub")],
            ):
                info = vision_env.resolve_vision_cache(self.MODEL)
            self.assertTrue(info["model_present"])
            self.assertTrue(info["offline"])
            self.assertFalse(info["error"])
            app_hub = home / "cache" / "huggingface" / "hub"
            self.assertTrue(
                (
                    app_hub
                    / "models--vidore--colSmol-500M"
                    / "snapshots"
                    / "rev1"
                    / "adapter_model.safetensors"
                ).is_file()
            )
            self.assertTrue(
                (
                    app_hub
                    / "models--vidore--ColSmolVLM-Instruct-500M-base"
                    / "snapshots"
                    / "rev1"
                    / "model.safetensors"
                ).is_file()
            )
            self.assertGreaterEqual(info["bytes"], len(b"adapter") + len(b"base weights"))

    def test_incomplete_donor_is_not_copied_or_marked_offline(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp) / "home"
            donor = Path(tmp) / "donor"
            self.make_adapter(donor / "hub")  # adapter only: base missing
            with mock.patch.dict(
                os.environ, {paths.HOME_ENV: str(home)}, clear=False
            ), mock.patch.object(
                vision_env, "_default_cache_homes",
                return_value=[(donor, donor / "hub")],
            ):
                info = vision_env.resolve_vision_cache(self.MODEL)
            self.assertFalse(info["model_present"])
            self.assertFalse(info["offline"])
            self.assertIn("not downloaded yet", info["detail"])
            self.assertFalse((home / "cache" / "huggingface" / "hub").exists() and any(
                (home / "cache" / "huggingface" / "hub").iterdir()
            ))

    def test_partial_v1_migration_is_repaired_from_a_complete_cache(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp) / "home"
            donor = Path(tmp) / "donor"
            app_hub = home / "cache" / "huggingface" / "hub"
            self.make_adapter(app_hub)  # what v1.0 copied...
            (home / "cache" / "huggingface" / vision_env._CACHE_MARKER).write_text(
                "managed", encoding="utf-8"
            )
            self.make_adapter(donor / "hub")
            self.make_repo(donor / "hub", self.BASE, payload=b"base weights")
            with mock.patch.dict(
                os.environ, {paths.HOME_ENV: str(home)}, clear=False
            ), mock.patch.object(
                vision_env, "_default_cache_homes",
                return_value=[(donor, donor / "hub")],
            ):
                info = vision_env.resolve_vision_cache(self.MODEL)
            self.assertTrue(info["model_present"])
            self.assertTrue(info["offline"])
            self.assertTrue(
                (
                    app_hub
                    / "models--vidore--ColSmolVLM-Instruct-500M-base"
                    / "snapshots"
                    / "rev1"
                    / "model.safetensors"
                ).is_file()
            )

    def test_adapter_without_base_is_never_reported_offline(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp) / "home"
            app_hub = home / "cache" / "huggingface" / "hub"
            self.make_adapter(app_hub)
            with mock.patch.dict(
                os.environ, {paths.HOME_ENV: str(home)}, clear=False
            ), mock.patch.object(vision_env, "_default_cache_homes", return_value=[]):
                info = vision_env.resolve_vision_cache(self.MODEL)
            self.assertFalse(info["model_present"])
            self.assertFalse(info["offline"])
            self.assertIn(self.BASE, info["detail"])
            self.assertIn("base model", info["detail"])

    def test_configured_cache_needs_the_base_model_too(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp) / "home"
            selected = Path(tmp) / "weights"
            self.make_adapter(selected / "hub")
            with mock.patch.dict(
                os.environ, {paths.HOME_ENV: str(home)}, clear=False
            ):
                partial = vision_env.resolve_vision_cache(
                    self.MODEL, configured=str(selected)
                )
                self.assertFalse(partial["offline"])
                self.assertFalse(partial["model_present"])
                self.assertIn(self.BASE, partial["detail"])
                self.make_repo(selected / "hub", self.BASE)
                complete = vision_env.resolve_vision_cache(
                    self.MODEL, configured=str(selected)
                )
            self.assertTrue(complete["model_present"])
            self.assertTrue(complete["offline"])

    def test_a_local_base_folder_is_not_treated_as_a_hub_repo(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp) / "home"
            donor = Path(tmp) / "donor"
            self.make_adapter(donor / "hub", base="./local-base")
            with mock.patch.dict(
                os.environ, {paths.HOME_ENV: str(home)}, clear=False
            ), mock.patch.object(
                vision_env, "_default_cache_homes",
                return_value=[(donor, donor / "hub")],
            ):
                info = vision_env.resolve_vision_cache(self.MODEL)
            self.assertTrue(info["model_present"])
            self.assertTrue(info["offline"])

    def test_default_cache_is_app_owned_and_migrates_existing_weights(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp) / "home"
            donor = Path(tmp) / "donor"
            self.make_repo(donor / "hub")
            env = {paths.HOME_ENV: str(home)}
            with mock.patch.dict(os.environ, env, clear=False), mock.patch.object(
                vision_env, "_default_cache_homes",
                return_value=[(donor, donor / "hub")],
            ):
                info = vision_env.resolve_vision_cache(self.MODEL)
                expected = home / "cache" / "huggingface"
                self.assertEqual(info["path"], str(expected))
                self.assertEqual(info["hub"], str(expected / "hub"))
                self.assertTrue(info["app_owned"])
                self.assertTrue(info["model_present"])
                self.assertTrue(info["offline"])
                self.assertGreater(info["bytes"], 0)
                self.assertFalse(info["error"])
                self.assertTrue(
                    (
                        expected
                        / "hub"
                        / "models--vidore--colSmol-500M"
                        / "snapshots"
                        / "rev1"
                        / "model.safetensors"
                    ).is_file()
                )
                deleted = vision_env.delete_app_cache()
                self.assertTrue(deleted["deleted"])
                self.assertGreater(deleted["freed_bytes"], 0)
                self.assertFalse(
                    (
                        expected
                        / "hub"
                        / "models--vidore--colSmol-500M"
                    ).exists()
                )
                # The donor cache is untouched; the app just stops copying
                # from it after an explicit delete.
                self.assertTrue(
                    (
                        donor
                        / "hub"
                        / "models--vidore--colSmol-500M"
                        / "snapshots"
                        / "rev1"
                        / "model.safetensors"
                    ).is_file()
                )
                after_delete = vision_env.resolve_vision_cache(self.MODEL)
                self.assertFalse(after_delete["model_present"])
                self.assertFalse(after_delete["offline"])
                self.assertIn("not downloaded yet", after_delete["detail"])
                self.assertTrue(vision_env.resolve_vision_cache(self.MODEL)["exists"])
            with mock.patch.dict(os.environ, env, clear=False), mock.patch.object(
                vision_env, "_default_cache_homes", return_value=[]
            ):
                fresh = vision_env.resolve_vision_cache(self.MODEL)
                self.assertFalse(fresh["model_present"])
                self.assertFalse(fresh["offline"])
                self.assertTrue(fresh["app_owned"])
                self.assertTrue(Path(fresh["path"]).is_dir())

    def test_configured_cache_accepts_a_hf_home_or_hub_folder_and_is_not_deletable(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp) / "home"
            selected = Path(tmp) / "weights" / "hf_home"
            self.make_repo(selected / "hub", "some/model")
            env = {paths.HOME_ENV: str(home)}
            with mock.patch.dict(os.environ, env, clear=False):
                from_home = vision_env.resolve_vision_cache("some/model", configured=str(selected))
                self.assertEqual(from_home["path"], str(selected))
                self.assertEqual(from_home["hub"], str(selected / "hub"))
                self.assertFalse(from_home["app_owned"])
                self.assertTrue(from_home["offline"])
                self.assertTrue(from_home["model_present"])

                from_hub = vision_env.resolve_vision_cache(
                    "some/model", configured=str(selected / "hub")
                )
                self.assertEqual(from_hub["path"], str(selected))
                self.assertEqual(from_hub["hub"], str(selected / "hub"))
                self.assertTrue(from_hub["model_present"])

                from src import settings

                settings.save({"vision_cache": str(selected)})
                with self.assertRaises(ValueError):
                    vision_env.delete_app_cache()
                self.assertTrue((selected / "hub").is_dir())

    def test_a_missing_or_empty_configured_cache_is_reported(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp) / "home"
            missing = Path(tmp) / "nowhere"
            empty = Path(tmp) / "empty"
            empty.mkdir()
            env = {paths.HOME_ENV: str(home)}
            with mock.patch.dict(os.environ, env, clear=False):
                absent = vision_env.resolve_vision_cache(
                    self.MODEL, configured=str(missing)
                )
                self.assertTrue(absent["error"])
                self.assertIn("does not exist", absent["error"])
                self.assertFalse(absent["app_owned"])

                blank = vision_env.resolve_vision_cache(
                    self.MODEL, configured=str(empty)
                )
                self.assertFalse(blank["error"])
                self.assertFalse(blank["model_present"])
                self.assertFalse(blank["offline"])
                self.assertIn("not in this cache yet", blank["detail"])


if __name__ == "__main__":
    unittest.main()
