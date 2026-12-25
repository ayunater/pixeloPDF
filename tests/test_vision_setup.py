"""The setup helper that picks XPU, CUDA or CPU torch for this machine."""

from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path
from unittest import mock

_SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "detect_vision_torch.py"
_SPEC = importlib.util.spec_from_file_location("detect_vision_torch", _SCRIPT)
assert _SPEC and _SPEC.loader
detect = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(detect)


class DetectTorchTest(unittest.TestCase):
    def test_nvidia_machine_gets_cuda(self) -> None:
        self.assertEqual(detect.choose([], nvidia=True, override=""), "cuda")

    def test_recent_intel_arc_driver_gets_xpu(self) -> None:
        controllers = [
            {"Name": "Intel(R) Arc(TM) 140V GPU (8GB)", "DriverVersion": "32.0.101.9261"}
        ]
        self.assertEqual(detect.choose(controllers, nvidia=False, override=""), "xpu")

    def test_old_intel_driver_stays_on_cpu(self) -> None:
        controllers = [
            {"Name": "Intel(R) Arc(TM) 140V GPU (8GB)", "DriverVersion": "32.0.101.8626"}
        ]
        self.assertEqual(detect.choose(controllers, nvidia=False, override=""), "cpu")

    def test_other_or_microsoft_adapters_stay_on_cpu(self) -> None:
        controllers = [
            {"Name": "Microsoft Basic Display Adapter", "DriverVersion": "10.0.1.1"},
            {"Name": "AMD Radeon", "DriverVersion": "99.0.0.0"},
        ]
        self.assertEqual(detect.choose(controllers, nvidia=False, override=""), "cpu")

    def test_environment_override_wins(self) -> None:
        with mock.patch.dict("os.environ", {"PIXELOPDF_VISION_TORCH": "cpu"}):
            self.assertEqual(
                detect.choose(
                    [{"Name": "Intel Arc", "DriverVersion": "32.0.101.9261"}],
                    nvidia=True,
                ),
                "cpu",
            )

    def test_driver_versions_compare_numerically(self) -> None:
        self.assertGreater(
            detect.version_tuple("32.0.101.9033"),
            detect.version_tuple("32.0.101.8626"),
        )
        self.assertEqual(detect.version_tuple("31.0.101.9999") < (32, 0, 101, 9033), True)


if __name__ == "__main__":
    unittest.main()
