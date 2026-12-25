"""Pick the PyTorch build scripts/setup-vision.bat should install.

Prints one of ``xpu``, ``cuda`` or ``cpu``:

* ``PIXELOPDF_VISION_TORCH=xpu|cuda|cpu`` overrides the detection.
* NVIDIA: ``nvidia-smi`` is on PATH -> ``cuda`` (implemented, not measured on
  NVIDIA hardware in this project).
* Intel Arc/Graphics with driver 32.0.101.9033 or newer -> ``xpu`` (the
  measured path on the development laptop).
* Anything else -> ``cpu``.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys

XPU_MIN_DRIVER = (32, 0, 101, 9033)


def version_tuple(value: object) -> tuple[int, ...]:
    parts: list[int] = []
    for piece in str(value or "").replace(",", ".").split("."):
        digits = "".join(ch for ch in piece if ch.isdigit())
        if digits:
            parts.append(int(digits))
    while len(parts) < 4:
        parts.append(0)
    return tuple(parts[:4])


def video_controllers() -> list[dict]:
    """Ask Windows for display adapters and their driver versions."""
    try:
        result = subprocess.run(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                "Get-CimInstance Win32_VideoController | "
                "Select-Object Name,DriverVersion | ConvertTo-Json -Compress",
            ],
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
        raw = result.stdout.strip()
        if not raw:
            return []
        data = json.loads(raw)
    except Exception:
        return []
    if isinstance(data, dict):
        return [data]
    return [item for item in data if isinstance(item, dict)] if isinstance(data, list) else []


def choose(
    controllers: list[dict] | None = None,
    *,
    nvidia: bool | None = None,
    override: str | None = None,
) -> str:
    if override is None:
        override = os.environ.get("PIXELOPDF_VISION_TORCH", "")
    wanted = override.strip().lower()
    if wanted in {"xpu", "cuda", "cpu"}:
        return wanted

    if nvidia is None:
        nvidia = shutil.which("nvidia-smi") is not None
    if nvidia:
        return "cuda"

    for controller in controllers or []:
        name = str(controller.get("Name") or "")
        lowered = name.lower()
        if (
            "intel" in lowered
            and "microsoft" not in lowered
            and any(tag in lowered for tag in ("arc", "graphics", "iris", "xe"))
            and version_tuple(controller.get("DriverVersion")) >= XPU_MIN_DRIVER
        ):
            return "xpu"
    return "cpu"


def main() -> int:
    print(choose(video_controllers()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
