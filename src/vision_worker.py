"""The page-image encoder as a separate, user-managed Python process.

The installed app no longer carries PyTorch or the ColSmol weights. It runs
this script with an interpreter the user points at in Settings (or one found
on the machine) that has their own PyTorch build plus sentence-transformers.
The script uses only the standard library and, once encoding starts, numpy and
the vision packages, so it can live inside the frozen app's ``_internal/src``
folder and still run under a different Python installation.

Protocol: one JSON request per line on stdin, one JSON reply per line on
stdout. Anything the libraries print goes to stderr, never into the protocol.
Vectors travel as a temporary ``.npz`` file named by the request.

    {"op": "probe"}
    {"op": "load", "model": "...", "device": "auto", "dtype": "auto", "hf_home": ""}
    {"op": "encode", "kind": "query", "texts": ["..."], "out": "C:/tmp/x.npz"}
    {"op": "encode", "kind": "document", "images": ["C:/tmp/p1.png"], "out": "..."}
    {"op": "shutdown"}

Encode and load accept the same optional ``model``, ``device``, ``dtype`` and
``hf_home`` fields. ``python src/vision_worker.py --probe`` prints a single
probe reply and exits, for command-line checks.
"""

from __future__ import annotations

import importlib
import json
import os
import platform
import sys
import time
from pathlib import Path


def _drop_script_dir() -> None:
    """Keep this file's own folder off ``sys.path``.

    When the worker runs as ``python _internal/src/vision_worker.py`` the
    script folder is ``sys.path[0]``. That folder holds ``packaging.py`` and
    other pixeloPDF modules, which would shadow third-party packages the
    vision stack imports (``transformers`` needs PyPI's ``packaging``). The
    worker imports nothing from its own folder, so removing it is safe.
    """
    try:
        folder = os.path.normcase(os.path.dirname(os.path.abspath(__file__)))
    except OSError:
        return
    kept: list[str] = []
    for entry in sys.path:
        try:
            same = bool(entry) and os.path.normcase(os.path.abspath(entry)) == folder
        except OSError:
            same = False
        if not same:
            kept.append(entry)
    sys.path[:] = kept


_drop_script_dir()

DEVICE_CHOICES = ("auto", "xpu", "cuda", "cpu")
DTYPE_CHOICES = ("auto", "float32", "float16", "bfloat16")
REQUIRED_MODULES = (
    "torch",
    "torchvision",
    "sentence_transformers",
    "transformers",
    "peft",
    "accelerate",
)


class WorkerError(Exception):
    """A request failed; ``code`` tells the app whether to degrade or report."""

    def __init__(self, message: str, code: str = "error") -> None:
        super().__init__(message)
        self.code = code


def _log(message: str) -> None:
    try:
        print(message, file=sys.stderr, flush=True)
    except Exception:
        pass


def _device_available(torch, name: str) -> bool:
    try:
        if name == "xpu":
            xpu = getattr(torch, "xpu", None)
            return bool(xpu is not None and xpu.is_available())
        if name == "cuda":
            cuda = getattr(torch, "cuda", None)
            return bool(cuda is not None and cuda.is_available())
    except Exception:
        return False
    return name == "cpu"


def _device_names(torch, name: str) -> list[str]:
    backend = getattr(torch, name, None)
    if backend is None:
        return []
    names: list[str] = []
    try:
        count = int(backend.device_count())
    except Exception:
        return names
    for index in range(max(0, min(count, 8))):
        try:
            names.append(str(backend.get_device_name(index)))
        except Exception:
            names.append(f"{name} device {index}")
    return names


def resolve_runtime(torch, device: str = "auto", dtype: str = "auto") -> tuple[str, str]:
    wanted_device = str(device or "auto").strip().lower()
    if wanted_device not in DEVICE_CHOICES:
        raise WorkerError(
            f"unknown device {device!r}; choose one of {', '.join(DEVICE_CHOICES)}"
        )
    if wanted_device == "auto":
        if _device_available(torch, "xpu"):
            resolved_device = "xpu"
        elif _device_available(torch, "cuda"):
            resolved_device = "cuda"
        else:
            resolved_device = "cpu"
    else:
        if not _device_available(torch, wanted_device):
            raise WorkerError(
                f"device {wanted_device!r} was requested but this PyTorch "
                f"({getattr(torch, '__version__', '?')}) cannot use it"
            )
        resolved_device = wanted_device

    wanted_dtype = str(dtype or "auto").strip().lower()
    if wanted_dtype == "auto":
        if resolved_device == "xpu":
            resolved_dtype = "bfloat16"
        elif resolved_device == "cuda":
            try:
                supports_bf16 = bool(torch.cuda.is_bf16_supported())
            except Exception:
                supports_bf16 = False
            resolved_dtype = "bfloat16" if supports_bf16 else "float16"
        else:
            resolved_dtype = "float32"
    else:
        if wanted_dtype not in DTYPE_CHOICES[1:]:
            raise WorkerError(
                f"unknown dtype {dtype!r}; choose one of {', '.join(DTYPE_CHOICES)}"
            )
        resolved_dtype = wanted_dtype
    return resolved_device, resolved_dtype


def probe() -> dict:
    """Report this interpreter's vision packages, devices and versions."""
    info: dict = {
        "ok": False,
        "python": sys.executable,
        "version": platform.python_version(),
        "executable": sys.executable,
        "missing": [],
        "errors": {},
        "versions": {},
        "devices": {"cpu": True, "cuda": False, "xpu": False},
        "device_names": {"cpu": [], "cuda": [], "xpu": []},
        "recommended_device": "cpu",
        "recommended_dtype": "float32",
    }
    modules: dict = {}
    for name in REQUIRED_MODULES:
        try:
            module = importlib.import_module(name)
        except Exception as exc:  # ImportError, DLL mismatch, broken wheel
            info["missing"].append(name)
            info["errors"][name] = f"{type(exc).__name__}: {exc}"
            info["versions"][name] = None
            continue
        modules[name] = module
        info["versions"][name] = str(getattr(module, "__version__", "unknown"))

    torch = modules.get("torch")
    if torch is not None:
        info["torch"] = str(getattr(torch, "__version__", "unknown"))
        try:
            if _device_available(torch, "xpu"):
                info["devices"]["xpu"] = True
                info["device_names"]["xpu"] = _device_names(torch, "xpu")
        except Exception as exc:
            info["errors"]["xpu"] = f"{type(exc).__name__}: {exc}"
        try:
            if _device_available(torch, "cuda"):
                info["devices"]["cuda"] = True
                info["device_names"]["cuda"] = _device_names(torch, "cuda")
        except Exception as exc:
            info["errors"]["cuda"] = f"{type(exc).__name__}: {exc}"
        if info["devices"]["xpu"]:
            info["recommended_device"] = "xpu"
            info["recommended_dtype"] = "bfloat16"
        elif info["devices"]["cuda"]:
            info["recommended_device"] = "cuda"
            try:
                info["recommended_dtype"] = (
                    "bfloat16" if torch.cuda.is_bf16_supported() else "float16"
                )
            except Exception:
                info["recommended_dtype"] = "float16"

    for name in ("torch", "torchvision", "sentence_transformers", "transformers", "peft", "accelerate"):
        info[name] = info["versions"].get(name)
    info["ok"] = not info["missing"]
    if info["missing"]:
        detail = "; ".join(
            f"{name}: {info['errors'].get(name, 'not installed')}"
            for name in info["missing"]
        )
        info["error"] = f"missing vision packages ({', '.join(info['missing'])}): {detail}"
    return info


def _apply_hf_home(hf_home: str, hf_offline: bool = False) -> dict:
    """Point Hugging Face at the chosen cache home.

    The app passes either its own cache or a folder the user selected in
    Settings (an HF home containing ``hub``, or the hub folder itself). When
    the selected model is already in that cache the request also sets
    ``hf_offline`` so loading never touches the network; a fresh app cache
    leaves the network enabled so the first use can download weights into it.
    """
    text = str(hf_home or "").strip()
    kwargs: dict = {}
    if text:
        home = Path(text).expanduser()
        if not home.is_dir():
            # The folder disappeared after it was selected. Do not silently
            # create weights there; use the interpreter's normal online cache.
            os.environ["HF_HUB_OFFLINE"] = "0"
            os.environ["TRANSFORMERS_OFFLINE"] = "0"
            return kwargs
        hub = home / "hub"
        if not hub.is_dir() and (
            home.name.lower() == "hub" or any(home.glob("models--*"))
        ):
            hub = home
            home = home.parent
        hub.mkdir(parents=True, exist_ok=True)
        os.environ["HF_HOME"] = str(home)
        os.environ["HF_HUB_CACHE"] = str(hub)
        offline = bool(hf_offline)
        os.environ["HF_HUB_OFFLINE"] = "1" if offline else "0"
        os.environ["TRANSFORMERS_OFFLINE"] = "1" if offline else "0"
        kwargs = {
            "cache_folder": str(hub),
            "local_files_only": offline,
        }
    return kwargs


_MODELS: dict[tuple[str, str, str, str], tuple[object, str, str]] = {}


def load_model(
    model_name: str,
    device: str,
    dtype: str,
    hf_home: str,
    hf_offline: bool = False,
):
    """Load (or reuse) one MultiVectorEncoder; returns (model, device, dtype)."""
    model_name = str(model_name or "").strip()
    if not model_name:
        raise WorkerError("no image model name was given")
    key = (
        model_name,
        str(device or "auto"),
        str(dtype or "auto"),
        str(hf_home or ""),
        bool(hf_offline),
    )
    if key in _MODELS:
        return _MODELS[key]

    load_kwargs = _apply_hf_home(hf_home, hf_offline)
    try:
        import torch
        from sentence_transformers import MultiVectorEncoder
    except ImportError as exc:
        raise WorkerError(
            f"this Python lacks the page-image packages ({type(exc).__name__}: {exc})",
            code="unavailable",
        ) from exc

    resolved_device, resolved_dtype = resolve_runtime(torch, device, dtype)
    _log(
        f"page-image encoder using torch device={resolved_device} dtype={resolved_dtype} "
        f"({model_name}, python {sys.executable})"
    )
    if str(device or "auto").strip().lower() == "auto" and resolved_device == "cpu":
        versions = getattr(torch, "version", None)
        if getattr(versions, "xpu", None):
            _log(
                f"torch {getattr(torch, '__version__', '?')} has XPU support but no "
                "XPU device is usable; page-image encoding falls back to CPU (slow)"
            )
        elif getattr(versions, "cuda", None):
            _log(
                f"torch {getattr(torch, '__version__', '?')} has CUDA support but no "
                "CUDA device is usable; page-image encoding falls back to CPU (slow)"
            )
    try:
        encoder = MultiVectorEncoder(
            model_name,
            device=resolved_device,
            model_kwargs={"dtype": getattr(torch, resolved_dtype)},
            **load_kwargs,
        )
    except Exception as exc:
        raise WorkerError(
            f"cannot load {model_name!r} on {resolved_device} ({resolved_dtype}): {exc}"
        ) from exc
    _MODELS[key] = (encoder, resolved_device, resolved_dtype)
    return _MODELS[key]


def _as_array(item, *, allow_scalar: bool = False):
    import numpy as np

    if hasattr(item, "detach"):
        item = item.detach().cpu().float().numpy()
    array = np.asarray(item, dtype=np.float32)
    if array.ndim != 2 or 0 in array.shape:
        raise WorkerError(
            f"the encoder returned an unexpected array shape {array.shape}; "
            "expected patches x dimensions"
        )
    return array


def encode(request: dict, response: dict) -> None:
    import numpy as np

    model_name = str(request.get("model") or "").strip()
    device = request.get("device", "auto")
    dtype = request.get("dtype", "auto")
    hf_home = request.get("hf_home", "")
    hf_offline = bool(request.get("hf_offline", False))
    encoder, resolved_device, resolved_dtype = load_model(
        model_name, device, dtype, hf_home, hf_offline
    )
    kind = request.get("kind")
    if kind == "query":
        texts = [str(text) for text in (request.get("texts") or [])]
        if not texts:
            raise WorkerError("no query texts were given")
        items = encoder.encode_query(texts)
        expected = len(texts)
    elif kind == "document":
        images = [str(image) for image in (request.get("images") or [])]
        if not images:
            raise WorkerError("no page images were given")
        items = encoder.encode_document(images)
        expected = len(images)
    else:
        raise WorkerError(f"unknown encode kind {kind!r}")

    arrays = [_as_array(item) for item in items]
    if len(arrays) != expected:
        raise WorkerError(
            f"the encoder returned {len(arrays)} arrays for {expected} inputs"
        )
    out = str(request.get("out") or "").strip()
    if not out:
        raise WorkerError("encode request has no output path")
    destination = Path(out)
    destination.parent.mkdir(parents=True, exist_ok=True)
    np.savez(destination, **{str(index): array for index, array in enumerate(arrays)})
    response.update(
        {
            "count": len(arrays),
            "shapes": [list(array.shape) for array in arrays],
            "dim": int(arrays[0].shape[1]),
            "model": model_name,
            "device": resolved_device,
            "dtype": resolved_dtype,
        }
    )


def handle(request: dict) -> dict:
    op = str(request.get("op") or "").strip().lower()
    response: dict = {"ok": True, "op": op}
    if "id" in request:
        response["id"] = request["id"]
    if op == "probe":
        result = probe()
        result["op"] = "probe"
        if "id" in response:
            result["id"] = response["id"]
        return result
    if op == "load":
        started = time.perf_counter()
        model_name = str(request.get("model") or "").strip()
        _, device, dtype = load_model(
            model_name,
            request.get("device", "auto"),
            request.get("dtype", "auto"),
            request.get("hf_home", ""),
            bool(request.get("hf_offline", False)),
        )
        response.update(
            {
                "model": model_name,
                "device": device,
                "dtype": dtype,
                "seconds": round(time.perf_counter() - started, 2),
            }
        )
        return response
    if op == "encode":
        encode(request, response)
        return response
    if op == "shutdown":
        return response
    raise WorkerError(f"unknown op {op!r}")


def _protocol_stream():
    """Duplicate fd 1 for JSON replies and send every other stdout to stderr."""
    try:
        sys.stdout.flush()
    except Exception:
        pass
    try:
        fd = os.dup(1)
        os.dup2(2, 1)
        stream = os.fdopen(fd, "w", encoding="utf-8", buffering=1, newline="\n")
    except OSError:
        stream = sys.stdout
    sys.stdout = sys.stderr
    return stream


def _write(stream, payload: dict) -> None:
    stream.write(json.dumps(payload, ensure_ascii=False) + "\n")
    stream.flush()


def _read_request():
    line = sys.stdin.buffer.readline()
    if not line:
        return None
    text = line.decode("utf-8", errors="replace").strip()
    if not text:
        return {}
    return json.loads(text)


def serve() -> int:
    try:
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    stream = _protocol_stream()
    while True:
        try:
            request = _read_request()
        except Exception as exc:
            _write(stream, {"ok": False, "code": "error", "error": f"bad request JSON: {exc}"})
            continue
        if request is None:
            break
        if request == {}:
            continue
        try:
            response = handle(request)
        except WorkerError as exc:
            response = {
                "ok": False,
                "code": exc.code,
                "error": str(exc),
            }
            if "id" in request:
                response["id"] = request["id"]
        except Exception as exc:
            response = {
                "ok": False,
                "code": "error",
                "error": f"{type(exc).__name__}: {exc}",
            }
            if "id" in request:
                response["id"] = request["id"]
        _write(stream, response)
        if str(request.get("op") or "").lower() == "shutdown":
            break
    return 0


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if "--probe" in args:
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
        print(json.dumps(probe(), ensure_ascii=False))
        return 0
    return serve()


if __name__ == "__main__":
    raise SystemExit(main())
