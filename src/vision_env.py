"""Find a user-managed Python with the vision stack and explain the fit.

The installed app carries no PyTorch and no ColSmol weights. Page-image
encoding runs ``src/vision_worker.py`` under an interpreter the user chose in
Settings (``vision_python``) or one discovered on the machine. This module
owns:

* interpreter discovery and probing (``probe`` runs the worker's ``probe`` op
  in a subprocess, cached per interpreter so torch is imported once),
* the hardware compatibility note (CPU, Intel XPU or NVIDIA CUDA) with the
  install command and the PyTorch selector URL shown in Settings,
* a torch-free view of the built page-image index and whether its model still
  matches the selected ``vision_model``.

Nothing here imports torch or touches the network.
"""

from __future__ import annotations

import copy
import json
import os
import platform
import shutil
import subprocess
import sys
import threading
from pathlib import Path

from src import paths, settings

XPU_MIN_DRIVER = (32, 0, 101, 9033)
PYTORCH_SELECTOR_URL = "https://pytorch.org/get-started/locally/"
PROBE_TIMEOUT = 60.0
REQUIRED_MODULES = (
    "torch",
    "torchvision",
    "sentence_transformers",
    "transformers",
    "peft",
    "accelerate",
)

_HARDWARE_CACHE: dict | None = None
_HARDWARE_LOCK = threading.Lock()
_PROBE_CACHE: dict[str, dict] = {}
_PROBE_LOCK = threading.Lock()
_PROBE_FILE_NAME = "vision_probe.json"


# -- image-model cache ------------------------------------------------------

_CACHE_LOCK = threading.Lock()
# Written once weights were migrated into (or deleted from) the app-owned
# cache. Its presence stops the app from copying old Hugging Face weights back
# after the user deliberately deleted the app cache; removing the whole app
# data folder removes the marker too, so a fresh install migrates again.
_CACHE_MARKER = ".pixelopdf-managed"


def _cache_paths(path: Path) -> tuple[Path, Path]:
    """Normalise a user-supplied folder to ``(HF_HOME, hub)``.

    Accepts the Hugging Face home (the folder containing ``hub``), the ``hub``
    folder itself, or a plain folder the user wants to use as a cache home.
    """
    expanded = Path(str(path)).expanduser()
    if not expanded.is_absolute():
        expanded = Path.cwd() / expanded
    expanded = Path(os.path.normpath(str(expanded)))
    if (expanded / "hub").is_dir():
        return expanded, expanded / "hub"
    if expanded.is_dir():
        try:
            has_repos = any(
                child.is_dir() and child.name.startswith("models--")
                for child in expanded.iterdir()
            )
        except OSError:
            has_repos = False
        if expanded.name.lower() == "hub" or has_repos:
            return expanded.parent, expanded
    return expanded, expanded / "hub"


def _repo_dir(hub: Path, model: str) -> Path:
    return hub / ("models--" + str(model).replace("/", "--"))


def has_model(hub: Path, model: str) -> bool:
    """Does this hub folder already hold a snapshot of ``model``?"""
    if not model:
        return False
    repo = _repo_dir(hub, model)
    snapshots = repo / "snapshots"
    try:
        if snapshots.is_dir():
            return any(folder.is_dir() for folder in snapshots.iterdir())
        return repo.is_dir() and any(repo.iterdir())
    except OSError:
        return False


def _snapshot_dirs(repo: Path) -> list[Path]:
    snapshots = repo / "snapshots"
    try:
        if snapshots.is_dir():
            return sorted(folder for folder in snapshots.iterdir() if folder.is_dir())
        if repo.is_dir():
            return [repo]
    except OSError:
        pass
    return []


def _looks_like_local_path(value: str) -> bool:
    return (
        value.startswith((".", "/", "\\", "~"))
        or (len(value) > 1 and value[1] == ":")
        or "\\" in value
    )


def _base_models(repo: Path) -> list[str]:
    """Hub repos a PEFT adapter in ``repo`` needs besides its own weights.

    ``vidore/colSmol-500M`` is only a LoRA adapter (~71 MB); its
    ``adapter_config.json`` names ``vidore/ColSmolVLM-Instruct-500M-base``
    (~880 MB) as the model it patches. Both repos must be cached for the
    adapter to load offline.
    """
    names: list[str] = []
    for snapshot in _snapshot_dirs(repo):
        try:
            payload = json.loads(
                (snapshot / "adapter_config.json").read_text(encoding="utf-8")
            )
        except (OSError, ValueError, AttributeError):
            continue
        base = str(payload.get("base_model_name_or_path") or "").strip()
        if not base or base in names or _looks_like_local_path(base):
            continue
        names.append(base)
    return names


def missing_model_parts(hub: Path, model: str) -> list[str]:
    """Repos in ``hub`` still missing before ``model`` can load offline.

    Empty when the model and every base model its adapter config names are
    present. Anything else means the cache is incomplete and must not be
    reported offline.
    """
    if not model:
        return []
    if not has_model(hub, model):
        return [model]
    return [
        name
        for name in _base_models(_repo_dir(hub, model))
        if not has_model(hub, name)
    ]


def model_ready(hub: Path, model: str) -> bool:
    """True when ``model`` and its base model (if any) are both cached."""
    return bool(model) and not missing_model_parts(hub, model)


def _default_cache_homes() -> list[tuple[Path, Path]]:
    """Existing Hugging Face caches outside the app, best first."""
    found: list[tuple[Path, Path]] = []

    def add(home: Path | None, hub: Path | None = None) -> None:
        if home is None and hub is None:
            return
        if hub is None:
            home, hub = _cache_paths(home)  # type: ignore[arg-type]
        elif home is None:
            home, hub = _cache_paths(hub)
        home, hub = Path(os.path.normpath(str(home))), Path(os.path.normpath(str(hub)))
        key = _norm(hub)
        if any(_norm(existing[1]) == key for existing in found):
            return
        found.append((home, hub))

    hub_env = os.environ.get("HF_HUB_CACHE", "").strip()
    if hub_env:
        add(None, Path(hub_env))
    home_env = os.environ.get("HF_HOME", "").strip()
    if home_env:
        add(Path(home_env))
    add(Path.home() / ".cache" / "huggingface")
    legacy = paths.vision_home()
    if legacy is not None:
        legacy_home, legacy_hub = _cache_paths(legacy)
        add(legacy_home, legacy_hub)
    return found


def _dir_bytes(path: Path) -> int:
    total = 0
    try:
        for item in path.rglob("*"):
            if item.is_file():
                try:
                    total += item.stat().st_size
                except OSError:
                    pass
    except OSError:
        pass
    return total


def _under(path: Path, parent: Path) -> bool:
    try:
        return Path(os.path.normcase(str(path.resolve()))).is_relative_to(
            Path(os.path.normcase(str(parent.resolve())))
        )
    except OSError:
        return False


def _mark_app_cache(home: Path) -> None:
    try:
        home.mkdir(parents=True, exist_ok=True)
        (home / _CACHE_MARKER).write_text(
            "Owned by pixeloPDF. Remove this folder to delete the image-model cache.\n",
            encoding="utf-8",
        )
    except OSError:
        pass


def _describe_cache(
    home: Path,
    hub: Path,
    *,
    model: str,
    configured: str,
    offline: bool,
    app_owned: bool,
    error: str = "",
) -> dict:
    models: list[str] = []
    if hub.is_dir():
        try:
            for folder in sorted(hub.iterdir()):
                if folder.is_dir() and folder.name.startswith("models--"):
                    models.append(folder.name[len("models--") :].replace("--", "/"))
        except OSError:
            pass
    missing = missing_model_parts(hub, model) if model else []
    present = bool(model) and not missing
    required = [model] + _base_models(_repo_dir(hub, model)) if model else []
    size = sum(_dir_bytes(_repo_dir(hub, name)) for name in required) if present else 0
    label = configured or str(home)
    incomplete = bool(model) and bool(missing) and missing != [model]
    if error:
        detail = error
    elif configured and present:
        detail = (
            f"Using the image-model cache at {home}. "
            f" {model} is present ({size / (1024 * 1024):.1f} MB); it loads offline."
        )
    elif configured and incomplete:
        detail = (
            f"Using the image-model cache at {home}. {model} is present but its base "
            f"model {', '.join(missing)} is missing; it cannot load offline and the "
            "worker may download it there."
        )
    elif configured:
        detail = (
            f"Using the image-model cache at {home}."
            f" {model} is not in this cache yet; the worker may download it there."
        )
    elif present:
        detail = (
            f"Using the app-owned image-model cache at {home} "
            f"({size / (1024 * 1024):.1f} MB for {model}); it loads offline."
        )
    elif incomplete:
        detail = (
            f"The app-owned image-model cache is {home}. {model} is present but its base "
            f"model {', '.join(missing)} is missing; the worker will fetch it there on "
            "first use."
        )
    else:
        detail = (
            f"The app-owned image-model cache is {home}. {model} is not downloaded yet; "
            "the worker will fetch it there on first use."
        )
    return {
        "path": str(home),
        "hub": str(hub),
        "configured": configured,
        "app_owned": app_owned,
        "exists": home.is_dir(),
        "offline": offline,
        "model": model,
        "model_present": present,
        "models": models,
        "bytes": size,
        "detail": detail,
        "error": error,
    }


def resolve_vision_cache(
    model: str | None = None,
    *,
    configured: str | None = None,
    migrate: bool = True,
) -> dict:
    """Where the image model lives, and whether the worker can load it offline.

    ``vision_cache`` may point at any folder on any drive (the Hugging Face
    home containing ``hub``, or the hub folder itself). Empty means the
    app-owned cache under the per-user app folder. Existing weights in the
    normal Hugging Face cache are copied into app storage on first use so an
    upgrade keeps working without depending on the old cache or a checkout.
    """
    model = str(model if model is not None else settings.get("vision_model", "") or "").strip()
    raw = (
        str(configured if configured is not None else settings.get("vision_cache", "") or "")
        .strip()
        .strip('"')
        .strip("'")
    )
    if raw:
        home, hub = _cache_paths(Path(raw))
        app_owned = _under(home, paths.data_dir())
        if not home.is_dir():
            return _describe_cache(
                home,
                hub,
                model=model,
                configured=raw,
                offline=False,
                app_owned=app_owned,
                error=(
                    f"the image-model cache folder does not exist: {home}. "
                    "Set the correct folder in Settings -> Page-image retrieval, or clear "
                    "the field to use the app-owned cache."
                ),
            )
        present = model_ready(hub, model)
        return _describe_cache(
            home,
            hub,
            model=model,
            configured=raw,
            offline=present,
            app_owned=app_owned,
        )

    app_home = paths.vision_cache_dir()
    app_home, app_hub = app_home, app_home / "hub"
    try:
        app_home.mkdir(parents=True, exist_ok=True)
        app_hub.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        return _describe_cache(
            app_home,
            app_hub,
            model=model,
            configured="",
            offline=False,
            app_owned=True,
            error=f"cannot create the app image-model cache at {app_home}: {exc}",
        )

    error = ""
    explicit_delete = (app_home / _CACHE_MARKER).exists()
    # A marker from an explicit delete stops re-copying a model that was
    # removed, but a model already present with its base missing (v1.0 copied
    # only the adapter) is still repaired from a complete donor cache.
    skipped = explicit_delete and not has_model(app_hub, model)
    if model and migrate and not skipped and not model_ready(app_hub, model):
        donor = next(
            (
                (home, hub)
                for home, hub in _default_cache_homes()
                if model_ready(hub, model)
            ),
            None,
        )
        if donor is not None:
            with _CACHE_LOCK:
                # Copy the adapter and every base repo its config names: a
                # LoRA adapter alone cannot load offline.
                required = [model] + _base_models(_repo_dir(donor[1], model))
                for name in required:
                    if has_model(app_hub, name):
                        continue
                    source = _repo_dir(donor[1], name)
                    target = _repo_dir(app_hub, name)
                    try:
                        target.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copytree(source, target, dirs_exist_ok=True)
                    except OSError as exc:
                        # A copy failure is not fatal: reporting the cache as
                        # incomplete lets the worker download the missing part
                        # instead of being forced offline with half a model.
                        error = (
                            f"could not copy {name} from {donor[0]} into the app cache "
                            f"at {app_home}: {exc}"
                        )
                        break
                if not error and model_ready(app_hub, model):
                    _mark_app_cache(app_home)
    present = model_ready(app_hub, model)
    return _describe_cache(
        app_home,
        app_hub,
        model=model,
        configured="",
        offline=present,
        app_owned=True,
        error=error,
    )


def cache_model_dir(model: str, *, configured: str | None = None) -> Path:
    """The folder to copy into app storage for one model (used by tests/tools)."""
    cache = resolve_vision_cache(model, configured=configured)
    return _repo_dir(Path(cache["hub"]), model)


def delete_app_cache() -> dict:
    """Delete the app-owned image-model cache; refuse an external folder."""
    configured = str(settings.get("vision_cache", "") or "").strip()
    if configured:
        raise ValueError(
            "the image-model cache is an external folder you chose; clear the cache "
            "folder setting before deleting the app-owned cache"
        )
    target = paths.vision_cache_dir()
    freed = _dir_bytes(target)
    if target.exists():
        shutil.rmtree(target)
    # Keep the folder with its marker so the next status check reports an
    # empty app cache instead of migrating the old Hugging Face weights again.
    _mark_app_cache(target)
    return {"deleted": True, "path": str(target), "freed_bytes": freed}


def _creationflags() -> int:
    return int(getattr(subprocess, "CREATE_NO_WINDOW", 0))


def _norm(path: str | Path) -> str:
    return os.path.normcase(os.path.abspath(os.path.expanduser(str(path))))


def version_tuple(value: object) -> tuple[int, ...]:
    parts: list[int] = []
    for piece in str(value or "").replace(",", ".").split("."):
        digits = "".join(ch for ch in piece if ch.isdigit())
        if digits:
            parts.append(int(digits))
    while len(parts) < 4:
        parts.append(0)
    return tuple(parts[:4])


# -- interpreters -----------------------------------------------------------


def _py_launcher_pythons() -> list[str]:
    if os.name != "nt":
        return []
    found: list[str] = []
    try:
        completed = subprocess.run(
            ["py", "-0p"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=10,
            check=False,
            creationflags=_creationflags(),
        )
    except Exception:
        return found
    for line in (completed.stdout or "").splitlines():
        marker = line.lower().find("python.exe")
        if marker < 0:
            continue
        # The line is e.g. " -V:3.14 *        C:\...\python.exe"; keep from
        # the drive/root token so spaces in the install path survive.
        start = line.rfind("*", 0, marker)
        candidate = line[(start + 1) :] if start >= 0 else line
        candidate = candidate.strip()
        drive = candidate.find(":")
        if drive > 0:
            candidate = candidate[: drive - 1].rstrip() + candidate[drive - 1 :]
        if candidate and Path(candidate).is_file():
            found.append(candidate)
    return found


def _windows_common_pythons() -> list[str]:
    if os.name != "nt":
        return []
    bases: list[Path] = []
    local = os.environ.get("LOCALAPPDATA")
    if local:
        bases.append(Path(local) / "Programs" / "Python")
    for env_name in ("ProgramFiles", "ProgramFiles(x86)"):
        value = os.environ.get(env_name)
        if value:
            bases.append(Path(value))
    bases.append(Path("C:/"))
    found: list[str] = []
    for base in bases:
        if not base.is_dir():
            continue
        for folder in sorted(base.glob("Python*")):
            candidate = folder / "python.exe"
            if candidate.is_file():
                found.append(str(candidate))
    return found


def discover_interpreters() -> list[str]:
    """Every plausible interpreter, best first, deduplicated."""
    candidates: list[str] = []

    def add(value: str | None) -> None:
        if not value:
            return
        path = Path(value).expanduser()
        if not path.is_file():
            return
        key = _norm(path)
        for existing in candidates:
            if _norm(existing) == key:
                return
        candidates.append(str(path))

    if not paths.is_frozen():
        root = paths.project_root()
        for relative in (
            ".venv/Scripts/python.exe",
            ".venv/bin/python",
            "venv/Scripts/python.exe",
        ):
            add(str(root / relative))
        add(sys.executable)

    for value in _py_launcher_pythons():
        add(value)
    for name in ("python", "python3"):
        add(shutil.which(name))
    for value in _windows_common_pythons():
        add(value)
    return candidates[:8]


def candidate_interpreters(configured: str | None = None) -> list[str]:
    """Configured interpreter only when set; otherwise auto-detected ones."""
    if configured is None:
        configured = str(settings.get("vision_python", "") or "").strip()
    if configured:
        return [str(Path(configured).expanduser())]
    return discover_interpreters()


def clear_probe_cache() -> None:
    """Forget in-memory probes and the on-disk cache of successful ones."""
    with _PROBE_LOCK:
        _PROBE_CACHE.clear()
    try:
        (paths.data_dir() / _PROBE_FILE_NAME).unlink(missing_ok=True)
    except OSError:
        pass


def _probe_key(path: Path) -> str:
    """Path plus file identity, so replacing an interpreter invalidates a cache."""
    try:
        stat = path.stat()
        return f"{_norm(path)}|{stat.st_mtime_ns}|{stat.st_size}"
    except OSError:
        return _norm(path)


def _read_probe_file() -> dict:
    path = paths.data_dir() / _PROBE_FILE_NAME
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError):
        return {}
    return raw if isinstance(raw, dict) else {}


def _write_probe_file(data: dict) -> None:
    path = paths.data_dir() / _PROBE_FILE_NAME
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(path.name + ".tmp")
        temporary.write_text(json.dumps(data), encoding="utf-8")
        os.replace(temporary, path)
    except OSError:
        pass


def _empty_probe(python: str, error: str) -> dict:
    return {
        "ok": False,
        "python": python,
        "missing": list(REQUIRED_MODULES),
        "errors": {"python": error},
        "error": error,
        "versions": {name: None for name in REQUIRED_MODULES},
        "devices": {"cpu": False, "cuda": False, "xpu": False},
        "device_names": {"cpu": [], "cuda": [], "xpu": []},
        "recommended_device": "cpu",
        "recommended_dtype": "float32",
    }


def _parse_reply(stdout: str) -> dict | None:
    for line in reversed((stdout or "").splitlines()):
        text = line.strip()
        if not text.startswith("{"):
            continue
        try:
            payload = json.loads(text)
        except ValueError:
            continue
        if isinstance(payload, dict) and "ok" in payload:
            return payload
    return None


def probe(python: str, *, refresh: bool = False, timeout: float = PROBE_TIMEOUT) -> dict:
    """Run the vision worker's probe op under ``python``.

    Successful probes are cached in memory and in ``vision_probe.json`` under
    the user-data folder (keyed by interpreter path + file identity), so a
    restart does not re-import torch just to render Settings. Failures are
    never persisted: installing torch later takes effect on the next call.
    ``refresh=True`` ignores both caches and replaces the entry.
    """
    path = Path(str(python)).expanduser()
    key = _probe_key(path)
    if not refresh:
        with _PROBE_LOCK:
            cached = _PROBE_CACHE.get(key)
            if cached is not None and cached.get("ok"):
                return copy.deepcopy(cached)
        persisted = _read_probe_file().get(key)
        if isinstance(persisted, dict) and persisted.get("ok"):
            with _PROBE_LOCK:
                _PROBE_CACHE[key] = copy.deepcopy(persisted)
            return copy.deepcopy(persisted)

    result: dict
    if not path.is_file():
        result = _empty_probe(str(python), f"interpreter not found: {path}")
    elif not paths.vision_worker().is_file():
        result = _empty_probe(
            str(path), f"vision worker script missing: {paths.vision_worker()}"
        )
    else:
        env = os.environ.copy()
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTHONUTF8"] = "1"
        command = [str(path), "-u", str(paths.vision_worker())]
        try:
            completed = subprocess.run(
                command,
                input=json.dumps({"op": "probe"}) + "\n",
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
                env=env,
                creationflags=_creationflags(),
                check=False,
            )
        except subprocess.TimeoutExpired:
            result = _empty_probe(
                str(path), f"probing this interpreter timed out after {timeout:g} s"
            )
        except OSError as exc:
            result = _empty_probe(str(path), f"cannot start this interpreter: {exc}")
        else:
            reply = _parse_reply(completed.stdout)
            if reply is None:
                tail = (completed.stderr or completed.stdout or "").strip()[-400:]
                result = _empty_probe(
                    str(path),
                    "this interpreter did not answer the probe"
                    + (f" ({tail})" if tail else ""),
                )
            else:
                result = reply
            result["python"] = str(path)
            result["exit_code"] = completed.returncode
            if not result.get("ok") and completed.stderr:
                result["stderr_tail"] = completed.stderr.strip()[-400:]

    if result.get("ok"):
        with _PROBE_LOCK:
            _PROBE_CACHE[key] = copy.deepcopy(result)
        data = _read_probe_file()
        data[key] = copy.deepcopy(result)
        _write_probe_file(data)
    else:
        with _PROBE_LOCK:
            _PROBE_CACHE.pop(key, None)
        data = _read_probe_file()
        if key in data:
            data.pop(key, None)
            _write_probe_file(data)
    return copy.deepcopy(result)


def select_interpreter(
    configured: str | None = None, *, refresh: bool = False
) -> tuple[str | None, dict | None, list[dict]]:
    """Probe the configured (or discovered) interpreters; pick the first usable."""
    text = (
        str(configured).strip()
        if configured is not None
        else str(settings.get("vision_python", "") or "").strip()
    )
    attempts: list[dict] = []
    selected_path: str | None = None
    selected_info: dict | None = None
    for path in candidate_interpreters(text):
        info = probe(path, refresh=refresh)
        attempts.append(info)
        if info.get("ok"):
            selected_path = path
            selected_info = info
            break
    return selected_path, selected_info, attempts


# -- hardware compatibility --------------------------------------------------


def video_controllers() -> list[dict]:
    """Display adapters and driver versions from Windows, best effort."""
    if os.name != "nt":
        return []
    try:
        completed = subprocess.run(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                "Get-CimInstance Win32_VideoController | "
                "Select-Object Name,DriverVersion | ConvertTo-Json -Compress",
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=20,
            check=False,
            creationflags=_creationflags(),
        )
        raw = (completed.stdout or "").strip()
        if not raw:
            return []
        data = json.loads(raw)
    except Exception:
        return []
    if isinstance(data, dict):
        return [data]
    return [item for item in data if isinstance(item, dict)] if isinstance(data, list) else []


def nvidia_gpus() -> list[dict]:
    """Names/driver versions from nvidia-smi when it exists."""
    if shutil.which("nvidia-smi") is None:
        return []
    try:
        completed = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,driver_version",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=8,
            check=False,
            creationflags=_creationflags(),
        )
    except Exception:
        return [{"Name": "NVIDIA GPU"}]
    gpus: list[dict] = []
    for line in (completed.stdout or "").splitlines():
        line = line.strip()
        if not line:
            continue
        parts = [part.strip() for part in line.split(",")]
        gpus.append(
            {
                "Name": parts[0],
                "DriverVersion": parts[1] if len(parts) > 1 else "",
                "vendor": "NVIDIA",
            }
        )
    return gpus or [{"Name": "NVIDIA GPU", "DriverVersion": "", "vendor": "NVIDIA"}]


def choose_plan(
    controllers: list[dict] | None = None,
    *,
    nvidia: bool = False,
    override: str = "",
) -> str:
    """Pick the PyTorch wheel family for this machine: xpu, cuda or cpu."""
    wanted = str(override or "").strip().lower()
    if wanted in {"xpu", "cuda", "cpu"}:
        return wanted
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


def cpu_name() -> str:
    return (
        os.environ.get("PROCESSOR_IDENTIFIER")
        or platform.processor()
        or platform.machine()
        or "CPU"
    )


def hardware_info(*, refresh: bool = False) -> dict:
    """Detected GPUs, CPU and the matching local PyTorch install plan."""
    global _HARDWARE_CACHE
    if not refresh:
        with _HARDWARE_LOCK:
            if _HARDWARE_CACHE is not None:
                return copy.deepcopy(_HARDWARE_CACHE)

    controllers = video_controllers()
    nvidia = nvidia_gpus()
    plan = choose_plan(
        controllers,
        nvidia=bool(nvidia),
        override=os.environ.get("PIXELOPDF_VISION_TORCH", ""),
    )
    gpus: list[dict] = []
    seen: set[str] = set()

    def add_gpu(name: str, driver: str, vendor: str) -> None:
        label = str(name or "").strip()
        if not label or label.lower() in seen:
            return
        seen.add(label.lower())
        gpus.append({"name": label, "driver": str(driver or ""), "vendor": vendor})

    for gpu in nvidia:
        add_gpu(gpu.get("Name", ""), gpu.get("DriverVersion", ""), "NVIDIA")
    for controller in controllers:
        name = str(controller.get("Name") or "")
        lowered = name.lower()
        vendor = "other"
        if any(tag in lowered for tag in ("nvidia", "geforce", "rtx", "quadro", "tesla")):
            vendor = "NVIDIA"
        elif "intel" in lowered:
            vendor = "Intel"
        elif any(tag in lowered for tag in ("amd", "radeon")):
            vendor = "AMD"
        add_gpu(name, controller.get("DriverVersion", ""), vendor)

    info = {
        "plan": plan,
        "cpu": cpu_name(),
        "gpus": gpus,
        "controllers": controllers,
        "url": PYTORCH_SELECTOR_URL,
    }
    with _HARDWARE_LOCK:
        _HARDWARE_CACHE = copy.deepcopy(info)
    return info


def install_commands(plan: str, python: str = "python") -> dict[str, str]:
    """Exact pip commands for the detected wheel family and vision packages."""
    py = python or "python"
    if plan == "xpu":
        index = "https://download.pytorch.org/whl/xpu"
        pins = '"torch==2.16.0+xpu" "torchvision==0.29.2+xpu"'
        primary = f'"{py}" -m pip install --index-url {index} {pins}'
    elif plan == "cuda":
        index = "https://download.pytorch.org/whl/cu132"
        primary = (
            f'"{py}" -m pip install --index-url {index} '
            "--extra-index-url https://pypi.org/simple torch torchvision"
        )
    else:
        index = "https://download.pytorch.org/whl/cpu"
        primary = f'"{py}" -m pip install --index-url {index} torch torchvision'
    packages = (
        f'"{py}" -m pip install "sentence-transformers[image]>=6.0" '
        "peft accelerate"
    )
    return {
        "torch": primary,
        "packages": packages,
        "combined": f"{primary} && {packages}",
        "url": PYTORCH_SELECTOR_URL,
    }


def compatibility(
    hardware: dict | None,
    info: dict | None = None,
    *,
    python: str | None = None,
    plan: str | None = None,
) -> dict:
    """A note for the Settings page: what this machine needs and what is installed."""
    hardware = hardware or hardware_info()
    chip = plan or str(hardware.get("plan") or "cpu")
    chosen_python = python or (info or {}).get("python") or "python"
    commands = install_commands(chip, chosen_python)
    gpu_names = [gpu["name"] for gpu in hardware.get("gpus") or []]
    if chip == "xpu":
        target = "Intel GPU (XPU)"
    elif chip == "cuda":
        target = "NVIDIA GPU (CUDA)"
    else:
        target = "CPU"

    if info and info.get("ok"):
        devices = info.get("devices") or {}
        versions = info.get("versions") or {}
        torch_version = versions.get("torch") or info.get("torch") or "?"
        names = info.get("device_names") or {}
        if chip == "xpu" and not devices.get("xpu"):
            level = "warning"
            message = (
                f"An Intel GPU is present ({', '.join(gpu_names) or 'detected'}), but "
                f"PyTorch {torch_version} in {chosen_python} reports no usable XPU. "
                "If this is a CPU/CUDA wheel, install the XPU build."
            )
        elif chip == "cuda" and not devices.get("cuda"):
            level = "warning"
            message = (
                f"An NVIDIA GPU is present ({', '.join(gpu_names) or 'detected'}), but "
                f"PyTorch {torch_version} in {chosen_python} reports no usable CUDA. "
                "If this is a CPU/XPU wheel, install the CUDA build."
            )
        else:
            level = "ok"
            active = "xpu" if devices.get("xpu") else "cuda" if devices.get("cuda") else "cpu"
            active_names = names.get(active) or []
            where = f" on {', '.join(active_names)}" if active_names else ""
            message = (
                f"PyTorch {torch_version} is ready in {chosen_python} "
                f"(device {active}, {info.get('recommended_dtype') or 'auto'}{where})."
            )
    elif info is not None:
        level = "unavailable"
        missing = ", ".join(info.get("missing") or REQUIRED_MODULES)
        listed = ", ".join(gpu_names[:2])
        message = (
            f"{chosen_python} is not ready for page images (missing: {missing}). "
            f"This machine is detected as {target}" + (f" ({listed})" if listed else "")
            + ". Install the matching PyTorch build and the vision packages below."
        )
    else:
        level = "unavailable"
        listed = ", ".join(gpu_names[:2])
        message = (
            f"No usable vision Python was found. This machine is detected as {target}"
            + (f" ({listed})" if listed else "")
            + ". Choose an interpreter in Settings, or install the packages below "
            "into one."
        )
    return {
        "level": level,
        "message": message,
        "plan": chip,
        "target": target,
        "url": PYTORCH_SELECTOR_URL,
        "torch_command": commands["torch"],
        "packages_command": commands["packages"],
        "python": chosen_python,
    }


def unavailable_message(
    attempts: list[dict] | None,
    *,
    configured: str = "",
    hardware: dict | None = None,
) -> str:
    """Actionable error text when no interpreter can run the page-image encoder."""
    details: list[str] = []
    for attempt in attempts or []:
        path = attempt.get("python") or "python"
        if attempt.get("ok"):
            continue
        missing = ", ".join(attempt.get("missing") or [])
        reason = attempt.get("error") or (
            f"missing: {missing}" if missing else "not usable"
        )
        details.append(f"{path}: {reason}")
    if configured and not details:
        details.append(f"{configured}: not usable")
    detail_text = "; ".join(details[:3]) if details else "no candidate interpreter"
    hardware = hardware or hardware_info()
    note = compatibility(hardware, None)
    return (
        "page-image retrieval needs PyTorch and sentence-transformers[image] in "
        f"a Python interpreter ({detail_text}). Open Settings -> Page-image "
        "retrieval, choose the PyTorch build matching this machine "
        f"({note['target']}) and install into that interpreter: "
        f"{note['torch_command']} && {note['packages_command']}. "
        f"PyTorch selector: {PYTORCH_SELECTOR_URL}. Then choose that interpreter "
        "in Settings -> Page-image retrieval."
    )


# -- page-image index status -------------------------------------------------


def index_status(model: str) -> dict:
    """Summarise ``index/visual`` without touching torch or loading vectors."""
    root = paths.visual_dir()
    documents: list[dict] = []
    if root.is_dir():
        for folder in sorted(path for path in root.iterdir() if path.is_dir()):
            meta_file = folder / "meta.json"
            if not meta_file.is_file():
                continue
            try:
                meta = json.loads(meta_file.read_text(encoding="utf-8"))
            except (OSError, UnicodeDecodeError, json.JSONDecodeError):
                continue
            pages = sum(1 for path in folder.glob("p*.npy") if path.is_file())
            if not pages:
                continue
            documents.append(
                {
                    "doc_id": meta.get("doc_id") or folder.name,
                    "model": meta.get("model") or "",
                    "pages": pages,
                }
            )
    models = sorted({doc["model"] for doc in documents if doc["model"]})
    pages_total = sum(doc["pages"] for doc in documents)
    present = bool(documents)
    matches = present and models == [model]
    if not present:
        detail = "No page-image index is built yet."
    elif not matches:
        built = ", ".join(repr(name) for name in models) or "an unknown model"
        detail = (
            f"The page-image index was built with {built}, but the selected image "
            f"model is {model!r}; rebuild it before searching page images."
        )
    else:
        detail = (
            f"{len(documents)} document(s), {pages_total} page(s) built with {model}."
        )
    return {
        "present": present,
        "documents": documents,
        "pages": pages_total,
        "models": models,
        "model": model,
        "matches_model": matches,
        "needs_rebuild": present and not matches,
        "detail": detail,
    }
