"""Where the app reads and writes.

Two locations, for two different reasons:

* **User data** (settings) goes to the per-user app-data folder. An installed app
  lives under ``C:\\Program Files``, which a normal user cannot write to, so a
  settings file saved next to the executable silently fails to persist. Readora
  hit exactly this and fixed it with ``AppPaths``; this is the same idea.
* **The index** stays inside the project. It is tens of megabytes and it has to
  travel to the demo laptop, so it is copied with the folder rather than looked
  up per user.

``PIXELOPDF_HOME`` overrides the user-data folder, which is how tests run
without touching the real settings, and how a USB-stick demo can keep its own.

Everything resolves on call, not at import, so changing the environment in a
test (or before the UI starts) is enough.
"""

from __future__ import annotations

import os
import shutil
import sys
import threading
from pathlib import Path

APP_NAME = "pixelopdf"
HOME_ENV = "PIXELOPDF_HOME"
_SEED_LOCK = threading.Lock()


def is_frozen() -> bool:
    """True inside a PyInstaller build, where the code lives in a temp folder."""
    return bool(getattr(sys, "frozen", False))


def project_root() -> Path:
    """The folder containing ``src/`` and ``data/`` in a source checkout."""
    return Path(__file__).resolve().parent.parent


def resource_root() -> Path:
    """Read-only files that ship with the app.

    In a source checkout that is the project folder. PyInstaller unpacks a
    one-file build (and the data of an onedir build) under ``sys._MEIPASS``,
    so that is where ``web/dist``, ``data/`` and the seed ``index/`` live.
    """
    base = getattr(sys, "_MEIPASS", None)
    return Path(base) if base else project_root()


def web_dist() -> Path:
    """The built React app served by ``src.server`` and opened by ``src.desktop``."""
    return resource_root() / "web" / "dist"


def data_file(name: str) -> Path:
    return resource_root() / "data" / name


def data_dir() -> Path:
    """Per-user folder for settings and other writable state.

    ``%LOCALAPPDATA%\\pixelopdf`` on Windows,
    ``~/Library/Application Support/pixelopdf`` on macOS,
    ``$XDG_DATA_HOME/pixelopdf`` (or ``~/.local/share``) elsewhere.
    """
    override = os.environ.get(HOME_ENV)
    if override:
        return Path(override).expanduser()

    if sys.platform == "win32":
        base = os.environ.get("LOCALAPPDATA")
        root = Path(base) if base else Path.home() / "AppData" / "Local"
        return root / APP_NAME
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / APP_NAME

    base = os.environ.get("XDG_DATA_HOME")
    root = Path(base) if base else Path.home() / ".local" / "share"
    return root / APP_NAME


def settings_file() -> Path:
    """The one file ``src.settings`` reads and writes."""
    return data_dir() / "settings.json"


def cli_launcher() -> Path:
    """The ``pixeloPDF.cmd`` shim: installed in ``bin``, or the project root.

    In an installed app only ``{app}\bin`` is on PATH, because a ``.cmd`` next
    to ``pixeloPDF.exe`` would never be reached: CMD resolves the bare name
    ``pixeloPDF`` to the windowed ``.exe`` first. The shim in ``bin`` finds
    ``pixeloPDF-cli.exe`` one folder up. A raw PyInstaller output folder keeps
    the shim under ``_internal`` (``_MEIPASS``), with the same parent lookup.
    """
    if is_frozen():
        exe_dir = Path(sys.executable).resolve().parent
        for base in (
            exe_dir / "bin",
            exe_dir,
            Path(getattr(sys, "_MEIPASS", exe_dir)),
        ):
            candidate = base / "pixeloPDF.cmd"
            if candidate.is_file():
                return candidate
        return exe_dir / "bin" / "pixeloPDF.cmd"
    return project_root() / "pixeloPDF.cmd"


def cli_prefix() -> str:
    """How shown commands should invoke the CLI from any working directory.

    Uses the bare ``pixeloPDF`` command when it is already on PATH; otherwise
    quotes the absolute launcher so the copied command works in any terminal,
    even one opened before the installer updated PATH.
    """
    launcher = cli_launcher()
    found = shutil.which("pixeloPDF.cmd") or shutil.which("pixeloPDF")
    if found and Path(found).is_file():
        try:
            if os.path.normcase(str(Path(found).resolve())) == os.path.normcase(
                str(launcher.resolve())
            ):
                return "pixeloPDF"
        except OSError:
            pass
    return f'"{launcher}"'


def rebuild_commands() -> dict[str, str]:
    prefix = cli_prefix()
    return {
        "text": f"{prefix} rebuild-text --force",
        "visual": f"{prefix} rebuild-visual --force",
        "all": f"{prefix} rebuild --force",
        "cache_info": f"{prefix} cache-info",
        "delete_cache": f"{prefix} delete-cache",
    }


def logs_dir() -> Path:
    """Rotating logs, so a packaged app that dies silently leaves evidence."""
    return data_dir() / "logs"


def index_dir() -> Path:
    """The writable index.

    A source checkout keeps it in the project. An installed app cannot write
    next to the executable, so it uses the per-user folder and seeds it from
    the copy bundled with the app the first time it is needed.
    """
    if not is_frozen():
        return project_root() / "index"

    target = data_dir() / "index"
    _seed_index(target)
    return target


def vision_cache_dir() -> Path:
    """The app-owned Hugging Face home for the page-image model.

    Weights downloaded by the installed app land in ``cache/huggingface`` under
    the per-user app folder (``hub/models--...`` inside it), so deleting the
    app folder or the cache from Settings removes them cleanly. A user who
    already has a cache elsewhere can point ``vision_cache`` at that folder in
    Settings instead; that path may be on any drive.
    """
    return data_dir() / "cache" / "huggingface"


def vision_home() -> Path | None:
    """An old install's bundled Hugging Face cache (``vision/hf_home``), if any.

    Older packages shipped ColSmol weights under ``vision/hf_home`` next to the
    executable. New packages do not. If such a bundle is present, keep reading
    it offline so an upgrade does not force a re-download.
    """
    candidate = resource_root() / "vision" / "hf_home"
    return candidate if candidate.is_dir() else None


def vision_worker() -> Path:
    """The standalone JSON-lines encoder script run by the user's interpreter.

    Bundled as data under ``_internal/src/vision_worker.py`` in the frozen app
    and read straight from ``src/`` in a source checkout; it uses only the
    standard library plus the user's own torch/sentence-transformers.
    """
    candidate = resource_root() / "src" / "vision_worker.py"
    if candidate.is_file():
        return candidate
    return project_root() / "src" / "vision_worker.py"


def _seed_index(target: Path) -> None:
    """Add any bundled index files missing from the user's writable index.

    The first launch copies the whole seed. After an upgrade the text vectors
    may already exist while the new bundle adds page-image vectors (or another
    bundled file); copying only missing paths upgrades the install without
    overwriting user uploads or edits to files already there.
    """
    seed = resource_root() / "index"
    if not seed.is_dir():
        return
    # The window fires several API requests at once on first launch. Without
    # this lock they all try to copy the seed at the same time and Windows
    # fails one of them with WinError 32 ("used by another process").
    #
    # Seed only when the writable index is first created. Re-copying missing
    # files on every call would make deleting the text or image index from
    # Settings impossible: the next read would resurrect the bundled copy.
    with _SEED_LOCK:
        if not target.exists():
            shutil.copytree(seed, target, dirs_exist_ok=True)


def chunks_dir() -> Path:
    """Saved chunk JSONL files, named by PDF hash."""
    return index_dir() / "chunks"


def vectors_dir() -> Path:
    """Saved embedding files, one ``.npz`` per chunk file."""
    return index_dir() / "vectors"


def pages_dir() -> Path:
    """Rendered page images (the page panel and the page-image retriever)."""
    return index_dir() / "pages"


def visual_dir() -> Path:
    """Page-image vectors, one folder per document (``src.visual``).

    Separate from ``vectors/`` because they are a different kind of vector -
    871 patch vectors per page, not one - and because the folder can be absent
    on an install that never built the image index.
    """
    return index_dir() / "visual"


def uploads_dir() -> Path:
    """PDFs added from the window.

    They live beside the index, not beside the source file they came from: an
    upload has no original path on this machine, and the renderer must still be
    able to open the page after a restart.
    """
    return index_dir() / "uploads"


def pdfs_dir() -> Path:
    """Local PDFs; git-ignored because they are large and mostly third-party."""
    return resource_root() / "data" / "pdfs"


def sources_file() -> Path:
    return resource_root() / "data" / "sources.json"


def ensure(directory: Path) -> Path:
    """Create a directory if needed and return it, so callers can chain."""
    directory.mkdir(parents=True, exist_ok=True)
    return directory
