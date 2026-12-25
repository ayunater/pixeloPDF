"""One rotating log file for the window, the API and background threads.

The packaged app is built with ``console=False``, so an exception that reaches
the top level leaves no trace on screen and no file behind. This module is the
one place that fixes that: call ``setup()`` once from ``desktop.main`` or
``server.main`` and every ``logging`` record lands in
``%LOCALAPPDATA%\\pixelopdf\\logs\\app.log``.

The file is capped at 1 MB with three backups. It is deliberately small: a log
that grows without bound is another way to fill a student laptop's disk.

Nothing here is imported by the retrieval pipeline, so the CLI and the tests do
not create log files unless they explicitly ask for them.
"""

from __future__ import annotations

import logging
import os
import subprocess
import sys
import threading
from logging.handlers import RotatingFileHandler
from pathlib import Path

from src import paths

LOG_NAME = "app.log"
MAX_BYTES = 1_000_000
BACKUPS = 3
_configured = False


def log_file() -> Path:
    return paths.logs_dir() / LOG_NAME


def setup(level: int = logging.INFO) -> Path:
    """Attach the rotating file handler and record uncaught exceptions.

    Safe to call twice; only the first call adds handlers.
    """
    global _configured
    target = paths.ensure(paths.logs_dir()) / LOG_NAME
    if _configured:
        return target

    formatter = logging.Formatter(
        "%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    file_handler = RotatingFileHandler(
        target, maxBytes=MAX_BYTES, backupCount=BACKUPS, encoding="utf-8"
    )
    file_handler.setFormatter(formatter)

    root = logging.getLogger()
    root.setLevel(level)
    root.addHandler(file_handler)

    # A source checkout also prints to the terminal; the packaged app has none.
    if not paths.is_frozen() and sys.stderr is not None:
        console = logging.StreamHandler()
        console.setFormatter(formatter)
        root.addHandler(console)

    def on_error(exc_type, exc_value, exc_tb) -> None:
        logging.getLogger("uncaught").critical(
            "the app stopped on an uncaught exception",
            exc_info=(exc_type, exc_value, exc_tb),
        )

    def on_thread_error(args) -> None:
        logging.getLogger("threading").critical(
            "thread %s failed", getattr(args.thread, "name", "?"),
            exc_info=(args.exc_type, args.exc_value, args.exc_traceback),
        )

    sys.excepthook = on_error
    threading.excepthook = on_thread_error
    _configured = True
    return target


def open_folder() -> str:
    """Open the log folder in the file manager; return its path.

    Only the app's own folder is ever opened, and the endpoint that calls this
    requires the API token.
    """
    folder = paths.ensure(paths.logs_dir())
    try:
        if sys.platform == "win32":
            os.startfile(folder)  # type: ignore[attr-defined]
        elif sys.platform == "darwin":
            subprocess.Popen(["open", str(folder)])
        else:
            subprocess.Popen(["xdg-open", str(folder)])
    except OSError:
        # A headless session or a missing file manager must not fail the request;
        # the UI still shows the folder so the user can open it by hand.
        pass
    return str(folder)
