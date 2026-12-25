"""Open the desktop window: a local server plus Edge WebView2 through pywebview.

    python -m src.desktop
    python -m src.desktop --dev      # window on the Vite dev server (:5173)
    python -m src.desktop --port 8765

The window is a browser view over ``127.0.0.1``. Python still owns retrieval,
LM Studio and page rendering; the React build only calls the loopback API, so
there is no second pipeline and no Node runtime in the packaged app.

Why a local server and not ``file://``: the build loads ES modules, which
browsers block on ``file://``. The port is fixed for the installed app because
the browser stores the conversation session per origin.
"""

from __future__ import annotations

import argparse
import json
import logging
import secrets
import sys
import threading
import urllib.error
import urllib.request

from src import logs, paths
from src.server import SERVER_VERSION, serve

APP_PORT = 48732
DEV_PORT = 8765
DEV_URL = "http://127.0.0.1:5173/"

log = logging.getLogger(__name__)


def healthy(port: int, timeout: float = 0.7) -> bool:
    """Is a pixelopdf API already listening on this port?"""
    try:
        url = f"http://127.0.0.1:{port}/api/health"
        with urllib.request.urlopen(url, timeout=timeout) as response:
            if response.status != 200:
                return False
            payload = json.loads(response.read() or b"{}")
            return (
                payload.get("app") == "pixelopdf"
                and isinstance(payload.get("version"), str)
            )
    except (OSError, ValueError, urllib.error.URLError):
        return False


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Open the pixelopdf window.")
    parser.add_argument(
        "--port",
        type=int,
        default=APP_PORT,
        help=f"loopback API port for this window (default {APP_PORT})",
    )
    parser.add_argument(
        "--dev",
        action="store_true",
        help="open the Vite dev server on :5173; start `python -m src.server --no-static` first",
    )
    args = parser.parse_args(argv)

    log_path = logs.setup()
    log.info(
        "pixeloPDF %s starting; home %s; log %s",
        SERVER_VERSION,
        paths.data_dir(),
        log_path,
    )

    server = None
    if args.dev:
        if not healthy(DEV_PORT):
            print(
                "The API is not running on 8765. Start `python -m src.server --no-static` "
                "and `npm run dev` in web/, then retry.",
                file=sys.stderr,
            )
            return 2
        url = DEV_URL
    else:
        dist = paths.web_dist()
        if not (dist / "index.html").is_file():
            print(
                "web/dist is missing. Run `npm install && npm run build` in web/ first.",
                file=sys.stderr,
            )
            return 2
        url = f"http://127.0.0.1:{args.port}/"
        if not healthy(args.port):
            server = serve(
                port=args.port,
                static_dir=dist,
                token=secrets.token_urlsafe(24),
            )
            threading.Thread(
                target=server.serve_forever, name="pixelopdf-api", daemon=True
            ).start()

    try:
        import webview
    except ImportError:
        print("pywebview is not installed; run `pip install pywebview`.", file=sys.stderr)
        if server is not None:
            server.server_close()
        return 2

    try:
        webview.create_window(
            "pixeloPDF",
            url,
            width=1280,
            height=840,
            min_size=(900, 620),
            # pywebview turns selection off by default, which made the install
            # and rebuild commands impossible to copy out of Settings.
            text_select=True,
        )
        # pywebview defaults to a throwaway WebView2 profile, so localStorage
        # (the saved conversation history) vanished at every launch. Keep the
        # profile under the per-user app-data folder instead.
        storage = paths.ensure(paths.data_dir() / "webview")
        webview.start(private_mode=False, storage_path=str(storage))
    finally:
        if server is not None:
            server.shutdown()
            server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
