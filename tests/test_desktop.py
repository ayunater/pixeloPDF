"""Desktop launch: WebView2 keeps its profile so History survives restart."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from src import desktop, paths


class DesktopTest(unittest.TestCase):
    def test_webview_gets_a_persistent_storage_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dist = root / "dist"
            dist.mkdir()
            (dist / "index.html").write_text("<html><head></head></html>", encoding="utf-8")
            home = root / "home"
            fake_webview = SimpleNamespace(
                create_window=mock.Mock(), start=mock.Mock()
            )
            with mock.patch.dict(
                os.environ, {paths.HOME_ENV: str(home)}, clear=True
            ), mock.patch.dict(sys.modules, {"webview": fake_webview}), mock.patch(
                "src.desktop.paths.web_dist", return_value=dist
            ), mock.patch("src.desktop.healthy", return_value=True), mock.patch(
                "src.desktop.logs.setup", return_value=root / "app.log"
            ):
                code = desktop.main([])

            self.assertEqual(code, 0)
            fake_webview.create_window.assert_called_once()
            self.assertIs(
                fake_webview.create_window.call_args.kwargs.get("text_select"), True
            )
            expected = home / "webview"
            self.assertTrue(expected.is_dir())
            fake_webview.start.assert_called_once_with(
                private_mode=False, storage_path=str(expected)
            )


if __name__ == "__main__":
    unittest.main()
