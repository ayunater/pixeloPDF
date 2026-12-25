"""One owner for settings.json, and it must never crash the app on bad input."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from src import paths, settings


class SettingsTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.home = Path(self._tmp.name)

        # clear=True also removes a real PIXELOPDF_* value from the developer's
        # shell, so a test never passes because of something outside it.
        patcher = mock.patch.dict(
            os.environ, {paths.HOME_ENV: str(self.home)}, clear=True
        )
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_defaults_apply_when_no_file_exists(self) -> None:
        self.assertEqual(settings.get("embed_model"), "text-embedding-nomic-embed-text-v1.5")
        self.assertEqual(settings.get("base_url"), "http://127.0.0.1:1234/v1")
        self.assertEqual(settings.get("top_k"), 5)
        self.assertEqual(settings.get("answer_model"), "qwen3.5-4b")

    def test_save_round_trips_and_leaves_no_temp_file(self) -> None:
        settings.save({"answer_model": "qwen3-vl:4b", "top_k": 3})
        self.assertEqual(settings.get("answer_model"), "qwen3-vl:4b")
        self.assertEqual(settings.get("top_k"), 3)
        self.assertTrue(paths.settings_file().is_file())
        self.assertEqual(list(self.home.glob("*.tmp")), [])

    def test_environment_overrides_the_file(self) -> None:
        settings.save({"top_k": 3})
        with mock.patch.dict(os.environ, {"PIXELOPDF_TOP_K": "9"}, clear=False):
            self.assertEqual(settings.get("top_k"), 9)

    def test_a_typo_in_an_environment_variable_is_ignored(self) -> None:
        with mock.patch.dict(os.environ, {"PIXELOPDF_TOP_K": "many"}, clear=False):
            self.assertEqual(settings.get("top_k"), 5)

    def test_corrupt_file_is_quarantined_and_defaults_used(self) -> None:
        paths.ensure(self.home)
        paths.settings_file().write_text("{not json", encoding="utf-8")

        self.assertEqual(settings.get("top_k"), 5)
        self.assertFalse(paths.settings_file().exists())
        self.assertTrue((self.home / "settings.json.bad").exists())

    def test_unknown_keys_survive_a_save(self) -> None:
        paths.ensure(self.home)
        paths.settings_file().write_text('{"ui_font_size": 14}', encoding="utf-8")

        settings.save({"top_k": 4})

        stored = json.loads(paths.settings_file().read_text(encoding="utf-8"))
        self.assertEqual(stored["ui_font_size"], 14)
        self.assertEqual(stored["top_k"], 4)

    def test_get_unknown_key(self) -> None:
        self.assertEqual(settings.get("does_not_exist", "fallback"), "fallback")
        with self.assertRaises(KeyError):
            settings.get("does_not_exist")


if __name__ == "__main__":
    unittest.main()
