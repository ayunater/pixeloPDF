"""Settings must not be written next to the executable: that folder is read-only
after installation. These tests pin the location rules before the UI depends on them."""

from __future__ import annotations

import os
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from src import paths


class PathsTest(unittest.TestCase):
    def test_home_override_wins(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.dict(os.environ, {paths.HOME_ENV: tmp}, clear=True):
                self.assertEqual(paths.data_dir(), Path(tmp))
                self.assertEqual(paths.settings_file(), Path(tmp) / "settings.json")

    def test_windows_uses_local_appdata(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.dict(os.environ, {"LOCALAPPDATA": tmp}, clear=True):
                with mock.patch.object(sys, "platform", "win32"):
                    self.assertEqual(paths.data_dir(), Path(tmp) / "pixelopdf")

    def test_linux_uses_xdg_data_home(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.dict(os.environ, {"XDG_DATA_HOME": tmp}, clear=True):
                with mock.patch.object(sys, "platform", "linux"):
                    self.assertEqual(paths.data_dir(), Path(tmp) / "pixelopdf")

    def test_index_lives_inside_the_project(self) -> None:
        self.assertEqual(paths.chunks_dir(), paths.index_dir() / "chunks")
        self.assertTrue((paths.project_root() / "src" / "loader.py").is_file())
        self.assertTrue(
            paths.sources_file().is_file(), "the corpus manifest should ship with the code"
        )

    def test_frozen_index_is_seeded_once_from_the_bundle(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bundle = Path(tmp) / "bundle"
            seed = bundle / "index" / "vectors"
            seed.mkdir(parents=True)
            (seed / "abc.npz").write_bytes(b"seed")
            seed_visual = bundle / "index" / "visual" / "keep"
            seed_visual.mkdir(parents=True)
            (seed_visual / "meta.json").write_text("{}", encoding="utf-8")
            home = Path(tmp) / "home"

            with mock.patch.dict(os.environ, {paths.HOME_ENV: str(home)}, clear=True):
                with mock.patch.object(paths, "is_frozen", return_value=True):
                    with mock.patch.object(paths, "resource_root", return_value=bundle):
                        index = paths.index_dir()
                        self.assertEqual(index, home / "index")
                        self.assertEqual(
                            (index / "vectors" / "abc.npz").read_bytes(), b"seed"
                        )
                        self.assertEqual(
                            (index / "visual" / "keep" / "meta.json").read_text(
                                encoding="utf-8"
                            ),
                            "{}",
                        )

                        # A user import must survive the next launch, so a
                        # non-empty index is never reseeded.
                        (index / "vectors" / "abc.npz").write_bytes(b"edited")
                        (index / "vectors" / "mine.npz").write_bytes(b"mine")
                        again = paths.index_dir()
                        self.assertEqual(
                            (again / "vectors" / "abc.npz").read_bytes(), b"edited"
                        )
                        self.assertTrue((again / "vectors" / "mine.npz").is_file())

    def test_concurrent_first_seed_runs_copytree_once(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bundle = Path(tmp) / "bundle"
            seed = bundle / "index" / "vectors"
            seed.mkdir(parents=True)
            for index in range(5):
                (seed / f"{index}.npz").write_bytes(b"seed" * 100)
            target = Path(tmp) / "home" / "index"

            real_copytree = paths.shutil.copytree
            entered = threading.Event()
            release = threading.Event()
            state = {"active": 0, "max": 0, "calls": 0}
            guard = threading.Lock()

            def slow_copytree(src, dst, *args, **kwargs):
                # Python 3.14's shutil.copytree calls back into the public
                # ``copytree`` name for each subdirectory; count only the
                # app's top-level seed copy.
                if Path(src) != seed:
                    return real_copytree(src, dst, *args, **kwargs)
                with guard:
                    state["active"] += 1
                    state["calls"] += 1
                    state["max"] = max(state["max"], state["active"])
                entered.set()
                release.wait(2)
                try:
                    return real_copytree(src, dst, *args, **kwargs)
                finally:
                    with guard:
                        state["active"] -= 1

            errors: list[BaseException] = []

            def worker() -> None:
                try:
                    paths._seed_index(target)
                except BaseException as exc:  # pragma: no cover - failure path
                    errors.append(exc)

            with mock.patch.object(paths, "resource_root", return_value=bundle), \
                 mock.patch.object(paths.shutil, "copytree", side_effect=slow_copytree):
                first = threading.Thread(target=worker)
                first.start()
                self.assertTrue(entered.wait(2), "first seed never copied")
                second = threading.Thread(target=worker)
                second.start()
                # An unlocked implementation lets the second thread enter
                # copytree too; the lock keeps it waiting for the first copy.
                time.sleep(0.15)
                release.set()
                first.join(3)
                second.join(3)

            self.assertEqual(errors, [])
            self.assertEqual(state["calls"], 1)
            self.assertEqual(state["max"], 1)
            self.assertEqual(
                (target / "vectors" / "0.npz").read_bytes(), b"seed" * 100
            )

    def test_vision_home_is_the_bundled_cache_when_present(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with mock.patch.object(paths, "resource_root", return_value=root):
                self.assertIsNone(paths.vision_home())
                (root / "vision" / "hf_home").mkdir(parents=True)
                self.assertEqual(paths.vision_home(), root / "vision" / "hf_home")

    def test_installed_commands_use_the_path_entry_or_the_quoted_launcher(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            app = Path(tmp) / "pixelopdf"
            (app / "bin").mkdir(parents=True)
            exe = app / "pixeloPDF-cli.exe"
            exe.write_bytes(b"")
            launcher = app / "bin" / "pixeloPDF.cmd"
            launcher.write_text("@echo off\n", encoding="utf-8")
            # Compare resolved paths: CI temp folders can carry an 8.3 short
            # name, and cli_launcher() resolves sys.executable.
            launcher = launcher.resolve()
            with (
                mock.patch.object(paths, "is_frozen", return_value=True),
                mock.patch.object(sys, "executable", str(exe)),
                mock.patch.object(sys, "_MEIPASS", str(app / "_internal"), create=True),
            ):
                with mock.patch.object(paths.shutil, "which", return_value=None):
                    commands = paths.rebuild_commands()
                    self.assertEqual(
                        commands["text"], f'"{launcher}" rebuild-text --force'
                    )
                    self.assertEqual(
                        commands["visual"], f'"{launcher}" rebuild-visual --force'
                    )
                # A stale launcher in {app} (the bin folder is what PATH
                # carries) is ignored.
                (app / "pixeloPDF.cmd").write_text("@echo off\n", encoding="utf-8")
                self.assertEqual(paths.cli_launcher(), launcher)
                # A terminal opened before PATH changed still works: the
                # launcher is quoted with its full path.
                with mock.patch.object(
                    paths.shutil,
                    "which",
                    return_value=str(Path(tmp) / "other" / "pixeloPDF.cmd"),
                ):
                    self.assertEqual(paths.cli_prefix(), f'"{launcher}"')
                # Once the installer's PATH entry resolves to this install, the
                # copyable command is the short `pixeloPDF ...` form.
                with mock.patch.object(
                    paths.shutil, "which", return_value=str(launcher)
                ):
                    self.assertEqual(paths.cli_prefix(), "pixeloPDF")
                    self.assertEqual(
                        paths.rebuild_commands()["text"],
                        "pixeloPDF rebuild-text --force",
                    )

    def test_raw_pyinstaller_output_finds_the_launcher_under_internal(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            app = Path(tmp) / "pixeloPDF"
            internal = app / "_internal"
            internal.mkdir(parents=True)
            exe = app / "pixeloPDF-cli.exe"
            exe.write_bytes(b"")
            launcher = internal / "pixeloPDF.cmd"
            launcher.write_text("@echo off\n", encoding="utf-8")
            with (
                mock.patch.object(paths, "is_frozen", return_value=True),
                mock.patch.object(sys, "executable", str(exe)),
                mock.patch.object(sys, "_MEIPASS", str(internal), create=True),
                mock.patch.object(paths.shutil, "which", return_value=None),
            ):
                self.assertEqual(paths.cli_launcher(), launcher)
                self.assertEqual(
                    paths.rebuild_commands()["text"],
                    f'"{launcher}" rebuild-text --force',
                )

    def test_web_dist_ships_with_the_assets(self) -> None:
        self.assertEqual(
            paths.web_dist(), paths.resource_root() / "web" / "dist"
        )

    def test_ensure_creates_nested_folders(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "one" / "two"
            self.assertEqual(paths.ensure(target), target)
            self.assertTrue(target.is_dir())


if __name__ == "__main__":
    unittest.main()
