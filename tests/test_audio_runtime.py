from __future__ import annotations

import os
import tempfile
import unittest
from unittest.mock import patch

from desktop import platform_audio


class AudioRuntimeTests(unittest.TestCase):
    def test_frozen_windows_app_adds_bundled_portaudio_to_dll_search_path(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            with (
                patch.object(platform_audio.os, "name", "nt"),
                patch.object(platform_audio.sys, "frozen", True, create=True),
                patch.object(platform_audio.sys, "_MEIPASS", directory, create=True),
                patch.object(platform_audio, "_portaudio_dll_dir", None),
                patch.object(platform_audio.os, "add_dll_directory", return_value=object(), create=True)
                as add_directory,
                patch.dict(os.environ, {"PATH": "existing-path"}),
            ):
                platform_audio.prepare_portaudio_search_path()
                self.assertEqual(
                    os.environ["PATH"], f"{directory}{os.pathsep}existing-path"
                )
                add_directory.assert_called_once_with(directory)

    def test_source_mode_does_not_change_dll_search_path(self) -> None:
        with (
            patch.object(platform_audio.os, "name", "nt"),
            patch.object(platform_audio.sys, "frozen", False, create=True),
            patch.dict(os.environ, {"PATH": "unchanged"}),
            patch.object(platform_audio.os, "add_dll_directory", create=True) as add_directory,
        ):
            platform_audio.prepare_portaudio_search_path()
            self.assertEqual(os.environ["PATH"], "unchanged")
            add_directory.assert_not_called()


if __name__ == "__main__":
    unittest.main()
