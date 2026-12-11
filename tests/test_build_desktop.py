from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from tools.build_desktop import _patch_portaudio_cmake_minimum


class PortAudioCMakeTests(unittest.TestCase):
    def test_updates_pinned_cmake_minimum_version(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            cmake_lists = Path(directory) / "CMakeLists.txt"
            cmake_lists.write_text(
                "CMAKE_MINIMUM_REQUIRED(VERSION 2.8)\nproject(portaudio)\n",
                encoding="utf-8",
            )

            _patch_portaudio_cmake_minimum(cmake_lists)

            self.assertEqual(
                cmake_lists.read_text(encoding="utf-8"),
                "CMAKE_MINIMUM_REQUIRED(VERSION 3.20)\nproject(portaudio)\n",
            )

    def test_rejects_unexpected_pinned_cmake_minimum(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            cmake_lists = Path(directory) / "CMakeLists.txt"
            cmake_lists.write_text(
                "CMAKE_MINIMUM_REQUIRED(VERSION 3.5)\nproject(portaudio)\n",
                encoding="utf-8",
            )

            with self.assertRaisesRegex(ValueError, "changed unexpectedly"):
                _patch_portaudio_cmake_minimum(cmake_lists)


if __name__ == "__main__":
    unittest.main()
