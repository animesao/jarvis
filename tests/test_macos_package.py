from __future__ import annotations

import hashlib
import tempfile
import unittest
import zipfile
from pathlib import Path

from tools.package_macos_app import _architecture, build_package, write_checksum


def _make_app(root: Path) -> Path:
    app = root / "JARVIS.app"
    executable = app / "Contents" / "MacOS" / "JARVIS"
    executable.parent.mkdir(parents=True)
    executable.write_bytes(b"fixture-executable")
    info = app / "Contents" / "Info.plist"
    info.write_text("<plist/>", encoding="utf-8")
    return app


class MacOSPackageTests(unittest.TestCase):
    def test_invalid_version_and_missing_bundle_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaisesRegex(ValueError, "Invalid release version"):
                build_package("v1.2.3", root / "missing", root / "out")
            with self.assertRaisesRegex(FileNotFoundError, "bundle not found"):
                build_package("1.2.3", root / "missing", root / "out")

    def test_builds_zip_with_expected_name_and_contents(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            package = build_package("1.2.3", _make_app(root), root / "out", machine="arm64")
            self.assertEqual(package.name, "JARVIS-1.2.3-macos-arm64.zip")
            with zipfile.ZipFile(package) as archive:
                names = archive.namelist()
            self.assertIn("JARVIS.app/Contents/MacOS/JARVIS", names)
            self.assertIn("JARVIS.app/Contents/Info.plist", names)

    def test_architecture_names(self) -> None:
        self.assertEqual(_architecture("arm64"), "arm64")
        self.assertEqual(_architecture("aarch64"), "arm64")
        self.assertEqual(_architecture("x86_64"), "x64")
        with self.assertRaises(RuntimeError):
            _architecture("riscv64")

    def test_checksum_file_matches_package(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            package = build_package("1.2.3", _make_app(root), root / "out", machine="x86_64")
            checksum = write_checksum(package)
            self.assertEqual(checksum.name, "JARVIS-1.2.3-macos-x64.zip.sha256")
            expected = hashlib.sha256(package.read_bytes()).hexdigest()
            self.assertEqual(checksum.read_text(encoding="ascii"), f"{expected}  {package.name}\n")


if __name__ == "__main__":
    unittest.main()
