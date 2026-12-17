from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from tools.package_linux_deb import build_package


class LinuxPackageTests(unittest.TestCase):
    def test_invalid_version_and_missing_bundle_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaisesRegex(ValueError, "Invalid release version"):
                build_package("v1.2.3", root / "missing", root / "out")
            with self.assertRaisesRegex(FileNotFoundError, "bundle not found"):
                build_package("1.2.3", root / "missing", root / "out")

    @unittest.skipUnless(
        sys.platform.startswith("linux") and shutil.which("dpkg-deb"),
        "dpkg-deb is available only on Linux packaging hosts",
    )
    def test_builds_installable_deb_with_expected_metadata_and_launcher(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            bundle = root / "bundle"
            bundle.mkdir()
            executable = bundle / "JARVIS"
            executable.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            executable.chmod(0o755)

            package = build_package("1.2.3", bundle, root / "out")

            metadata = subprocess.check_output(
                ["dpkg-deb", "-f", str(package)], text=True
            )
            contents = subprocess.check_output(
                ["dpkg-deb", "-c", str(package)], text=True
            )
            self.assertIn("Package: jarvis", metadata)
            self.assertIn("Version: 1.2.3", metadata)
            self.assertIn("Architecture: amd64", metadata)
            self.assertIn("Depends: libc6 (>= 2.35), libportaudio2, libstdc++6", metadata)
            self.assertIn("./opt/jarvis/JARVIS", contents)
            self.assertIn("./usr/bin/jarvis", contents)
            self.assertIn("./usr/share/applications/jarvis.desktop", contents)
            self.assertIn("drwxr-xr-x root/root", contents.splitlines()[0])


if __name__ == "__main__":
    unittest.main()
