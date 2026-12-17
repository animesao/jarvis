#!/usr/bin/env python3
"""Wrap the frozen Linux bundle as an installable x86-64 Debian package."""
from __future__ import annotations

import argparse
import platform
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
_VERSION_RE = re.compile(r"^(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)$")


def _architecture() -> str:
    machine = platform.machine().lower()
    if machine not in {"amd64", "x86_64", "x64"}:
        raise RuntimeError(f"Unsupported Linux architecture: {machine}")
    return "amd64"


def build_package(version: str, bundle: Path, output_dir: Path) -> Path:
    if not _VERSION_RE.fullmatch(version):
        raise ValueError(f"Invalid release version: {version!r}")
    if not bundle.is_dir() or not (bundle / "JARVIS").is_file():
        raise FileNotFoundError(f"Frozen application bundle not found: {bundle}")
    dpkg_deb = shutil.which("dpkg-deb")
    if dpkg_deb is None:
        raise RuntimeError("dpkg-deb is required to create the Linux installer")

    architecture = _architecture()
    output_dir.mkdir(parents=True, exist_ok=True)
    package_path = output_dir / f"JARVIS-{version}-linux-x64.deb"

    with tempfile.TemporaryDirectory(prefix="jarvis-deb-") as temporary:
        staging = Path(temporary)
        staging.chmod(0o755)
        control_dir = staging / "DEBIAN"
        install_dir = staging / "opt" / "jarvis"
        binary_dir = staging / "usr" / "bin"
        desktop_dir = staging / "usr" / "share" / "applications"
        control_dir.mkdir(parents=True)
        binary_dir.mkdir(parents=True)
        desktop_dir.mkdir(parents=True)
        shutil.copytree(bundle, install_dir, symlinks=True)

        control = (
            "Package: jarvis\n"
            f"Version: {version}\n"
            f"Architecture: {architecture}\n"
            "Section: utils\n"
            "Priority: optional\n"
            "Maintainer: J.A.R.V.I.S. Project\n"
            "Depends: libc6 (>= 2.35), libportaudio2, libstdc++6\n"
            "Description: Local J.A.R.V.I.S. voice assistant\n"
            " Desktop voice assistant with bundled offline speech recognition and synthesis.\n"
        )
        (control_dir / "control").write_text(control, encoding="utf-8")

        launcher = binary_dir / "jarvis"
        launcher.write_text("#!/bin/sh\nexec /opt/jarvis/JARVIS \"$@\"\n", encoding="utf-8")
        launcher.chmod(0o755)
        desktop_entry = desktop_dir / "jarvis.desktop"
        desktop_entry.write_text(
            "[Desktop Entry]\n"
            "Type=Application\n"
            "Version=1.0\n"
            "Name=J.A.R.V.I.S.\n"
            "Comment=Local voice assistant\n"
            "Exec=/usr/bin/jarvis\n"
            "Terminal=false\n"
            "Categories=Utility;\n",
            encoding="utf-8",
        )

        subprocess.run(
            [dpkg_deb, "--build", "--root-owner-group", str(staging), str(package_path)],
            check=True,
        )
    return package_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", required=True, help="release version without the v prefix")
    parser.add_argument("--bundle", type=Path, default=ROOT / "dist" / "JARVIS")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "release")
    args = parser.parse_args()
    try:
        package = build_package(args.version, args.bundle.resolve(), args.output_dir.resolve())
    except (FileNotFoundError, RuntimeError, ValueError, subprocess.CalledProcessError) as error:
        print(f"Could not build Linux installer: {error}", file=sys.stderr)
        return 1
    print(package)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
