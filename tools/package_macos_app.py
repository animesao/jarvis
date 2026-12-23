#!/usr/bin/env python3
"""Wrap the frozen macOS ``JARVIS.app`` bundle as a distributable zip.

The zip is the portable macOS distribution format used here: it is not
signed or notarized (that requires an Apple Developer ID and notarization
credentials, which this repository does not hold), so the release notes
must say so. The bundle is expected at ``dist/JARVIS.app`` with the
executable at ``Contents/MacOS/JARVIS``.
"""
from __future__ import annotations

import argparse
import hashlib
import platform
import re
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
_VERSION_RE = re.compile(r"^(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)$")
_ARCHITECTURES = {
    "arm64": "arm64",
    "aarch64": "arm64",
    "amd64": "x64",
    "x86_64": "x64",
    "x64": "x64",
}


def _architecture(machine: str | None = None) -> str:
    normalized = (machine if machine is not None else platform.machine()).lower()
    try:
        return _ARCHITECTURES[normalized]
    except KeyError as error:
        raise RuntimeError(f"Unsupported macOS architecture: {normalized}") from error


def build_package(
    version: str,
    bundle: Path,
    output_dir: Path,
    *,
    machine: str | None = None,
) -> Path:
    if not _VERSION_RE.fullmatch(version):
        raise ValueError(f"Invalid release version: {version!r}")
    executable = bundle / "Contents" / "MacOS" / "JARVIS"
    if not bundle.is_dir() or bundle.name != "JARVIS.app" or not executable.is_file():
        raise FileNotFoundError(f"Frozen macOS application bundle not found: {bundle}")

    architecture = _architecture(machine)
    package_name = f"JARVIS-{version}-macos-{architecture}.zip"
    output_dir.mkdir(parents=True, exist_ok=True)
    package_path = output_dir / package_name

    with zipfile.ZipFile(package_path, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(bundle.rglob("*")):
            if path.is_file() and not path.is_symlink():
                archive.write(path, path.relative_to(bundle.parent))
    if package_path.stat().st_size <= 0:
        raise RuntimeError(f"Created an empty macOS package: {package_path}")
    with zipfile.ZipFile(package_path) as archive:
        if f"JARVIS.app/Contents/MacOS/JARVIS" not in archive.namelist():
            raise RuntimeError("Created macOS package is missing the application executable")
    return package_path


def write_checksum(package_path: Path) -> Path:
    digest = hashlib.sha256(package_path.read_bytes()).hexdigest()
    checksum_path = package_path.with_suffix(package_path.suffix + ".sha256")
    checksum_path.write_text(f"{digest}  {package_path.name}\n", encoding="ascii")
    return checksum_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", required=True, help="release version, e.g. 0.1.0")
    parser.add_argument("--bundle", type=Path, default=ROOT / "dist" / "JARVIS.app")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "release")
    args = parser.parse_args(argv)
    package = build_package(args.version, args.bundle, args.output_dir)
    write_checksum(package)
    print(f"macOS package ready: {package}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
