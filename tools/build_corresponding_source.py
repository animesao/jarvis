#!/usr/bin/env python3
"""Create a source archive candidate for desktop release review."""
from __future__ import annotations

import hashlib
import importlib.metadata
import posixpath
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.parse
import urllib.request
from pathlib import Path, PurePosixPath
from typing import Iterable

from tools.prepare_distribution_licenses import prepare_distribution_licenses

ROOT = Path(__file__).resolve().parent.parent
PIPER_SDIST_SHA256 = "1934ffb206587cf19503dfb3f80d9ff6d85504bce28c452cbd7c04dceab15f6c"
SOURCE_DISTRIBUTIONS = {
    "piper_tts-1.9.0.tar.gz": {
        "requirement": "piper-tts==1.9.0",
        "sha256": PIPER_SDIST_SHA256,
        "url": "https://files.pythonhosted.org/packages/8f/c5/a7ad5a343065be47223a1b2b9475f69aa638ed2be0badd2e2d227aece649/piper_tts-1.9.0.tar.gz",
        "required_members": (
            "piper_tts-1.9.0/COPYING",
            "piper_tts-1.9.0/pyproject.toml",
            "piper_tts-1.9.0/src/piper_tts/__init__.py",
        ),
    },
    "pyinstaller-6.22.3.tar.gz": {
        "requirement": "pyinstaller==6.22.3",
        "sha256": "05eb2f5615503e72939a7224d68b4aff572c6b0438ee4a17d0a4b481f399362d",
        "url": "https://files.pythonhosted.org/packages/63/41/f90302845945abd4ed647933ff5ee7c6ac93983187be67f897b6cb613331/pyinstaller-6.22.3.tar.gz",
        "required_members": ("pyinstaller-6.22.3/COPYING.txt",),
    },
    "numpy-1.26.4.tar.gz": {
        "requirement": "numpy==1.26.4",
        "sha256": "2a02aba9ed12e4ac4eb3ea9421c420301a0c6460d9830d74a9df87efa4912010",
        "url": "https://files.pythonhosted.org/packages/65/6e/09db70a523a96d25e115e71cc56a6f9031e7b8cd166c1ac8438307c14058/numpy-1.26.4.tar.gz",
        "required_members": ("numpy-1.26.4/LICENSE.txt",),
    },
    "python-xlib-0.33.tar.gz": {
        "requirement": "python-xlib==0.33",
        "sha256": "55af7906a2c75ce6cb280a584776080602444f75815a7aff4d287bb2d7018b32",
        "url": "https://files.pythonhosted.org/packages/86/f5/8c0653e5bb54e0cbdfe27bf32d41f27bc4e12faa8742778c17f2a71be2c0/python-xlib-0.33.tar.gz",
        "required_members": ("python-xlib-0.33/LICENSE",),
    },
}
_SOURCE_SUFFIXES = {
    ".py", ".pyi", ".pyx", ".pxd", ".c", ".h", ".cc", ".cpp", ".cxx", ".hpp",
    ".m", ".mm", ".f", ".f90", ".cmake", ".toml", ".cfg", ".ini", ".mk", ".rst",
}
_LICENSE_NAME_RE = re.compile(
    r"^(?:licen[cs]e|copying|notice|third.?party.?notices)(?:[._-].*)?$",
    re.IGNORECASE,
)
_MAX_SOURCE_FILE_BYTES = 100 * 1024 * 1024


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _validated_version(value: str) -> str:
    if re.fullmatch(r"(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)", value) is None:
        raise ValueError(f"Invalid release version: {value!r}")
    return value


def _normalized_distribution_name(name: str) -> str:
    normalized = re.sub(r"[-_.]+", "-", name).lower()
    if re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", normalized) is None:
        raise RuntimeError(f"Unsafe installed distribution name: {name!r}")
    return normalized


def _download_sdist(filename: str, metadata: dict[str, object], destination: Path) -> Path:
    url = metadata.get("url")
    if not isinstance(url, str):
        raise RuntimeError(f"No pinned source URL is configured for {filename}")
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme != "https" or parsed.hostname != "files.pythonhosted.org" or parsed.query or parsed.fragment:
        raise RuntimeError(f"Untrusted source URL configured for {filename}")
    destination.mkdir(parents=True, exist_ok=True)
    target = destination / filename
    partial = target.with_suffix(target.suffix + ".part")
    partial.unlink(missing_ok=True)
    try:
        request = urllib.request.Request(url, headers={"User-Agent": "JARVIS-corresponding-source-builder"})
        with urllib.request.urlopen(request, timeout=60) as response, partial.open("wb") as output:
            final_url = urllib.parse.urlsplit(response.geturl())
            if final_url.scheme != "https" or final_url.hostname != "files.pythonhosted.org":
                raise RuntimeError(f"Source download for {filename} redirected to an untrusted host")
            total = 0
            while chunk := response.read(1024 * 1024):
                total += len(chunk)
                if total > 300 * 1024 * 1024:
                    raise RuntimeError(f"Source archive {filename} exceeds the size limit")
                output.write(chunk)
        if total <= 0:
            raise RuntimeError(f"Source archive {filename} is empty")
        expected_hash = metadata.get("sha256")
        if not isinstance(expected_hash, str) or _sha256(partial) != expected_hash:
            raise RuntimeError(f"SHA-256 mismatch for corresponding source archive {filename}")
        partial.replace(target)
    except Exception:
        partial.unlink(missing_ok=True)
        raise
    return target


def _validate_sdist(archive_path: Path, expected_hash: str, required_members: Iterable[str]) -> None:
    if _sha256(archive_path) != expected_hash:
        raise RuntimeError(f"SHA-256 mismatch for corresponding source archive {archive_path.name}")
    try:
        with tarfile.open(archive_path, mode="r:gz") as archive:
            names: set[str] = set()
            for member in archive.getmembers():
                member_path = PurePosixPath(member.name)
                if not member_path.parts or member_path.is_absolute() or ".." in member_path.parts or "\\" in member.name:
                    raise RuntimeError(f"Unsafe path inside source archive {archive_path.name}")
                if member.issym():
                    link_name = member.linkname
                    if link_name.startswith("/") or "\\" in link_name:
                        raise RuntimeError(f"Unsafe symlink inside source archive {archive_path.name}")
                    resolved_link = posixpath.normpath(
                        posixpath.join(posixpath.dirname(member.name), link_name)
                    )
                    if resolved_link.startswith("../") or not resolved_link.startswith(member_path.parts[0] + "/"):
                        raise RuntimeError(f"Symlink escapes the source archive root: {archive_path.name}")
                elif not (member.isfile() or member.isdir()):
                    raise RuntimeError(f"Unexpected link or special file in {archive_path.name}")
                names.add(member_path.as_posix())
            missing = sorted(set(required_members) - names)
            if missing:
                raise RuntimeError(
                    f"Source archive {archive_path.name} is missing required files: "
                    + ", ".join(missing)
                )
    except (OSError, tarfile.TarError) as error:
        raise RuntimeError(f"Could not inspect source archive {archive_path.name}") from error


def _make_git_archive(project_root: Path, version: str, destination: Path) -> str:
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "--verify", "HEAD^{commit}"],
            cwd=project_root,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        if re.fullmatch(r"[0-9a-f]{40}", commit) is None:
            raise RuntimeError("Git returned an invalid source commit identifier")
        with destination.open("wb") as output:
            subprocess.run(
                [
                    "git", "archive", "--format=tar.gz",
                    f"--prefix=JARVIS-v{version}/", commit,
                ],
                cwd=project_root,
                check=True,
                stdout=output,
            )
    except (OSError, subprocess.CalledProcessError) as error:
        raise RuntimeError("Could not create the J.A.R.V.I.S. source archive from Git") from error
    if not destination.is_file() or destination.stat().st_size <= 0:
        raise RuntimeError("Git produced an empty J.A.R.V.I.S. source archive")
    return commit


def _collect_installed_sources(destination: Path) -> list[tuple[str, str, int]]:
    """Preserve source files from installed Python packages, including LGPL modules."""
    records: list[tuple[str, str, int]] = []
    names: set[str] = set()
    for distribution in importlib.metadata.distributions():
        name = distribution.metadata.get("Name")
        if not isinstance(name, str) or not name.strip():
            raise RuntimeError("An installed Python distribution has no valid Name metadata")
        key = _normalized_distribution_name(name)
        if key in names:
            raise RuntimeError(f"Duplicate installed Python distribution metadata for {name!r}")
        names.add(key)
        version = distribution.version
        if re.fullmatch(r"[A-Za-z0-9.+!_-]+", version) is None:
            raise RuntimeError(f"Unsafe version string for installed distribution {name!r}")
        site_root = Path(distribution.locate_file("")).resolve()
        package_root = destination / f"{key}-{version}"
        copied = 0
        seen: set[str] = set()
        for package_path in distribution.files or ():
            relative = Path(str(package_path))
            if relative.suffix.lower() not in _SOURCE_SUFFIXES and not _LICENSE_NAME_RE.fullmatch(relative.name):
                continue
            try:
                source = Path(distribution.locate_file(package_path)).resolve(strict=True)
                safe_relative = source.relative_to(site_root)
                info = source.stat()
                if not source.is_file() or info.st_size <= 0 or info.st_size > _MAX_SOURCE_FILE_BYTES:
                    continue
            except (OSError, RuntimeError, ValueError):
                continue
            relative_name = safe_relative.as_posix()
            if relative_name in seen:
                continue
            seen.add(relative_name)
            target = package_root / relative_name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
            copied += 1
        if copied:
            records.append((name, version, copied))
    records.sort(key=lambda record: _normalized_distribution_name(record[0]))
    for required in ("pystray", "python-xlib"):
        if required not in names:
            raise RuntimeError(f"Corresponding-source environment is missing {required}")
        if not any(_normalized_distribution_name(name) == required and count for name, _version, count in records):
            raise RuntimeError(f"No Python source files were preserved for {required}")
    return records


def build_corresponding_source(
    version: str,
    output_directory: Path | str,
    *,
    project_root: Path | str = ROOT,
) -> Path:
    """Build a hashed audit candidate for a particular J.A.R.V.I.S. version."""
    version = _validated_version(version)
    project_root = Path(project_root).resolve()
    output_directory = Path(output_directory).resolve()
    output_directory.mkdir(parents=True, exist_ok=True)
    archive_name = f"JARVIS-v{version}-corresponding-source.tar.gz"
    archive_path = output_directory / archive_name
    checksum_path = output_directory / f"{archive_name}.sha256"

    with tempfile.TemporaryDirectory(prefix="jarvis-corresponding-source-") as temp_name:
        temporary = Path(temp_name)
        source_dir = temporary / "source-distributions"
        source_dir.mkdir()
        verified_sdists: list[Path] = []
        for filename, metadata in SOURCE_DISTRIBUTIONS.items():
            path = _download_sdist(filename, metadata, source_dir)
            _validate_sdist(path, metadata["sha256"], metadata["required_members"])
            verified_sdists.append(path)

        git_archive = temporary / f"JARVIS-v{version}-source.tar.gz"
        commit = _make_git_archive(project_root, version, git_archive)
        python_sources = temporary / "python-dependencies"
        python_sources.mkdir()
        source_records = _collect_installed_sources(python_sources)
        licenses = prepare_distribution_licenses(
            temporary / "third_party_licenses",
            project_root=project_root,
            release_version=version,
        )
        inventory = sorted(
            (distribution.metadata.get("Name", ""), distribution.version)
            for distribution in importlib.metadata.distributions()
            if distribution.metadata.get("Name")
        )
        manifest_lines = [
            f"# J.A.R.V.I.S. v{version} source audit candidate",
            "",
            f"- J.A.R.V.I.S. source commit: `{commit}` (see `JARVIS-v{version}-source.tar.gz`).",
            f"- Piper TTS: `piper-tts==1.9.0`, GPL-3.0-or-later, exact verified sdist SHA-256 `{PIPER_SDIST_SHA256}`.",
            "- PyInstaller, NumPy, and python-xlib source distributions are included with SHA-256 checks shown below.",
            "- Installed Python source files and license texts from the release build environment are included under `python-dependencies/` and `third_party_licenses/`.",
            "- LGPL Python module source for pystray and python-xlib is preserved in the source tree above; the installer also carries their notices.",
            "- The archive is component-level source material. It does not change the J.A.R.V.I.S. project license from MIT or relicense third-party components.",
            "",
            "## Verified source-distribution files",
            "",
        ]
        manifest_lines.append(f"- `JARVIS-v{version}-source.tar.gz` — SHA-256 `{_sha256(git_archive)}`.")
        for path in verified_sdists:
            manifest_lines.append(f"- `{path.name}` — SHA-256 `{_sha256(path)}`.")
        manifest_lines.extend(["", "## Release build Python distributions", ""])
        for name, version_text in inventory:
            manifest_lines.append(f"- `{name}=={version_text}`")
        manifest_lines.extend([
            "",
            "## Python source trees copied from the build environment",
            "",
        ])
        for name, version_text, count in source_records:
            manifest_lines.append(f"- `{name}=={version_text}` — {count} source/license files.")
        manifest_lines.append("")
        manifest_path = temporary / "SOURCE-MANIFEST.md"
        manifest_path.write_text("\n".join(manifest_lines), encoding="utf-8")

        with tarfile.open(archive_path, mode="w:gz", compresslevel=6) as output:
            output.add(git_archive, arcname=git_archive.name, recursive=False)
            for path in verified_sdists:
                output.add(path, arcname=f"source-distributions/{path.name}", recursive=False)
            output.add(python_sources, arcname="python-dependencies", recursive=True)
            output.add(licenses, arcname="third_party_licenses", recursive=True)
            output.add(manifest_path, arcname="SOURCE-MANIFEST.md", recursive=False)

    if not archive_path.is_file() or archive_path.stat().st_size <= 0:
        raise RuntimeError("Corresponding-source archive was not created")
    checksum_path.write_text(f"{_sha256(archive_path)}  {archive_name}\n", encoding="ascii")
    return archive_path


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", required=True, help="release version without a v prefix")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "release")
    args = parser.parse_args()
    try:
        archive = build_corresponding_source(args.version, args.output_dir)
    except (FileNotFoundError, OSError, RuntimeError, ValueError, subprocess.CalledProcessError) as error:
        print(f"Could not build corresponding-source archive: {error}", file=sys.stderr)
        return 2
    print(archive)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
