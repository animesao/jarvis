#!/usr/bin/env python3
"""Stage the license notices that must accompany a frozen desktop bundle."""
from __future__ import annotations

import hashlib
import importlib.metadata
import re
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Iterable, Sequence

ROOT = Path(__file__).resolve().parent.parent
_LICENSE_BASENAME_RE = re.compile(
    r"^(?:licen[cs]e|copying|notice|third.?party.?notices)(?:[._-].*)?$",
    re.IGNORECASE,
)
_REQUIRED_DISTRIBUTIONS = {"piper-tts", "pyinstaller", "pystray", "vosk"}
if sys.platform.startswith("linux"):
    _REQUIRED_DISTRIBUTIONS.add("python-xlib")
_TOOL_ONLY_DISTRIBUTIONS = {"pip", "setuptools", "wheel"}
_MAX_LICENSE_BYTES = 20 * 1024 * 1024


def _normalized_name(value: str) -> str:
    return re.sub(r"[-_.]+", "-", value).lower()


def _directory_name(value: str) -> str:
    normalized = _normalized_name(value)
    if not normalized or re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", normalized) is None:
        raise RuntimeError(f"Unsafe Python distribution name: {value!r}")
    return normalized


def _license_summary(distribution: importlib.metadata.Distribution) -> str:
    expression = distribution.metadata.get("License-Expression")
    if expression and len(expression) <= 160:
        return expression
    classifiers = distribution.metadata.get_all("Classifier") or []
    license_classifiers = [
        item.removeprefix("License :: OSI Approved :: ")
        for item in classifiers
        if item.startswith("License :: OSI Approved :: ")
    ]
    if license_classifiers:
        return "; ".join(sorted(set(license_classifiers)))
    declared = distribution.metadata.get("License")
    if declared and len(declared.strip()) <= 160 and "\n" not in declared:
        return declared.strip()
    return "See the accompanying license text(s)"


def _candidate_license_files(
    distribution: importlib.metadata.Distribution,
    python_prefix: Path,
) -> list[tuple[str, Path, bytes]]:
    result: list[tuple[str, Path, bytes]] = []
    seen: set[tuple[str, str]] = set()
    for package_path in distribution.files or ():
        relative = Path(str(package_path))
        if not _LICENSE_BASENAME_RE.fullmatch(relative.name):
            continue
        try:
            path = Path(distribution.locate_file(package_path)).resolve(strict=True)
            path.relative_to(python_prefix)
            info = path.stat()
            if not path.is_file() or info.st_size <= 0 or info.st_size > _MAX_LICENSE_BYTES:
                continue
            payload = path.read_bytes()
        except (OSError, RuntimeError, ValueError):
            continue
        fingerprint = (relative.name.casefold(), hashlib.sha256(payload).hexdigest())
        if fingerprint in seen:
            continue
        seen.add(fingerprint)
        result.append((relative.name, path, payload))
    return sorted(result, key=lambda item: (item[0].casefold(), item[2]))


def _copy_notice_file(
    payload: bytes,
    filename: str,
    destination: Path,
) -> str:
    destination.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(payload).hexdigest()[:12]
    target = destination / f"{digest}-{filename}"
    target.write_bytes(payload)
    return target.relative_to(destination.parent.parent).as_posix()


def prepare_distribution_licenses(
    output_directory: Path | str,
    *,
    project_root: Path | str = ROOT,
    distributions: Iterable[importlib.metadata.Distribution] | None = None,
    extra_license_files: Sequence[tuple[str, Path | str]] = (),
    python_prefix: Path | str | None = None,
    release_version: str | None = None,
) -> Path:
    """Copy project, upstream, and installed-wheel notices into a bundle tree.

    Unknown third-party license files fail closed. Vosk's PyPI wheel omits its
    Apache license, so the pinned upstream COPYING file is used for that one
    distribution. Files are namespaced and content-addressed to avoid path
    traversal and collisions between dependencies.
    """
    project_root = Path(project_root).resolve()
    output_directory = Path(output_directory)
    if output_directory.is_symlink():
        raise RuntimeError("Refusing a symlink as the generated license directory")
    output_directory = output_directory.resolve()
    prefix = Path(sys.prefix if python_prefix is None else python_prefix).resolve()
    version = release_version or (project_root / "VERSION").read_text(encoding="utf-8").strip()
    if re.fullmatch(r"(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)", version) is None:
        raise RuntimeError(f"Invalid release version for source-code notice: {version!r}")

    project_license = project_root / "LICENSE"
    vosk_license = project_root / "third_party_licenses" / "Vosk-COPYING"
    if not project_license.is_file() or not vosk_license.is_file():
        raise FileNotFoundError("Project MIT license or pinned Vosk Apache license text is missing")

    installed = list(distributions if distributions is not None else importlib.metadata.distributions())
    named_distributions: dict[str, importlib.metadata.Distribution] = {}
    for distribution in installed:
        name = distribution.metadata.get("Name")
        if not isinstance(name, str) or not name.strip():
            raise RuntimeError("An installed Python distribution has no valid Name metadata")
        key = _normalized_name(name)
        if key in named_distributions:
            raise RuntimeError(f"Duplicate installed Python distribution metadata for {name!r}")
        named_distributions[key] = distribution

    missing = sorted(_REQUIRED_DISTRIBUTIONS - named_distributions.keys())
    if missing:
        raise RuntimeError("Release environment is missing required distributions: " + ", ".join(missing))

    if output_directory == project_root or output_directory in project_root.parents:
        raise RuntimeError("Refusing to replace the project root or one of its parent directories")
    if output_directory.is_relative_to(project_root) and not output_directory.is_relative_to(project_root / "build"):
        raise RuntimeError("Generated license output inside the project must stay under build/")
    if output_directory.is_symlink():
        raise RuntimeError("Refusing to replace a symlink as the generated license directory")

    output_directory.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{output_directory.name}.stage-", dir=output_directory.parent))
    try:
        (staging / "PROJECT-LICENSE.txt").write_bytes(project_license.read_bytes())
        (staging / "Vosk-COPYING").write_bytes(vosk_license.read_bytes())

        inventory: list[tuple[str, str, list[str]]] = []
        for key, distribution in sorted(named_distributions.items()):
            name = distribution.metadata["Name"].strip()
            version_text = distribution.version
            if re.fullmatch(r"[A-Za-z0-9.+!_-]+", version_text) is None:
                raise RuntimeError(f"Unsafe version string for installed distribution {name!r}")
            package_dest = staging / "python" / f"{_directory_name(name)}-{version_text}"
            package_files = _candidate_license_files(distribution, prefix)
            if key == "vosk" and not package_files:
                package_files = [("Vosk-COPYING", vosk_license, vosk_license.read_bytes())]
            if key == "srt" and version_text == "3.5.3" and not package_files:
                fallback = project_root / "third_party_licenses" / "srt-3.5.3-LICENSE"
                payload = fallback.read_bytes()
                if hashlib.sha256(payload).hexdigest() != "23fc2fec09b621a22699a1fa8685b5b21c64fde7f9385ca6e5f2f29d0a4bc776":
                    raise RuntimeError("Pinned srt license text failed verification")
                package_files = [(fallback.name, fallback, payload)]
            if not package_files:
                # The build tooling itself is not included in the frozen app.
                # Every application dependency must expose a text to redistribute.
                if key in _TOOL_ONLY_DISTRIBUTIONS:
                    continue
                raise RuntimeError(
                    f"No license or notice text was found for installed distribution {name}=={version_text}"
                )

            copied_paths: list[str] = []
            for filename, _source, payload in package_files:
                copied_paths.append(_copy_notice_file(payload, filename, package_dest))
            inventory.append((name, version_text, copied_paths))

        for label, source_file in extra_license_files:
            source = Path(source_file).resolve(strict=True)
            if not source.is_file() or source.stat().st_size <= 0 or source.stat().st_size > _MAX_LICENSE_BYTES:
                raise RuntimeError(f"Invalid third-party license file for {label}: {source}")
            safe_label = _directory_name(label)
            target_dir = staging / "vendor" / safe_label
            relative = _copy_notice_file(source.read_bytes(), source.name, target_dir)
            inventory.append((label, "pinned source build", [relative]))

        notice = [
            "# Third-party notices",
            "",
            "J.A.R.V.I.S. project code is offered under the MIT License in `PROJECT-LICENSE.txt`.",
            "This does not change the separate terms that apply to bundled third-party components.",
            "",
            "## Components requiring special attention",
            "",
            "- Piper TTS is `GPL-3.0-or-later`. Its complete upstream source distribution and the J.A.R.V.I.S. build sources are provided in the",
            f"  `JARVIS-v{version}-corresponding-source.tar.gz` asset on the matching GitHub release.",
            "  The Piper engine license applies to Piper; it does not relicense the J.A.R.V.I.S. source files.",
            "- The selected Vosk model archives are identified as Apache-2.0 in the Vosk model catalog. The source ZIPs had no recognized license/notice file;",
            "  `Vosk-COPYING` contains the Apache-2.0 text and is included here with this notice.",
            "- The selected Piper voice files have separate rights from the Piper engine. Their unchanged `MODEL_CARD` files are bundled alongside each voice.",
            "  This notice is not an upstream grant for voice-model weights.",
            "- PyInstaller includes a GPL license with a special exception; the exact upstream notice is copied below.",
            "- LGPL components, including pystray and (on Linux) python-xlib, retain their own licenses and are listed with their license text below.",
            "",
            "## Installed Python distributions",
            "",
        ]
        for name, version_text, paths in inventory:
            normalized = _normalized_name(name)
            distribution = named_distributions.get(normalized)
            license_name = _license_summary(distribution) if distribution is not None else "see accompanying license text"
            notice.append(f"- **{name} {version_text}** — {license_name}. License text: " + ", ".join(f"`{path}`" for path in paths) + ".")
        notice.extend([
            "",
            "Additional license texts shipped with native and Python runtime libraries are preserved in this directory, including upstream `ThirdPartyNotices` files.",
            "The asset-specific provenance and redistribution decisions are recorded separately in the source release's `assets.lock.json` and documentation.",
            "",
        ])
        (staging / "THIRD_PARTY_NOTICES.md").write_text("\n".join(notice), encoding="utf-8")

        source_note = (
            "# Corresponding source\n\n"
            f"For this J.A.R.V.I.S. {version} binary, download the `JARVIS-v{version}-corresponding-source.tar.gz` file from:\n\n"
            f"https://github.com/animesao/jarvis/releases/download/v{version}/JARVIS-v{version}-corresponding-source.tar.gz\n\n"
            "The archive contains the J.A.R.V.I.S. source/build materials and the exact Piper TTS source distribution used by the release.\n"
        )
        (staging / "CORRESPONDING-SOURCE.md").write_text(source_note, encoding="utf-8")
        if output_directory.exists():
            if not (output_directory / "THIRD_PARTY_NOTICES.md").is_file():
                raise RuntimeError("Refusing to replace a directory not marked as generated notices")
            shutil.rmtree(output_directory)
        staging.replace(output_directory)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return output_directory


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "build" / "distribution-licenses")
    parser.add_argument("--version", default=None, help="release version; defaults to VERSION")
    args = parser.parse_args()
    try:
        output = prepare_distribution_licenses(args.output, release_version=args.version)
    except (FileNotFoundError, OSError, RuntimeError, ValueError) as error:
        print(f"Could not prepare third-party license notices: {error}", file=sys.stderr)
        return 2
    print(f"Release notices prepared: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
