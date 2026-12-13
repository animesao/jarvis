#!/usr/bin/env python3
"""Extract the matching CHANGELOG.md section for a versioned GitHub release."""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
_TAG_RE = re.compile(r"^v?(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)$")


def extract_release_notes(tag: str, version_file: Path, changelog_file: Path) -> str:
    match = _TAG_RE.fullmatch(tag)
    if not match:
        raise ValueError(f"Release tag must be vMAJOR.MINOR.PATCH, got {tag!r}")
    tag_version = ".".join(match.groups())
    source_version = version_file.read_text(encoding="utf-8").strip()
    if source_version != tag_version:
        raise ValueError(
            f"Tag {tag!r} does not match VERSION ({source_version!r}); "
            "update VERSION and CHANGELOG.md before tagging a release."
        )

    heading = f"## [{tag_version}]"
    lines = changelog_file.read_text(encoding="utf-8").splitlines()
    starts = [index for index, line in enumerate(lines) if line.startswith(heading)]
    if len(starts) != 1:
        raise ValueError(f"Expected exactly one {heading} section in {changelog_file}")
    start = starts[0]
    if lines[start] != heading and not lines[start].startswith(heading + " "):
        raise ValueError(f"Malformed changelog heading for {tag_version}")

    end = next(
        (index for index in range(start + 1, len(lines))
         if lines[index].startswith("## ")),
        len(lines),
    )
    notes = "\n".join(lines[start + 1:end]).strip()
    if not notes:
        raise ValueError(f"The {heading} section has no release notes")
    return notes + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag", help="release tag, for example v0.1.0")
    parser.add_argument("--version-file", type=Path, default=ROOT / "VERSION")
    parser.add_argument("--changelog", type=Path, default=ROOT / "CHANGELOG.md")
    parser.add_argument("--output", type=Path, help="write notes to this file instead of stdout")
    args = parser.parse_args()
    try:
        notes = extract_release_notes(args.tag, args.version_file, args.changelog)
    except (OSError, ValueError) as error:
        print(f"Release notes error: {error}", file=sys.stderr)
        return 1
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(notes, encoding="utf-8")
    else:
        sys.stdout.write(notes)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
