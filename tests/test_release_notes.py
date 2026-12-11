from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from tools.release_notes import extract_release_notes


class ReleaseNotesTests(unittest.TestCase):
    def test_extracts_only_matching_version_section(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            version_file = root / "VERSION"
            changelog = root / "CHANGELOG.md"
            version_file.write_text("1.2.3\n", encoding="utf-8")
            changelog.write_text(
                "# Changelog\n\n"
                "## [1.2.3]\n\n### Added\n- New feature.\n\n"
                "## [1.2.2]\n\nOld change.\n",
                encoding="utf-8",
            )

            self.assertEqual(
                extract_release_notes("v1.2.3", version_file, changelog),
                "### Added\n- New feature.\n",
            )

    def test_rejects_tag_mismatch_invalid_tag_and_missing_section(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            version_file = root / "VERSION"
            changelog = root / "CHANGELOG.md"
            version_file.write_text("1.2.3\n", encoding="utf-8")
            changelog.write_text("## [1.2.3]\n\nNotes.\n", encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "does not match VERSION"):
                extract_release_notes("v1.2.4", version_file, changelog)
            with self.assertRaisesRegex(ValueError, "must be vMAJOR.MINOR.PATCH"):
                extract_release_notes("main", version_file, changelog)

            version_file.write_text("1.2.4\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "exactly one"):
                extract_release_notes("v1.2.4", version_file, changelog)

    def test_rejects_duplicate_or_empty_changelog_sections(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            version_file = root / "VERSION"
            changelog = root / "CHANGELOG.md"
            version_file.write_text("1.2.3\n", encoding="utf-8")
            for content, message in (
                ("## [1.2.3]\n\n## [1.2.3]\n\nNotes.\n", "exactly one"),
                ("## [1.2.3]\n\n## [1.2.2]\n\nOld.\n", "no release notes"),
            ):
                with self.subTest(message=message):
                    changelog.write_text(content, encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, message):
                        extract_release_notes("v1.2.3", version_file, changelog)


if __name__ == "__main__":
    unittest.main()
