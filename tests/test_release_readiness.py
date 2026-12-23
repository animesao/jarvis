from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from tools.check_release_readiness import (
    check_assets_lock,
    check_config,
    check_qwen_manifest,
    check_version,
    collect_blockers,
)


def _write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


class ReleaseReadinessTests(unittest.TestCase):
    def test_current_checkout_is_blocked_with_expected_reasons(self) -> None:
        root = Path(__file__).resolve().parents[1]
        blockers = collect_blockers(root)
        self.assertTrue(blockers)
        self.assertTrue(any("bootstrap-blocked" in blocker for blocker in blockers))
        self.assertTrue(any("checkpoint" in blocker.lower() for blocker in blockers))

    def test_active_lock_with_pins_and_approvals_passes(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            lock = Path(directory) / "assets.lock.json"
            _write_json(
                lock,
                {
                    "state": "active",
                    "assets": [{"id": "vosk_ru_archive", "sha256": "a" * 64, "size_bytes": 1}],
                    "redistribution_policy": {
                        "ru_RU-denis-medium": {
                            "distribution_approved": True,
                            "review_record": {"reviewer": "maintainer"},
                        }
                    },
                },
            )
            self.assertEqual(check_assets_lock(lock), [])

    def test_qwen_manifest_flags_are_reported_independently(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            manifest = Path(directory) / "manifest.json"
            _write_json(
                manifest,
                {
                    "evidence": {
                        "canonical_revision_tree_verified": True,
                        "weight_digest_verified_against_canonical_source": False,
                        "official_qwen3_0_6b_checkpoint_validated": False,
                    }
                },
            )
            blockers = check_qwen_manifest(manifest)
            self.assertEqual(len(blockers), 2)
            self.assertTrue(all("revision tree" not in blocker for blocker in blockers))

    def test_version_and_config_checks(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "VERSION").write_text("1.2.3\n", encoding="utf-8")
            (root / "CHANGELOG.md").write_text("## [1.2.3]\n\nNotes.\n", encoding="utf-8")
            self.assertEqual(check_version(root), [])
            _write_json(
                root / "config.json",
                {
                    "backend": "native",
                    "native_model_path": "/models/Qwen3-0.6B",
                    "native_tokenizer_path": "/models/tokenizer",
                },
            )
            self.assertEqual(check_config(root), [])
            _write_json(root / "config.json", {"backend": "ollama"})
            self.assertTrue(check_config(root))


if __name__ == "__main__":
    unittest.main()
