from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tools import build_desktop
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


class DesktopAssetVerificationTests(unittest.TestCase):
    def test_bundle_preflight_runs_offline_lock_verification_and_requires_cards(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "assets"
            for language, model_name in (
                ("ru", "vosk-model-small-ru-test"),
                ("en", "vosk-model-small-en-test"),
            ):
                (root / f"vosk-{language}" / model_name / "am").mkdir(parents=True)
            voices = root / "piper-voices"
            voices.mkdir(parents=True)
            for name in ("ru_RU-irina-medium", "en_US-lessac-medium"):
                for suffix in (".onnx", ".onnx.json", ".MODEL_CARD"):
                    (voices / f"{name}{suffix}").write_bytes(b"test fixture")

            with (
                patch.object(build_desktop, "ASSETS", root),
                patch.object(build_desktop, "verify_assets") as verify,
                patch.object(build_desktop, "require_distribution_approval") as distribution_gate,
            ):
                build_desktop._check_assets()

            verify.assert_called_once_with()
            distribution_gate.assert_called_once_with()

    def test_bundle_preflight_fails_closed_when_redistribution_is_unapproved(self) -> None:
        from setup_assets import AssetDistributionNotApprovedError

        with (
            patch.object(build_desktop, "verify_assets") as verify,
            patch.object(
                build_desktop,
                "require_distribution_approval",
                side_effect=AssetDistributionNotApprovedError("review required"),
            ),
        ):
            with self.assertRaisesRegex(AssetDistributionNotApprovedError, "review required"):
                build_desktop._check_assets()
        verify.assert_called_once_with()

    def test_bundle_preflight_fails_closed_when_locked_assets_are_not_verified(self) -> None:
        from setup_assets import AssetLockNotReadyError

        with patch.object(build_desktop, "verify_assets", side_effect=AssetLockNotReadyError("blocked")):
            with self.assertRaisesRegex(AssetLockNotReadyError, "blocked"):
                build_desktop._check_assets()


if __name__ == "__main__":
    unittest.main()
