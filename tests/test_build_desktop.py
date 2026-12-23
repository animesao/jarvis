from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tools import build_desktop
from neural_runtime import bridge as native_bridge
from tools.build_desktop import (
    _expected_executable,
    _is_supported_build_platform,
    _patch_portaudio_cmake_minimum,
    _pystray_hidden_import,
)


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


class BuildPlatformTests(unittest.TestCase):
    def test_supported_platforms_cover_windows_linux_and_macos(self) -> None:
        for platform_name, machine in (
            ("win32", "AMD64"),
            ("linux", "x86_64"),
            ("darwin", "arm64"),
            ("darwin", "x86_64"),
        ):
            self.assertTrue(_is_supported_build_platform(platform_name, machine), (platform_name, machine))
        for platform_name, machine in (
            ("linux", "aarch64"),
            ("win32", "ARM64"),
            ("darwin", "arm32"),
            ("freebsd", "amd64"),
        ):
            self.assertFalse(_is_supported_build_platform(platform_name, machine), (platform_name, machine))

    def test_pystray_backend_matches_platform(self) -> None:
        self.assertEqual(_pystray_hidden_import("win32"), "pystray._win32")
        self.assertEqual(_pystray_hidden_import("darwin"), "pystray._darwin")
        self.assertEqual(_pystray_hidden_import("linux"), "pystray._xorg")

    def test_expected_executable_is_app_bundle_on_macos(self) -> None:
        root = Path("/tmp/dist")
        self.assertEqual(
            _expected_executable(root, "darwin"),
            root / "JARVIS.app" / "Contents" / "MacOS" / "JARVIS",
        )
        self.assertEqual(_expected_executable(root, "linux"), root / "JARVIS" / "JARVIS")
        self.assertEqual(_expected_executable(root, "win32"), root / "JARVIS" / "JARVIS.exe")


class NativeRuntimePackagingTests(unittest.TestCase):
    def test_native_build_fails_clearly_without_cmake(self) -> None:
        with patch.object(build_desktop.shutil, "which", return_value=None):
            with self.assertRaisesRegex(RuntimeError, "CMake 3.20 or newer"):
                build_desktop._build_native_runtime()

    def test_native_release_library_is_built_smoke_tested_and_staged(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            build_dir = root / "build" / "native-runtime-release"
            if os.name == "nt":
                library_name = "jarvis_native.dll"
            elif sys.platform == "darwin":
                library_name = "libjarvis_native.dylib"
            else:
                library_name = "libjarvis_native.so"
            source_library = build_dir / library_name
            commands = []

            def run(command, check):
                commands.append(command)
                self.assertTrue(check)
                if "--build" in command:
                    build_dir.mkdir(parents=True, exist_ok=True)
                    source_library.write_bytes(b"native library fixture")

            class SmokeRuntime:
                def __init__(self, *, library_path):
                    self.library_path = Path(library_path)
                    self.closed = False

                @property
                def capabilities(self):
                    return {"runtime_abi_version": 1, "inference_api_version": 1}

                @property
                def status(self):
                    return {"model_loaded": False}

                def close(self):
                    self.closed = True

            with (
                patch.object(build_desktop, "ROOT", root),
                patch.object(build_desktop.shutil, "which", return_value="/usr/bin/cmake"),
                patch.object(build_desktop.subprocess, "run", side_effect=run),
                patch("neural_runtime.bridge.ExperimentalNativeRuntime", SmokeRuntime),
            ):
                staged = build_desktop._build_native_runtime()

            self.assertEqual(staged.name, library_name)
            self.assertEqual(staged.read_bytes(), b"native library fixture")
            self.assertEqual(len(commands), 2)
            self.assertIn("-DJARVIS_BUILD_TESTS=OFF", commands[0])
            self.assertIn("jarvis_native", commands[1])
            self.assertIn("--parallel", commands[1])

    def test_bridge_discovers_only_the_packaged_library_next_to_its_module(self) -> None:
        if os.name == "nt":
            library_name = "jarvis_native.dll"
        elif sys.platform == "darwin":
            library_name = "libjarvis_native.dylib"
        else:
            library_name = "libjarvis_native.so"
        with tempfile.TemporaryDirectory() as directory:
            package = Path(directory) / "neural_runtime"
            package.mkdir()
            module_path = package / "bridge.py"
            module_path.write_text("# test module path\n", encoding="utf-8")
            library_path = package / library_name
            library_path.write_bytes(b"native library fixture")
            with patch.object(native_bridge, "__file__", str(module_path)):
                self.assertEqual(
                    native_bridge._bundled_library_path(), library_path.resolve()
                )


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
            for name in ("ru_RU-denis-medium", "en_US-joe-medium"):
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
