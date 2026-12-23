from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from desktop import diagnostics


class DiagnosticsTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary_directory.cleanup)
        self.root = Path(self.temporary_directory.name)
        (self.root / "desktop").mkdir()
        (self.root / "desktop" / "run.py").write_text("# source entry point\n", encoding="utf-8")
        (self.root / "VERSION").write_text("0.1.0\n", encoding="utf-8")
        (self.root / "config.json").write_text(
            (Path(__file__).resolve().parents[1] / "config.json").read_text(encoding="utf-8"),
            encoding="utf-8",
        )
        assets = self.root / "assets"
        for language in ("ru", "en"):
            model = assets / f"vosk-{language}" / f"vosk-model-small-{language}-test"
            (model / "am").mkdir(parents=True)
            (model / "am" / "final.mdl").write_bytes(b"vosk model fixture")

        voices = assets / "piper-voices"
        voices.mkdir(parents=True)
        metadata = {
            "audio": {"sample_rate": 22050},
            "espeak": {"voice": "test"},
            "num_symbols": 10,
            "num_speakers": 1,
            "phoneme_id_map": {"a": [1]},
        }
        for voice_name in diagnostics._PIPER_VOICES.values():
            (voices / f"{voice_name}.onnx").write_bytes(b"onnx model fixture")
            (voices / f"{voice_name}.onnx.json").write_text(
                json.dumps(metadata), encoding="utf-8"
            )
            (voices / f"{voice_name}.MODEL_CARD").write_text(
                "# Test voice\n\n## Dataset\n\nTest data.\n\n## Training\n\nTest training.\n",
                encoding="utf-8",
            )

    def test_source_and_frozen_windows_linux_resource_roots_are_resolved_safely(self) -> None:
        self.assertEqual(diagnostics._resource_root(), Path(__file__).resolve().parents[1])
        for runtime_platform in ("win32", "linux"):
            with (
                patch.object(diagnostics.sys, "platform", runtime_platform),
                patch.object(diagnostics.sys, "frozen", True, create=True),
                patch.object(diagnostics.sys, "_MEIPASS", str(self.root), create=True),
            ):
                self.assertEqual(diagnostics._resource_root(), self.root)
                self.assertTrue(diagnostics._resources_present(self.root))

    def test_report_has_all_stable_checks_and_only_safe_statuses(self) -> None:
        original_bytecode_setting = diagnostics.sys.dont_write_bytecode
        with (
            patch.object(diagnostics.sys, "frozen", False, create=True),
            patch.object(diagnostics, "_load_portaudio", return_value=True),
            patch.object(diagnostics, "_native_library_available", return_value=True),
            patch.object(diagnostics, "_runtime_modules_importable", return_value=True),
            patch.object(diagnostics, "_onnx_cpu_available", return_value=True),
        ):
            report = diagnostics.build_self_test_report(self.root)

        self.assertEqual(diagnostics.sys.dont_write_bytecode, original_bytecode_setting)
        self.assertEqual(report["status"], "pass")
        self.assertEqual(report["version"], "0.1.0")
        checks = report["checks"]
        self.assertEqual(
            [check["id"] for check in checks], list(diagnostics._REQUIRED_CHECK_IDS)
        )
        self.assertTrue(all(check["required"] is True for check in checks))
        self.assertTrue(all(check["status"] == "pass" for check in checks))
        serialized = json.dumps(report)
        self.assertNotIn(str(self.root), serialized)
        self.assertNotIn("ollama_url", serialized)

    def test_packaged_config_rejects_external_backend_and_relative_native_paths(self) -> None:
        config_path = self.root / "config.json"
        original = json.loads(config_path.read_text(encoding="utf-8"))
        for update in (
            {"backend": "python"},
            {"native_model_path": "models/qwen3"},
            {"native_tokenizer_path": "tokenizer"},
        ):
            with self.subTest(update=update):
                config_path.write_text(
                    json.dumps(original | update), encoding="utf-8"
                )
                self.assertFalse(diagnostics._valid_packaged_config(self.root))
        config_path.write_text(json.dumps(original), encoding="utf-8")
        self.assertTrue(diagnostics._valid_packaged_config(self.root))

    def test_invalid_version_and_incomplete_assets_fail_their_checks(self) -> None:
        (self.root / "VERSION").write_text("not-a-version\n", encoding="utf-8")
        acoustic_directory = self.root / "assets" / "vosk-en" / "vosk-model-small-en-test" / "am"
        (acoustic_directory / "final.mdl").unlink()
        (acoustic_directory / "unrelated-fragment.bin").write_bytes(b"not a complete model")
        with (
            patch.object(diagnostics.sys, "frozen", False, create=True),
            patch.object(diagnostics, "_load_portaudio", return_value=True),
            patch.object(diagnostics, "_native_library_available", return_value=True),
            patch.object(diagnostics, "_runtime_modules_importable", return_value=True),
            patch.object(diagnostics, "_onnx_cpu_available", return_value=True),
        ):
            report = diagnostics.build_self_test_report(self.root)

        failed = {check["id"] for check in report["checks"] if check["status"] == "fail"}
        self.assertEqual(failed, {"app.version", "assets.vosk.en"})
        self.assertEqual(report["version"], "unknown")
        self.assertEqual(report["status"], "fail")

    def test_empty_vosk_acoustic_model_is_rejected(self) -> None:
        acoustic_model = (
            self.root / "assets" / "vosk-ru" / "vosk-model-small-ru-test" / "am" / "final.mdl"
        )
        acoustic_model.write_bytes(b"")

        self.assertFalse(diagnostics._vosk_model_present(self.root, "ru"))
        self.assertTrue(diagnostics._vosk_model_present(self.root, "en"))

    def test_piper_metadata_is_structurally_validated_without_model_loading(self) -> None:
        voice_name = diagnostics._PIPER_VOICES["ru"]
        metadata_path = self.root / "assets" / "piper-voices" / f"{voice_name}.onnx.json"
        metadata_path.write_text('{"audio": {}}', encoding="utf-8")

        self.assertFalse(diagnostics._valid_piper_pair(self.root, "ru"))
        self.assertTrue(diagnostics._valid_piper_pair(self.root, "en"))

    def test_piper_model_card_is_required_and_must_include_dataset_and_training(self) -> None:
        voice_name = diagnostics._PIPER_VOICES["ru"]
        card_path = self.root / "assets" / "piper-voices" / f"{voice_name}.MODEL_CARD"
        card_path.unlink()
        self.assertFalse(diagnostics._valid_piper_pair(self.root, "ru"))

        card_path.write_text("# Card without provenance sections\n", encoding="utf-8")
        self.assertFalse(diagnostics._valid_piper_pair(self.root, "ru"))

        card_path.write_text(
            "## Dataset\n\nDataset text.\n\n## Training\n\nTraining text.\n",
            encoding="utf-8",
        )
        self.assertTrue(diagnostics._valid_piper_pair(self.root, "ru"))

    def test_x64_portaudio_architecture_includes_windows_arm64_emulation_only(self) -> None:
        with (
            patch.object(diagnostics.sys, "platform", "win32"),
            patch.object(diagnostics.platform, "machine", return_value="ARM64"),
            patch.object(diagnostics.ctypes, "sizeof", return_value=8),
        ):
            self.assertTrue(diagnostics._is_supported_64_bit_x86())

        with (
            patch.object(diagnostics.sys, "platform", "linux"),
            patch.object(diagnostics.platform, "machine", return_value="aarch64"),
            patch.object(diagnostics.ctypes, "sizeof", return_value=8),
        ):
            self.assertFalse(diagnostics._is_supported_64_bit_x86())

        for machine in ("arm64", "x86_64"):
            with (
                patch.object(diagnostics.sys, "platform", "darwin"),
                patch.object(diagnostics.platform, "machine", return_value=machine),
                patch.object(diagnostics.ctypes, "sizeof", return_value=8),
            ):
                self.assertTrue(diagnostics._is_supported_64_bit_x86(), machine)

    def test_darwin_portaudio_lookup_uses_bundled_sounddevice_data(self) -> None:
        bundled = self.root / "_sounddevice_data" / "portaudio-binaries" / "libportaudio.dylib"
        bundled.parent.mkdir(parents=True)
        bundled.write_bytes(b"native library fixture")

        class FakeSpec:
            submodule_search_locations = [str(self.root / "_sounddevice_data")]

        with (
            patch.object(diagnostics.sys, "platform", "darwin"),
            patch.object(diagnostics.sys, "frozen", False, create=True),
            patch.object(
                diagnostics.importlib.util, "find_spec", return_value=FakeSpec()
            ),
        ):
            self.assertEqual(
                diagnostics._portaudio_library_name(), str(bundled)
            )

    def test_frozen_windows_portaudio_is_located_without_importing_sounddevice(self) -> None:
        bundled_library = self.root / "portaudio.dll"
        bundled_library.write_bytes(b"native library fixture")
        with (
            patch.object(diagnostics.sys, "platform", "win32"),
            patch.object(diagnostics.sys, "frozen", True, create=True),
            patch.object(diagnostics.sys, "_MEIPASS", str(self.root), create=True),
            patch.object(diagnostics.importlib, "import_module") as import_module,
        ):
            self.assertEqual(
                diagnostics._portaudio_library_name(), str(bundled_library)
            )
        import_module.assert_not_called()

    def test_linux_portaudio_lookup_uses_system_loader_name(self) -> None:
        with (
            patch.object(diagnostics.sys, "platform", "linux"),
            patch.object(diagnostics.ctypes.util, "find_library", return_value="libportaudio.so.2") as finder,
        ):
            self.assertEqual(diagnostics._portaudio_library_name(), "libportaudio.so.2")
        finder.assert_called_once_with("portaudio")

    def test_portaudio_load_check_does_not_initialize_or_open_audio_devices(self) -> None:
        ctypes_load = Mock()
        with (
            patch.object(diagnostics, "_is_supported_64_bit_x86", return_value=True),
            patch.object(diagnostics, "_portaudio_library_name", return_value="portaudio-fixture"),
            patch.object(diagnostics.ctypes, "CDLL", ctypes_load),
            patch.object(diagnostics.importlib, "import_module") as import_module,
        ):
            self.assertTrue(diagnostics._load_portaudio())

        ctypes_load.assert_called_once_with("portaudio-fixture")
        import_module.assert_not_called()

    def test_onnx_cpu_provider_check_does_not_construct_an_inference_session(self) -> None:
        runtime = Mock()
        runtime.get_available_providers.return_value = ["CPUExecutionProvider"]
        with patch.object(diagnostics.importlib, "import_module", return_value=runtime):
            self.assertTrue(diagnostics._onnx_cpu_available())
        runtime.InferenceSession.assert_not_called()

    def test_runtime_module_check_does_not_import_pystray_or_start_a_gui(self) -> None:
        imported: list[str] = []

        def record_import(name: str):
            imported.append(name)
            return object()

        with (
            patch.object(diagnostics.importlib, "import_module", side_effect=record_import),
            patch.object(diagnostics.importlib.util, "find_spec", return_value=object()) as find_spec,
        ):
            self.assertTrue(diagnostics._runtime_modules_importable())

        self.assertNotIn("sounddevice", imported)
        self.assertNotIn("pystray", imported)
        self.assertEqual(
            [call.args[0] for call in find_spec.call_args_list], ["sounddevice", "pystray"]
        )

    def test_failed_serialization_preserves_existing_report_and_removes_temp_file(self) -> None:
        destination = self.root / "existing-report.json"
        original_contents = '{"previous":"report"}\n'
        destination.write_text(original_contents, encoding="utf-8")

        with self.assertRaises(TypeError):
            diagnostics._write_json_atomically(destination, {"unserializable": object()})

        self.assertEqual(destination.read_text(encoding="utf-8"), original_contents)
        self.assertEqual(list(self.root.glob(".existing-report.json.*.tmp")), [])

    def test_failed_atomic_replace_preserves_existing_report_and_removes_temp_file(self) -> None:
        destination = self.root / "replace-failure.json"
        original_contents = '{"previous":"report"}\n'
        destination.write_text(original_contents, encoding="utf-8")

        with patch.object(diagnostics.os, "replace", side_effect=OSError("replace failed")):
            with self.assertRaisesRegex(OSError, "replace failed"):
                diagnostics._write_json_atomically(destination, {"status": "pass"})

        self.assertEqual(destination.read_text(encoding="utf-8"), original_contents)
        self.assertEqual(list(self.root.glob(".replace-failure.json.*.tmp")), [])

    @unittest.skipIf(os.name == "nt", "symlink creation may require Windows privileges")
    def test_report_replaces_output_symlink_without_modifying_its_target(self) -> None:
        target = self.root / "unrelated.txt"
        target.write_text("keep this data", encoding="utf-8")
        destination = self.root / "report-link.json"
        destination.symlink_to(target)
        report = {"status": "pass", "version": "0.1.0"}

        diagnostics._write_json_atomically(destination, report)

        self.assertFalse(destination.is_symlink())
        self.assertEqual(target.read_text(encoding="utf-8"), "keep this data")
        self.assertEqual(json.loads(destination.read_text(encoding="utf-8")), report)

    def test_report_is_atomically_replaced_and_relative_paths_are_rejected(self) -> None:
        destination = self.root / "self-test.json"
        destination.write_text("old report", encoding="utf-8")
        expected_report = {
            "schema_version": 1,
            "status": "pass",
            "version": "0.1.0",
            "checks": [],
        }
        with patch.object(diagnostics, "build_self_test_report", return_value=expected_report):
            self.assertEqual(diagnostics.run_self_test(destination), 0)

        self.assertEqual(json.loads(destination.read_text(encoding="utf-8")), expected_report)
        self.assertEqual(list(self.root.glob(".self-test.json.*.tmp")), [])
        with self.assertRaisesRegex(ValueError, "absolute"):
            diagnostics.run_self_test("relative-report.json")

    def test_cli_self_test_returns_before_loading_config_or_starting_assistant(self) -> None:
        from desktop import run

        report_path = self.root / "cli-self-test.json"
        fake_self_test = Mock(return_value=0)
        with (
            patch.dict("sys.modules", {"brain": None}),
            patch("desktop.diagnostics.run_self_test", fake_self_test),
        ):
            result = run.main(["--self-test-json", str(report_path)])

        self.assertEqual(result, 0)
        fake_self_test.assert_called_once_with(str(report_path))

    def test_cli_rejects_relative_report_path_without_falling_through_to_startup(self) -> None:
        from desktop import run

        with (
            patch.dict("sys.modules", {"brain": None}),
            patch("sys.stderr") as stderr,
        ):
            result = run.main(["--self-test-json", "relative-report.json"])

        self.assertEqual(result, 2)
        self.assertIn("could not be written", "".join(str(call.args[0]) for call in stderr.write.call_args_list))


if __name__ == "__main__":
    unittest.main()
