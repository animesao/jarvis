from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import brain


class BrainConfigTests(unittest.TestCase):
    def test_packaged_default_selects_only_the_native_runtime(self) -> None:
        config = json.loads(Path(brain.CONFIG_PATH).read_text(encoding="utf-8"))
        self.assertEqual(config["backend"], "native")
        self.assertEqual(config["native_model_id"], "Qwen/Qwen3-0.6B")
        self.assertEqual(config["native_library"], "")
        self.assertEqual(config["native_model_path"], "")
        self.assertEqual(config["native_tokenizer_path"], "")
        self.assertEqual(config["native_stop_sequences"], [])
        self.assertNotIn("python_provider", config)
        self.assertNotIn("ollama_url", config)

    def test_source_mode_reads_and_writes_repository_config(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            config_path = Path(directory) / "config.json"
            config_path.write_text('{"language":"ru"}', encoding="utf-8")
            with patch.object(brain, "CONFIG_PATH", str(config_path)):
                config = brain.load_config()
                config["language"] = "en"
                brain.save_config(config)
            self.assertEqual(json.loads(config_path.read_text(encoding="utf-8"))["language"], "en")

    def test_frozen_mode_reads_bundled_defaults_and_saves_user_settings(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            defaults = root / "bundle" / "config.json"
            user_config = root / "user" / "JARVIS" / "config.json"
            defaults.parent.mkdir()
            defaults.write_text('{"language":"ru"}', encoding="utf-8")
            config_env = "APPDATA" if os.name == "nt" else "XDG_CONFIG_HOME"
            with (
                patch.object(brain, "CONFIG_PATH", str(defaults)),
                patch.object(brain.sys, "frozen", True, create=True),
                patch.dict(os.environ, {config_env: str(root / "user")}),
            ):
                config = brain.load_config()
                self.assertEqual(config["language"], "ru")
                config["language"] = "en"
                brain.save_config(config)
                self.assertEqual(brain.load_config()["language"], "en")

            self.assertEqual(json.loads(user_config.read_text(encoding="utf-8"))["language"], "en")
            self.assertEqual(json.loads(defaults.read_text(encoding="utf-8"))["language"], "ru")


if __name__ == "__main__":
    unittest.main()
