from __future__ import annotations

import tempfile
import types
import unittest
import wave
from pathlib import Path
from unittest.mock import Mock, patch

from desktop import tts


class FakeVoice:
    def synthesize_wav(self, _text: str, wav_file, _config) -> None:
        wav_file.setframerate(16000)
        wav_file.setsampwidth(2)
        wav_file.setnchannels(1)
        wav_file.writeframes(b"\x00\x00" * 64)


class EmbeddedPiperTests(unittest.TestCase):
    def test_frozen_bundle_synthesizes_in_process_and_reuses_voice_model(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            voice_path = root / "voice.onnx"
            voice_path.write_bytes(b"test voice placeholder")
            loaded_voice = FakeVoice()
            load_voice = Mock(return_value=loaded_voice)
            synthesis_config = Mock(side_effect=lambda **values: values)
            piper_module = types.ModuleType("piper_tts")
            piper_module.PiperVoice = types.SimpleNamespace(load=load_voice)
            piper_module.SynthesisConfig = synthesis_config

            with (
                patch.object(tts, "_cmd_cache", ["__embedded__"]),
                patch.object(tts, "VOICES", {"ru": str(voice_path)}),
                patch.dict("sys.modules", {"piper_tts": piper_module}),
                patch("desktop.tts.subprocess.run") as run_subprocess,
            ):
                speaker = tts.TTS("ru")
                first_output = root / "first.wav"
                second_output = root / "second.wav"
                self.assertTrue(speaker.synthesize("Первая фраза.", str(first_output)))
                self.assertTrue(speaker.synthesize("Вторая фраза.", str(second_output)))

            load_voice.assert_called_once_with(str(voice_path))
            self.assertEqual(synthesis_config.call_count, 2)
            run_subprocess.assert_not_called()
            for output in (first_output, second_output):
                with wave.open(str(output), "rb") as wav_file:
                    self.assertEqual(wav_file.getframerate(), 16000)
                    self.assertEqual(wav_file.getnframes(), 64)


if __name__ == "__main__":
    unittest.main()
