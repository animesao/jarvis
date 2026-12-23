from __future__ import annotations

import subprocess
import unittest
from unittest.mock import MagicMock, patch

import desktop.skills as skills
import desktop.tts as tts_module
from desktop.tts import TTS, _system_engine


def _no_piper():
    return None


class SystemEngineDetectionTests(unittest.TestCase):
    def test_prefers_espeak_ng_with_jarvis_profile(self) -> None:
        def fake_which(name):
            return f"/usr/bin/{name}" if name == "espeak-ng" else None

        with patch.object(tts_module.shutil, "which", fake_which):
            engine = _system_engine("ru")
        self.assertEqual(
            engine,
            ("espeak-ng", ["/usr/bin/espeak-ng", "-v", "ru", "-p", "35", "-s", "155", "-a", "110"]),
        )

    def test_natural_profile_keeps_engine_defaults(self) -> None:
        with patch.object(tts_module.shutil, "which",
                          lambda name: "/usr/bin/espeak-ng" if name == "espeak-ng" else None):
            engine = _system_engine("ru", profile="natural")
        self.assertEqual(engine, ("espeak-ng", ["/usr/bin/espeak-ng", "-v", "ru"]))

    def test_falls_back_to_espeak(self) -> None:
        with patch.object(tts_module.shutil, "which",
                          lambda name: "/usr/bin/espeak" if name == "espeak" else None):
            engine = _system_engine("en")
        self.assertEqual(engine[0], "espeak")

    def test_none_when_no_engine(self) -> None:
        with patch.object(tts_module.shutil, "which", lambda name: None):
            self.assertIsNone(_system_engine("ru"))

    def test_tts_available_via_system_engine(self) -> None:
        with patch.object(tts_module, "_piper_command", _no_piper), \
             patch.object(tts_module.shutil, "which",
                          lambda name: "/usr/bin/espeak-ng" if name == "espeak-ng" else None):
            voice = TTS("ru")
        self.assertEqual(voice.engine, "espeak-ng")
        self.assertTrue(voice.available)

    def test_tts_unavailable_without_any_engine(self) -> None:
        with patch.object(tts_module, "_piper_command", _no_piper), \
             patch.object(tts_module.shutil, "which", lambda name: None):
            voice = TTS("ru")
        self.assertIsNone(voice.engine)
        self.assertFalse(voice.available)
        self.assertFalse(voice.speak("привет"))


class SpeakDispatchTests(unittest.TestCase):
    def test_speak_uses_espeak_argv(self) -> None:
        with patch.object(tts_module, "_piper_command", _no_piper), \
             patch.object(tts_module.shutil, "which",
                          lambda name: "/usr/bin/espeak-ng" if name == "espeak-ng" else None), \
             patch.object(tts_module.subprocess, "run") as run:
            voice = TTS("ru")
            self.assertTrue(voice.speak("привет мир"))
        args, _kwargs = run.call_args
        self.assertEqual(
            args[0],
            ["/usr/bin/espeak-ng", "-v", "ru", "-p", "35", "-s", "155", "-a", "110", "привет мир"],
        )

    def test_unknown_profile_falls_back_to_jarvis(self) -> None:
        with patch.object(tts_module, "_piper_command", _no_piper), \
             patch.object(tts_module.shutil, "which", lambda name: None):
            voice = TTS("ru", profile="robot-9000")
        self.assertEqual(voice.profile, "jarvis")

    def test_speak_failure_returns_false(self) -> None:
        with patch.object(tts_module, "_piper_command", _no_piper), \
             patch.object(tts_module.shutil, "which",
                          lambda name: "/usr/bin/espeak" if name == "espeak" else None), \
             patch.object(tts_module.subprocess, "run",
                          side_effect=subprocess.CalledProcessError(1, "espeak")):
            voice = TTS("en")
            self.assertFalse(voice.speak("hello"))

    def test_overlong_text_is_not_spoken(self) -> None:
        with patch.object(tts_module, "_piper_command", _no_piper), \
             patch.object(tts_module.shutil, "which",
                          lambda name: "/usr/bin/espeak" if name == "espeak" else None), \
             patch.object(tts_module.subprocess, "run") as run:
            voice = TTS("en")
            self.assertFalse(voice.speak("x" * (tts_module.MAX_SPEAK_CHARS + 1)))
        run.assert_not_called()


class VoiceSkillTests(unittest.TestCase):
    def test_speak_text_via_try_skill(self) -> None:
        fake_tts = MagicMock()
        fake_tts.speak.return_value = True
        with patch.object(tts_module, "TTS", return_value=fake_tts):
            answer = skills.try_skill("расскажи вслух программа", "ru")
        fake_tts.speak.assert_called_once_with("программа")
        self.assertIn("Говорю вслух", answer or "")

    def test_speak_text_unavailable(self) -> None:
        fake_tts = MagicMock()
        fake_tts.speak.return_value = False
        with patch.object(tts_module, "TTS", return_value=fake_tts):
            answer = skills.try_skill("озвучь окно", "ru")
        self.assertIn("голос недоступен", (answer or "").lower())

    def test_voice_status_reports_engine(self) -> None:
        fake_tts = MagicMock()
        fake_tts.engine = "espeak-ng"
        with patch.object(tts_module, "TTS", return_value=fake_tts):
            answer = skills.try_skill("какой у тебя голос", "ru")
        self.assertIn("espeak-ng", answer or "")

    def test_voice_status_reports_missing_engine(self) -> None:
        fake_tts = MagicMock()
        fake_tts.engine = None
        with patch.object(tts_module, "TTS", return_value=fake_tts):
            answer = skills.try_skill("работает ли озвучка", "ru")
        self.assertIn("недоступен", (answer or "").lower())


if __name__ == "__main__":
    unittest.main()
