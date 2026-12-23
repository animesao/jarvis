"""Озвучка: Piper (офлайн, предпочтительно) → системные голоса → текст.

Движки выбираются по доступности, без скачивания ассетов:

1. **Piper** — локальные модели ``assets/piper-voices/*.onnx`` (см.
   ``setup_assets.py``); синтезирует WAV, который играет ``audio_io``.
2. **espeak-ng / espeak** — системный синтезатор (Linux), ставится через
   пакетный менеджер, весов не требует.
3. **say** — встроенный голос macOS.
4. **SAPI** — встроенный голос Windows через PowerShell.

Если ни один движок недоступен, ``speak`` возвращает ``False`` и вызывающий
код откатывается в текстовый режим (как и раньше). Распознавание речи —
``desktop/stt.py`` (Vosk).
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import wave

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ASSETS = os.path.join(_ROOT, "assets")

VOICES = {
    "ru": os.path.join(ASSETS, "piper-voices", "ru_RU-denis-medium.onnx"),
    "en": os.path.join(ASSETS, "piper-voices", "en_US-joe-medium.onnx"),
}

MAX_SPEAK_CHARS = 2000

_cmd_cache: list | None = None


def _piper_command() -> list[str] | None:
    """Piper package, or the classic standalone binary as a fallback."""
    global _cmd_cache
    if _cmd_cache is not None:
        return _cmd_cache or None
    try:
        import piper_tts  # noqa: F401

        # A frozen bundle has no separate Python interpreter to launch. Its
        # bundled Piper library is called in-process by TTS.synthesize().
        _cmd_cache = ["__embedded__"] if getattr(sys, "frozen", False) else [
            sys.executable, "-m", "piper"
        ]
        return _cmd_cache
    except Exception:  # noqa: BLE001
        pass
    try:
        import piper  # noqa: F401  (compatibility with older piper-tts releases)

        _cmd_cache = [sys.executable, "-m", "piper"]
        return _cmd_cache
    except Exception:  # noqa: BLE001
        pass
    # запасной вариант — классический бинарник в assets/piper
    exe = os.path.join(ASSETS, "piper", "piper.exe" if os.name == "nt" else "piper")
    if os.path.exists(exe):
        _cmd_cache = [exe]
        return _cmd_cache
    _cmd_cache = []
    return None


#: Voice profiles. ``jarvis`` is the Iron-Man-style robot voice: low
#: pitch, measured pace, British voice when the platform offers one.
#: ``natural`` keeps the engine defaults. Piper uses its own model voice,
#: so the profile only shapes the system engines' prosody.
PROFILES = {"jarvis", "natural"}

_british_voice_cache: str | None | object = object()  # sentinel = unprobed


def _british_say_voice() -> str | None:
    """A British ``say`` voice (Daniel/George/Ryan) if installed, else None."""
    global _british_voice_cache
    if _british_voice_cache is not object():
        return _british_voice_cache  # type: ignore[return-value]
    _british_voice_cache = None
    try:
        output = subprocess.run(
            ["say", "-v", "?"], capture_output=True, text=True, timeout=10, check=True
        ).stdout
    except Exception:  # noqa: BLE001
        return None
    for candidate in ("Daniel", "George", "Ryan", "Arthur", "Fred"):
        if any(f"\t{candidate}" in line or line.startswith(candidate)
               for line in output.splitlines()):
            _british_voice_cache = candidate
            break
    return _british_voice_cache  # type: ignore[return-value]


def _system_engine(lang: str, profile: str = "jarvis") -> tuple[str, list[str]] | None:
    """First available system voice engine, or ``None``.

    Returns ``(name, argv prefix)``; the text is appended as the final
    argument (never through a shell). Piper is checked by the caller.
    """
    for binary in ("espeak-ng", "espeak"):
        path = shutil.which(binary)
        if path:
            argv = [path]
            if lang in {"ru", "en"}:
                argv += ["-v", lang]
            if profile == "jarvis":
                # Low pitch, measured pace, strong amplitude: the robot voice.
                argv += ["-p", "35", "-s", "155", "-a", "110"]
            return binary, argv
    if sys.platform == "darwin" and shutil.which("say"):
        argv = ["say"]
        if profile == "jarvis":
            argv += ["-r", "170"]
            voice = _british_say_voice() if lang == "en" else None
            if voice:
                argv += ["-v", voice]
        return "say", argv
    if os.name == "nt" and shutil.which("powershell"):
        return "sapi", [
            "powershell", "-NoProfile", "-NonInteractive", "-Command", "-",
        ]
    return None


class TTS:
    def __init__(self, lang: str = "ru", profile: str = "jarvis"):
        self.lang = lang
        self.profile = profile if profile in PROFILES else "jarvis"
        self._voice_model = None
        self.engine: str | None = None
        if _piper_command() is not None and os.path.exists(VOICES.get(lang, "")):
            self.engine = "piper"
        else:
            detected = _system_engine(lang, self.profile)
            if detected is not None:
                self.engine = detected[0]
        self.available = self.engine is not None

    def synthesize(self, text: str, out_path: str) -> bool:
        """Piper synthesis to a WAV file (used by the Piper engine only)."""
        cmd = _piper_command()
        voice = VOICES.get(self.lang)
        if not cmd or not voice or not os.path.exists(voice):
            return False
        try:
            if cmd == ["__embedded__"]:
                from piper_tts import PiperVoice, SynthesisConfig

                if self._voice_model is None:
                    self._voice_model = PiperVoice.load(voice)
                with wave.open(out_path, "wb") as wav_file:
                    self._voice_model.synthesize_wav(
                        text,
                        wav_file,
                        SynthesisConfig(sentence_silence=0.25),
                    )
            else:
                subprocess.run(
                    [*cmd, "-m", voice, "-f", out_path, "--sentence-silence", "0.25"],
                    input=text.encode("utf-8"),
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=120,
                    check=True,
                )
            return os.path.exists(out_path) and os.path.getsize(out_path) > 44
        except Exception:  # noqa: BLE001
            return False

    def _speak_system(self, text: str) -> bool:
        detected = _system_engine(self.lang, self.profile)
        if detected is None:
            return False
        name, argv = detected
        try:
            if name == "sapi":
                rate = -1 if self.profile == "jarvis" else 0
                script = (
                    "Add-Type -AssemblyName System.Speech; "
                    "$speech = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
                    f"$speech.Rate = {rate}; $speech.Volume = 100; "
                    "$speech.Speak([Console]::In.ReadToEnd())"
                )
                subprocess.run(
                    [*argv, script],
                    input=text.encode("utf-8"),
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=120,
                    check=True,
                )
            else:
                subprocess.run(
                    [*argv, text],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=120,
                    check=True,
                )
            return True
        except Exception:  # noqa: BLE001
            return False

    def speak(self, text: str) -> bool:
        """Озвучить текст. False, если голос недоступен (режим text)."""
        if not text or not self.available or len(text) > MAX_SPEAK_CHARS:
            return False
        if self.engine == "piper":
            from . import audio_io

            fd, path = tempfile.mkstemp(suffix=".wav", prefix="jarvis_tts_")
            os.close(fd)
            try:
                if not self.synthesize(text, path):
                    return False
                audio_io.play_wav(path)
                return True
            finally:
                try:
                    os.remove(path)
                except OSError:
                    pass
        return self._speak_system(text)
