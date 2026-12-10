"""Озвучка: Piper (piper-tts, офлайн) → WAV → воспроизведение."""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ASSETS = os.path.join(_ROOT, "assets")

VOICES = {
    "ru": os.path.join(ASSETS, "piper-voices", "ru_RU-irina-medium.onnx"),
    "en": os.path.join(ASSETS, "piper-voices", "en_US-lessac-medium.onnx"),
}

_cmd_cache: list | None = None


def _piper_command() -> list[str] | None:
    """Команда запуска Piper: pip-пакет piper-tts (предпочтительно)."""
    global _cmd_cache
    if _cmd_cache is not None:
        return _cmd_cache or None
    try:
        import piper  # noqa: F401  (пакет piper-tts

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


class TTS:
    def __init__(self, lang: str = "ru"):
        self.lang = lang
        self.available = _piper_command() is not None and os.path.exists(VOICES.get(lang, ""))

    def synthesize(self, text: str, out_path: str) -> bool:
        cmd = _piper_command()
        voice = VOICES.get(self.lang)
        if not cmd or not voice or not os.path.exists(voice):
            return False
        try:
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

    def speak(self, text: str) -> bool:
        """Синтез + воспроизведение. False, если Piper не установлен (режим text)."""
        if not text or not self.available:
            return False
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
