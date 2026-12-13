"""Захват микрофона и воспроизведение звука (sounddevice/PortAudio)."""
from __future__ import annotations

import threading
import wave

import numpy as np

from desktop.platform_audio import prepare_portaudio_search_path

SAMPLE_RATE = 16000
BLOCK = 3200  # 200 мс

_play_lock = threading.Lock()


class Mic:
    """Стримовый микрофон 16 кГц, моно, int16. callback(bytes)."""

    def __init__(self, callback):
        self._callback = callback
        self._stream = None

    def start(self) -> None:
        if self._stream is not None:
            return
        prepare_portaudio_search_path()
        import sounddevice as sd

        self._stream = sd.InputStream(
            samplerate=SAMPLE_RATE,
            blocksize=BLOCK,
            channels=1,
            dtype="int16",
            callback=self._on,
        )
        self._stream.start()

    def _on(self, indata, frames, time_info, status) -> None:
        try:
            self._callback(bytes(indata))
        except Exception:  # noqa: BLE001 — не роняем поток аудио
            pass

    def stop(self) -> None:
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            finally:
                self._stream = None


def play_wav(path: str) -> None:
    """Воспроизведение WAV-файла (синхронно)."""
    prepare_portaudio_search_path()
    import sounddevice as sd

    with _play_lock:
        with wave.open(path, "rb") as w:
            rate = w.getframerate()
            data = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
        sd.play(data, rate)
        sd.wait()


def play_pcm(data: bytes, rate: int = SAMPLE_RATE) -> None:
    prepare_portaudio_search_path()
    import sounddevice as sd

    with _play_lock:
        sd.play(np.frombuffer(data, dtype=np.int16), rate)
        sd.wait()


def beep(freq: int = 880, ms: int = 140, volume: float = 0.25) -> None:
    """Короткий сигнал (приветствие/подтверждение) — генерится на лету."""
    prepare_portaudio_search_path()
    import sounddevice as sd

    n = int(SAMPLE_RATE * ms / 1000)
    t = np.linspace(0, ms / 1000, n, endpoint=False)
    wave_arr = (np.sin(2 * np.pi * freq * t) * volume * 32767).astype(np.int16)
    with _play_lock:
        sd.play(wave_arr, SAMPLE_RATE)
        sd.wait()
