"""Распознавание речи: Vosk (офлайн) + нормализация текста для wake-word."""
from __future__ import annotations

import json
import os
import re


def normalize(text: str) -> str:
    """нижний регистр, ё→е, без пунктуации — для поиска слов."""
    t = text.lower().replace("ё", "е")
    t = re.sub(r"[^0-9a-zа-я ]+", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def _lev(a: str, b: str) -> int:
    if abs(len(a) - len(b)) > 1:
        return 2
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def find_word(text: str, candidates: list[str]) -> str | None:
    """Ищет слово-кандидат в тексте: подстрока или слово с опечаткой (distance ≤ 1)."""
    norm = normalize(text)
    if not norm:
        return None
    words = norm.split()
    for cand in candidates:
        c = normalize(cand)
        if not c:
            continue
        if c in norm.split() or c in norm.replace(" ", ""):
            return cand
        if len(c) >= 5:
            for wd in words:
                if _lev(wd, c) <= 1:
                    return cand
    return None


class Recognizer:
    """Обёртка над Vosk: потоковое распознавание, partial + финал по паузе."""

    def __init__(self, model_path: str):
        from vosk import KaldiRecognizer, Model, SetLogLevel

        # структура может быть вложенной: assets/vosk-ru/vosk-model-small-ru-0.22/...
        if not os.path.isdir(os.path.join(model_path, "am")):
            for name in sorted(os.listdir(model_path)):
                nested = os.path.join(model_path, name)
                if os.path.isdir(nested) and name.startswith("vosk-model"):
                    model_path = nested
                    break
        SetLogLevel(-1)
        self._KaldiRecognizer = KaldiRecognizer
        self.model = Model(model_path)
        self.rec = self._new()

    def _new(self):
        rec = self._KaldiRecognizer(self.model, 16000)
        rec.SetWords(False)
        return rec

    def feed(self, chunk: bytes) -> dict:
        """chunk: bytes (int16, 16 кГц). → {'partial': str, 'final': str|None}"""
        if self.rec.AcceptWaveform(chunk):
            text = json.loads(self.rec.Result())["text"]
            self.rec = self._new()
            return {"partial": "", "final": text}
        return {"partial": json.loads(self.rec.PartialResult())["partial"], "final": None}

    def reset(self) -> None:
        self.rec = self._new()
