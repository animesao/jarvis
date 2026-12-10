"""Конечный автомат голосового ассистента.

  OFF     — прослушивание выключено (треем)
  IDLE    — слушает слово-триггер «Джарвис»
  ACTIVE  — принимает команды, пока не скажут «хватит» (или таймаут простоя)
"""
from __future__ import annotations

import os
import queue
import re
import sys
import threading
import time

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from brain import get_brain  # noqa: E402
from desktop import audio_io, skills  # noqa: E402
from desktop.stt import Recognizer, find_word, normalize  # noqa: E402
from desktop.tts import TTS  # noqa: E402

_ASSETS = os.path.join(_ROOT, "assets")
VOSK_MODELS = {"ru": os.path.join(_ASSETS, "vosk-ru"), "en": os.path.join(_ASSETS, "vosk-en")}

_IDLE_TIMEOUT = 300      # простоя в ACTIVE → назад в IDLE, сек
_UTTERANCE_GAP = 1.0     # тишина, завершающая реплику, сек
_MAX_UTTERANCE = 12      # потолок одной реплики, сек


class JarvisAssistant:
    def __init__(self, config: dict, log=None):
        self.cfg = config
        self.log = log or (lambda msg: print(f"[jarvis] {msg}", flush=True))
        self.state = "off"            # off | idle | active
        self.lang = config.get("language", "ru")

        self._brain = get_brain()
        self._tts = TTS(self.lang)
        self._rec: Recognizer | None = None
        self._mic: audio_io.Mic | None = None
        self._q: queue.Queue[bytes] = queue.Queue()
        self._worker: threading.Thread | None = None
        self._history: list[dict] = []

        self._last_speech = 0.0
        self._utterance: list[str] = []
        self._last_activity = time.time()

    # ------------------------------------------------------------- управление
    @property
    def listening(self) -> bool:
        return self.state != "off"

    @property
    def active(self) -> bool:
        return self.state == "active"

    def start(self) -> None:
        if self.state != "off":
            return
        try:
            self._rec = Recognizer(VOSK_MODELS[self.lang])
        except Exception as e:  # noqa: BLE001
            self.log(f"❌ Нет модели vosk ({VOSK_MODELS[self.lang]}): {e}. "
                     f"Запустите: python setup_assets.py")
            return
        try:
            self._mic = audio_io.Mic(self._q.put)
            self._mic.start()
        except Exception as e:  # noqa: BLE001
            self.log(f"❌ Микрофон недоступен: {e}")
            self._rec = None
            return
        self.state = "idle"
        self._worker = threading.Thread(target=self._loop, daemon=True)
        self._worker.start()
        self.log("🎧 Прослушивание включено — скажите «Джарвис»")

    def stop(self) -> None:
        if self.state == "off":
            return
        self.state = "off"
        if self._mic:
            self._mic.stop()
            self._mic = None
        # вычищаем очередь, чтобы воркер завершился
        try:
            while True:
                self._q.get_nowait()
        except queue.Empty:
            pass
        self.log("⏸ Прослушивание выключено")

    def set_language(self, lang: str) -> None:
        if lang == self.lang:
            return
        was_on = self.state != "off"
        if was_on:
            self.stop()
        self.lang = lang
        self.cfg["language"] = lang
        self._tts = TTS(lang)
        self._history.clear()
        self.log(f"🌐 Язык: {lang.upper()}")
        if was_on:
            self.start()

    def say(self, text: str) -> None:
        """Озвучка с откатом в консоль, если Piper не установлен."""
        self.log(f"💬 Джарвис: {text}")
        if not self._tts.speak(text):
            pass  # текст уже в логе

    # --------------------------------------------------------------- цикл
    def _loop(self) -> None:
        while self.state != "off":
            try:
                chunk = self._q.get(timeout=0.5)
            except queue.Empty:
                # таймаут простоя в active
                if self.state == "active" and time.time() - self._last_activity > _IDLE_TIMEOUT:
                    self.state = "idle"
                    self.log("💤 Долго не было команд — снова слушаю триггер")
                continue
            if self.state == "off":
                break
            try:
                if self.state == "idle":
                    self._on_idle(chunk)
                else:
                    self._on_active(chunk)
            except Exception as e:  # noqa: BLE001
                self.log(f"⚠ ошибка цикла: {e}")

    # IDLE: ищем слово-триггер в partial
    def _on_idle(self, chunk: bytes) -> None:
        res = self._rec.feed(chunk)
        text = res["partial"] or res["final"] or ""
        if not text:
            return
        if find_word(text, self.cfg.get("wake_words", ["джарвис"])):
            audio_io.beep(880, 120)
            self.state = "active"
            self._last_activity = time.time()
            self._utterance = []
            self._rec.reset()
            self.log("🔔 Активация! Слушаю команду…")

    # ACTIVE: собираем реплику, ловим «хватит», иначе — в мозг
    def _on_active(self, chunk: bytes) -> None:
        res = self._rec.feed(chunk)
        partial, final = res["partial"], res["final"]

        # мгновенная реакция на стоп-слово даже по partial
        if partial and find_word(partial, self.cfg.get("stop_words", ["хватит"])):
            self._stop_active()
            return

        if partial:
            self._last_speech = time.time()

        if final is not None:
            self._last_activity = time.time()
            if final.strip():
                self._utterance.append(final.strip())
            # не обрабатываем сразу: фраза может продолжиться после паузы
            self._last_speech = time.time()
            return

        # тишина после сказанного → завершаем реплику
        if self._utterance and time.time() - self._last_speech > _UTTERANCE_GAP:
            self._handle_utterance()

    def _stop_active(self) -> None:
        audio_io.beep(660, 120)
        self.state = "idle"
        self._utterance = []
        self._rec.reset()
        farewell = "Всего доброго, сэр." if self.lang == "ru" else "Goodbye, sir."
        self.say(farewell)
        self.log("🛑 Команда «хватит» — обратно в режим ожидания")

    def _handle_utterance(self) -> None:
        text = " ".join(self._utterance).strip()
        self._utterance = []
        self._rec.reset()
        if not text:
            return

        # стоп-слово в конце реплики
        if find_word(text, self.cfg.get("stop_words", ["хватит"])):
            self._stop_active()
            return

        # срезаем слово-триггер с начала
        wake = find_word(text, self.cfg.get("wake_words", ["джарвис"]))
        if wake:
            idx = normalize(text).find(normalize(wake))
            if idx != -1:
                # убираем первое вхождение триггера
                parts = text.split()
                for i, w in enumerate(parts):
                    if normalize(w) == normalize(wake):
                        parts.pop(i)
                        break
                text = " ".join(parts).strip()

        if not text:
            # просто позвали «Джарвис» — отвечаем
            self.say("Слушаю вас, сэр." if self.lang == "ru" else "I'm listening, sir.")
            return

        self.log(f"🗣 Вы: {text}")

        # 1) локальные навыки
        answer = skills.try_skill(text, self.lang)
        if answer:
            self.say(answer)
            self._last_activity = time.time()
            return

        # 2) LLM
        self._history.append({"role": "user", "content": text})
        self._history = self._history[-12:]
        try:
            reply = self._brain.reply(self._history, language=self.lang)
        except Exception as e:  # noqa: BLE001
            reply = ("Не удалось связаться с ядром, сэр." if self.lang == "ru"
                     else "I couldn't reach the core, sir.")
            self.log(f"⚠ brain: {e}")
        if reply:
            self._history.append({"role": "assistant", "content": reply})
            self.say(reply)
        self._last_activity = time.time()
