"""Конечный автомат голосового ассистента.

  OFF     — прослушивание выключено (треем)
  IDLE    — слушает слово-триггер «Джарвис»
  ACTIVE  — принимает команды, пока не скажут «хватит» (или таймаут простоя)
"""
from __future__ import annotations

import os
import queue
import sys
import threading
import time
import uuid

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from ai_backends.contracts import BackendError  # noqa: E402
from brain import get_brain  # noqa: E402
from desktop import skills  # noqa: E402
from desktop.stt import Recognizer, find_word, normalize  # noqa: E402
from desktop.tts import TTS  # noqa: E402

_ASSETS = os.path.join(_ROOT, "assets")
VOSK_MODELS = {"ru": os.path.join(_ASSETS, "vosk-ru"), "en": os.path.join(_ASSETS, "vosk-en")}

_IDLE_TIMEOUT = 300      # простоя в ACTIVE → назад в IDLE, сек
_UTTERANCE_GAP = 1.0     # тишина, завершающая реплику, сек
_MAX_UTTERANCE = 12      # потолок одной реплики, сек


class JarvisAssistant:
    def __init__(self, config: dict, log=None, brain=None):
        self.cfg = config
        self.log = log or (lambda msg: print(f"[jarvis] {msg}", flush=True))
        self.state = "off"            # off | idle | active
        self.lang = config.get("language", "ru")

        self._brain = brain if brain is not None else get_brain()
        self._tts = TTS(self.lang, profile=self._voice_profile())
        self._rec: Recognizer | None = None
        self._mic = None
        self._audio_io = None
        self._q: queue.Queue[bytes] = queue.Queue()
        self._worker: threading.Thread | None = None
        self._history: list[dict] = []
        self._conversation_id = f"desktop-{uuid.uuid4().hex}"
        self._notification_handler = None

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

    @property
    def backend_label(self) -> str:
        status = self._brain.status
        identity = status.identity.upper()
        if status.provider:
            identity += f" / {status.provider}"
        return f"🧠 {identity} · {status.state.replace('_', ' ').upper()}"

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
            from desktop import audio_io

            self._audio_io = audio_io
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
        try:
            greeting = self.cfg.get("greeting") or (
                "Система онлайн. Слушаю вас, сэр."
                if self.lang == "ru" else "System online. Listening, sir."
            )
            self.say(greeting)
        except Exception as error:  # noqa: BLE001 - listening must not fail on voice
            self.log(f"⚠ приветствие недоступно: {type(error).__name__}")
        waiting = "Ожидаю слово «Джарвис»" if self.lang == "ru" else "Waiting for the wake word"
        self._notify_tray(waiting, popup=False)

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
        self._notify_tray("Прослушивание выключено" if self.lang == "ru" else "Listening stopped", popup=False)

    def set_language(self, lang: str) -> None:
        if lang == self.lang:
            return
        was_on = self.state != "off"
        if was_on:
            self.stop()
        self.lang = lang
        self.cfg["language"] = lang
        self._tts = TTS(lang, profile=self._voice_profile())
        try:
            self._brain.close_conversation(self._conversation_id)
        except BackendError as error:
            self.log(
                f"⚠ conversation close category={error.category.value}: "
                f"{error.diagnostic_message}"
            )
        self._history.clear()
        self._conversation_id = f"desktop-{uuid.uuid4().hex}"
        self.log(f"🌐 Язык: {lang.upper()}")
        if was_on:
            self.start()

    def _voice_profile(self) -> str:
        voice = self.cfg.get("voice")
        if isinstance(voice, dict) and voice.get("profile") in {"jarvis", "natural"}:
            return voice["profile"]
        return "jarvis"

    def _voice_auto_speak(self) -> bool:
        voice = self.cfg.get("voice")
        return not isinstance(voice, dict) or bool(voice.get("auto_speak", True))

    def say(self, text: str) -> None:
        """Озвучка с откатом в консоль, если голос недоступен."""
        self.log(f"💬 Джарвис: {text}")
        if not self._voice_auto_speak():
            return
        if not self._tts.speak(text):
            pass  # текст уже в логе

    def _beep(self, frequency: int, duration_ms: int) -> None:
        if self._audio_io is None:
            from desktop import audio_io

            self._audio_io = audio_io
        self._audio_io.beep(frequency, duration_ms)

    def set_notification_handler(self, handler) -> None:
        """Set an optional system-tray notification/update callback."""
        self._notification_handler = handler if callable(handler) else None

    def _notify_tray(self, message: str, *, popup: bool = False) -> None:
        handler = getattr(self, "_notification_handler", None)
        if handler is None:
            return
        try:
            handler(message, popup=popup)
        except Exception as error:  # noqa: BLE001 - a tray notification must not stop listening
            self.log(f"⚠ уведомление недоступно: {type(error).__name__}")

    def _drain_audio_queue(self) -> None:
        try:
            while True:
                self._q.get_nowait()
        except queue.Empty:
            pass

    def _announce_listening(self) -> None:
        """Notify the user and avoid transcribing Jarvis's own acknowledgement."""
        is_russian = self.lang == "ru"
        spoken = (
            "Слушаю вас, сэр. Можете задавать вопрос."
            if is_russian else "I'm listening, sir. Go ahead."
        )
        notice = "Слушаю вас, сэр." if is_russian else "I'm listening, sir."
        self.log(f"🔔 {notice}")
        self._notify_tray(notice, popup=True)

        mic = getattr(self, "_mic", None)
        mic_paused = mic is None
        if mic is not None:
            try:
                mic.stop()
                mic_paused = True
            except Exception as error:  # noqa: BLE001 - do not speak into a live microphone
                self.log(f"⚠ не удалось приостановить микрофон для подтверждения: {error}")

        if mic_paused:
            if hasattr(self, "_q"):
                self._drain_audio_queue()
            recognizer = getattr(self, "_rec", None)
            if recognizer is not None:
                recognizer.reset()
            try:
                self._beep(880, 120)
            except Exception as error:  # noqa: BLE001 - speech acknowledgement is still attempted
                self.log(f"⚠ сигнал активации недоступен: {type(error).__name__}")
            try:
                self.say(spoken)
            except Exception as error:  # noqa: BLE001 - do not lose the active state
                self.log(f"⚠ голосовое подтверждение недоступно: {type(error).__name__}")
        else:
            # Do not feed the assistant's own voice back into a live recognizer.
            self.log("⚠ голосовое подтверждение пропущено, чтобы избежать эха")

        if mic is not None and mic_paused and self._mic is mic and self.state == "active":
            try:
                mic.start()
                self._drain_audio_queue()
                if self._rec is not None:
                    self._rec.reset()
            except Exception as error:  # noqa: BLE001 - stop cleanly if capture cannot resume
                self.log(f"❌ микрофон не удалось возобновить: {error}")
                self._mic = None
                self.state = "off"
                self._notify_tray("Прослушивание выключено", popup=False)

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
                    waiting = "Снова жду слово «Джарвис»" if self.lang == "ru" else "Waiting for the wake word again"
                    self._notify_tray(waiting, popup=False)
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
            self.state = "active"
            self._last_activity = time.time()
            self._utterance = []
            self._rec.reset()
            self._announce_listening()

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
        self._beep(660, 120)
        self.state = "idle"
        self._utterance = []
        self._rec.reset()
        farewell = "Всего доброго, сэр." if self.lang == "ru" else "Goodbye, sir."
        self.say(farewell)
        self.log("🛑 Команда «хватит» — обратно в режим ожидания")
        waiting = "Ожидаю слово «Джарвис»" if self.lang == "ru" else "Waiting for the wake word"
        self._notify_tray(waiting, popup=False)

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

        # 2) Selected AI backend. Commit conversation state only after success.
        request_history = self._history + [{"role": "user", "content": text}]
        try:
            reply = self._brain.reply(
                request_history[-12:],
                language=self.lang,
                conversation_id=self._conversation_id,
            )
        except BackendError as error:
            execution = getattr(self._brain, "last_request", {})
            if not isinstance(execution, dict):
                execution = {}
            provider = execution.get("provider") or "native"
            self.log(
                f"⚠ backend={error.backend} provider={provider} "
                f"category={error.category.value}: {error.diagnostic_message}"
            )
            self.say(error.message_for(self.lang))
            self._last_activity = time.time()
            return
        except Exception as error:  # noqa: BLE001 - preserve the legacy spoken fallback
            fallback = ("Не удалось связаться с ядром, сэр." if self.lang == "ru"
                        else "I couldn't reach the core, sir.")
            self.log(f"⚠ brain: {error}")
            self.say(fallback)
            self._last_activity = time.time()
            return
        if reply:
            self._history = (request_history + [{"role": "assistant", "content": reply}])[-12:]
            self.say(reply)
        self._last_activity = time.time()
