"""Local reminders and timers.

A reminder is a ``threading.Timer`` whose callback fires ``on_fire(text)``
after a bounded delay. Nothing leaves the machine; the default callback
in ``desktop/skills.py`` speaks the reminder through the voice engine
and falls back to silence when no engine is available. The timer
factory is injectable for deterministic tests.
"""
from __future__ import annotations

import threading
import time
from typing import Callable

MAX_DELAY_SECONDS = 24 * 60 * 60  # 24 hours


class ReminderError(ValueError):
    """Invalid reminder request."""


class ReminderRegistry:
    def __init__(self, timer_factory: Callable[..., threading.Timer] | None = None) -> None:
        self._timer_factory = timer_factory or threading.Timer
        self._lock = threading.Lock()
        self._next_id = 1
        self._timers: dict[int, threading.Timer] = {}
        self._deadlines: dict[int, float] = {}
        self._texts: dict[int, str] = {}

    def schedule(
        self,
        delay_seconds: float,
        text: str,
        on_fire: Callable[[str], None],
    ) -> int:
        if isinstance(delay_seconds, bool) or not isinstance(delay_seconds, (int, float)):
            raise ReminderError("Задержка должна быть числом.")
        if not 0 < delay_seconds <= MAX_DELAY_SECONDS:
            raise ReminderError("Задержка должна быть от 1 секунды до 24 часов.")
        if not isinstance(text, str) or not text.strip():
            raise ReminderError("Укажите, о чём напомнить.")
        with self._lock:
            reminder_id = self._next_id
            self._next_id += 1
            timer = self._timer_factory(
                float(delay_seconds),
                lambda: self._fire(reminder_id, on_fire),
            )
            self._timers[reminder_id] = timer
            self._deadlines[reminder_id] = time.monotonic() + float(delay_seconds)
            self._texts[reminder_id] = text.strip()
        timer.start()
        return reminder_id

    def _fire(self, reminder_id: int, on_fire: Callable[[str], None]) -> None:
        with self._lock:
            text = self._texts.pop(reminder_id, None)
            self._timers.pop(reminder_id, None)
            self._deadlines.pop(reminder_id, None)
        if text:
            try:
                on_fire(text)
            except Exception:  # noqa: BLE001 - a broken callback must not kill the timer thread
                pass

    def list(self) -> list[dict]:
        now = time.monotonic()
        with self._lock:
            return [
                {
                    "id": reminder_id,
                    "text": self._texts[reminder_id],
                    "seconds_left": max(0, round(self._deadlines[reminder_id] - now)),
                }
                for reminder_id in sorted(self._timers)
            ]

    def cancel(self, reminder_id: int) -> bool:
        with self._lock:
            timer = self._timers.pop(reminder_id, None)
            self._deadlines.pop(reminder_id, None)
            self._texts.pop(reminder_id, None)
        if timer is None:
            return False
        timer.cancel()
        return True

    def __len__(self) -> int:
        with self._lock:
            return len(self._timers)
