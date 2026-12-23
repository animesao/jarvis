from __future__ import annotations

import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import desktop.skills as skills
from desktop.git_tools import GitTools
from desktop.reminders import ReminderError, ReminderRegistry


def _git(root: Path, *args: str) -> None:
    subprocess.run(
        ["git", *args], cwd=root, check=True, capture_output=True, text=True,
        env={"GIT_AUTHOR_NAME": "Test", "GIT_AUTHOR_EMAIL": "t@example.com",
             "GIT_COMMITTER_NAME": "Test", "GIT_COMMITTER_EMAIL": "t@example.com",
             "PATH": "/usr/bin:/bin:/usr/local/bin"},
    )


class _FakeTimer:
    def __init__(self, delay, callback):
        self.delay = delay
        self.callback = callback
        self.started = False
        self.cancelled = False

    def start(self):
        self.started = True

    def cancel(self):
        self.cancelled = True


class ReminderRegistryTests(unittest.TestCase):
    def test_schedule_fire_and_list(self) -> None:
        made: list[_FakeTimer] = []

        def factory(delay, callback):
            timer = _FakeTimer(delay, callback)
            made.append(timer)
            return timer

        registry = ReminderRegistry(timer_factory=factory)
        fired: list[str] = []
        reminder_id = registry.schedule(300, "позвонить маме", fired.append)
        self.assertEqual(reminder_id, 1)
        self.assertTrue(made[0].started)
        self.assertEqual(made[0].delay, 300.0)
        listed = registry.list()
        self.assertEqual(len(listed), 1)
        self.assertEqual(listed[0]["text"], "позвонить маме")
        made[0].callback()
        self.assertEqual(fired, ["позвонить маме"])
        self.assertEqual(len(registry), 0)

    def test_delay_bounds(self) -> None:
        registry = ReminderRegistry(timer_factory=lambda d, c: _FakeTimer(d, c))
        with self.assertRaises(ReminderError):
            registry.schedule(0, "x", lambda text: None)
        with self.assertRaises(ReminderError):
            registry.schedule(25 * 3600, "x", lambda text: None)
        with self.assertRaises(ReminderError):
            registry.schedule(10, "  ", lambda text: None)

    def test_cancel(self) -> None:
        made: list[_FakeTimer] = []

        def factory(delay, callback):
            timer = _FakeTimer(delay, callback)
            made.append(timer)
            return timer

        registry = ReminderRegistry(timer_factory=factory)
        reminder_id = registry.schedule(60, "x", lambda text: None)
        self.assertTrue(registry.cancel(reminder_id))
        self.assertTrue(made[0].cancelled)
        self.assertFalse(registry.cancel(reminder_id))


class ReminderSkillTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.made: list[_FakeTimer] = []

        def factory(delay, callback):
            timer = _FakeTimer(delay, callback)
            self.made.append(timer)
            return timer

        self.registry = ReminderRegistry(timer_factory=factory)
        patcher = patch.object(skills, "_reminders", self.registry)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(self._tmp.cleanup)

    def test_remind_schedules_and_lists(self) -> None:
        answer = skills.try_skill("напомни через 5 минут позвонить маме", "ru")
        self.assertIn("позвонить маме", answer or "")
        self.assertEqual(self.made[0].delay, 300.0)
        listed = skills.try_skill("какие у меня напоминания", "ru")
        self.assertIn("позвонить маме", listed or "")

    def test_timer_schedules(self) -> None:
        answer = skills.try_skill("таймер на 10 минут", "ru")
        self.assertIn("Таймер запущен", answer or "")
        self.assertEqual(self.made[0].delay, 600.0)

    def test_remind_without_body_asks(self) -> None:
        answer = skills.try_skill("напомни через 10 минут", "ru")
        self.assertIn("Что напомнить", answer or "")


class GitSkillTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        _git(self.root, "init", "-q", "-b", "main")
        (self.root / "a.txt").write_text("one\n", encoding="utf-8")
        _git(self.root, "add", ".")
        _git(self.root, "commit", "-q", "-m", "first commit")
        patcher = patch.object(skills, "_git_tools", GitTools(self.root))
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(self._tmp.cleanup)

    def test_git_status_clean(self) -> None:
        answer = skills.try_skill("статус репозитория", "ru")
        self.assertIn("main", answer or "")
        self.assertIn("Изменений нет", answer or "")

    def test_git_log(self) -> None:
        answer = skills.try_skill("последние коммиты", "ru")
        self.assertIn("first commit", answer or "")


class RepeatSkillTests(unittest.TestCase):
    def setUp(self) -> None:
        self._old = skills._last_answer
        skills._last_answer = None
        self.addCleanup(setattr, skills, "_last_answer", self._old)

    def test_repeat_replays_last_answer(self) -> None:
        first = skills.try_skill("привет", "ru")
        self.assertEqual(first, "Здравствуйте, сэр.")
        self.assertEqual(skills.try_skill("повтори", "ru"), "Здравствуйте, сэр.")

    def test_repeat_without_history(self) -> None:
        self.assertIn("нечего повторять", (skills.try_skill("повтори", "ru") or "").lower())


if __name__ == "__main__":
    unittest.main()
