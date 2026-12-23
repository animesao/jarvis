from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import desktop.skills as skills
from desktop.notes import NotesStore


class NotesStoreTests(unittest.TestCase):
    def test_remember_recall_list_forget_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store = NotesStore(Path(directory) / "notes.json")
            self.assertIsNone(store.recall("coffee"))
            store.remember("Coffee", "I like cappuccino")
            self.assertEqual(store.recall("coffee"), "I like cappuccino")
            self.assertEqual(store.list_keys(), ["coffee"])
            store.remember("coffee", "I like espresso")
            self.assertEqual(store.recall("COFFEE"), "I like espresso")
            self.assertEqual(store.list_keys(), ["coffee"])
            self.assertTrue(store.forget("coffee"))
            self.assertFalse(store.forget("coffee"))
            self.assertIsNone(store.recall("coffee"))

    def test_store_persists_and_survives_corrupt_file(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "notes.json"
            NotesStore(path).remember("weather", "rain tomorrow")
            self.assertEqual(NotesStore(path).recall("weather"), "rain tomorrow")
            path.write_text("not json", encoding="utf-8")
            self.assertEqual(NotesStore(path).list_keys(), [])


class NotesSkillTests(unittest.TestCase):
    def test_remember_then_recall_then_forget_via_try_skill(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(
                skills, "_notes_store", NotesStore(Path(directory) / "notes.json")
            ):
                self.assertEqual(
                    skills.try_skill("запомни про кофе, что я люблю капучино", "ru"),
                    "Запомнил про «кофе».",
                )
                self.assertEqual(
                    skills.try_skill("что я говорил про кофе", "ru"),
                    "Про «кофе»: я люблю капучино",
                )
                self.assertEqual(
                    skills.try_skill("какие у тебя заметки", "ru"),
                    "Заметки: кофе.",
                )
                self.assertEqual(
                    skills.try_skill("забудь про кофе", "ru"),
                    "Забыл про «кофе».",
                )
                self.assertEqual(
                    skills.try_skill("что я говорил про кофе", "ru"),
                    "Не нашёл заметки про «кофе».",
                )


if __name__ == "__main__":
    unittest.main()
