from __future__ import annotations

import unittest

import desktop.skills as skills
from assistant_model import dataset, model as intent_model


class LocalModelSkillsTests(unittest.TestCase):
    def test_dataset_phrases_are_not_corrupted(self) -> None:
        for phrases in dataset._EXTRA_PHRASES.values():
            for language in ("ru", "en"):
                for phrase in phrases.get(language, []):
                    self.assertNotIn("???", phrase)

    def test_shipped_intent_model_has_full_intent_set(self) -> None:
        m = intent_model.load_default()
        self.assertIsNotNone(m)
        assert m is not None
        self.assertEqual(len(m.intents), 57)
        self.assertEqual(m.predict("привет")[0], "greeting")
        self.assertEqual(m.predict("покажи файл brain.py")[0], "show_file")
        self.assertEqual(m.predict("запусти тесты")[0], "run_tests")

    def test_russian_diagnostic_skills_route_and_render(self) -> None:
        cases = (
            ("проанализируй проект", ("Проект J.A.R.V.I.S.", "intent-модель")),
            ("статус модели", ("Бэкенд:", "Модель:", "Генерация текста готова")),
            ("статус ядра", ("Сборка native runtime:", "Состояние runtime:")),
            ("проверь модель", ("Самопроверка: OK", "intent-model: OK")),
            ("протестируй модель", ("Самопроверка: OK", "intent-model: OK")),
            ("запусти свою модель", ("Запуск модели", "Состояние:")),
        )
        for phrase, expected in cases:
            with self.subTest(phrase=phrase):
                answer = skills.try_skill(phrase, "ru")
                self.assertIsInstance(answer, str)
                assert isinstance(answer, str)
                self.assertNotIn("???", answer)
                for fragment in expected:
                    self.assertIn(fragment, answer)


if __name__ == "__main__":
    unittest.main()
