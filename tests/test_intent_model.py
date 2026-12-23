from __future__ import annotations

import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

from assistant_model.dataset import build_dataset
from assistant_model.model import IntentModel, evaluate, load_default, train
from assistant_model.train import split_dataset
from desktop.skills import try_skill

ROOT = Path(__file__).resolve().parents[1]


class DatasetTests(unittest.TestCase):
    def test_dataset_has_1000_plus_unique_utterances(self) -> None:
        dataset = build_dataset()
        self.assertGreaterEqual(len(dataset), 1000)
        self.assertEqual(len({text.lower() for text, _ in dataset}), len(dataset))

    def test_dataset_covers_many_intents_in_both_languages(self) -> None:
        dataset = build_dataset()
        intents = {intent for _, intent in dataset}
        self.assertGreaterEqual(len(intents), 35)
        cyrillic = [text for text, _ in dataset if any("\u0400" <= char <= "\u04ff" for char in text)]
        self.assertGreater(len(cyrillic), 400)
        self.assertGreater(len(dataset) - len(cyrillic), 300)

    def test_training_reaches_acceptable_held_out_accuracy(self) -> None:
        train_set, test_set = split_dataset(build_dataset())
        model = train(train_set)
        self.assertGreaterEqual(evaluate(model, test_set)["accuracy"], 0.85)


class ShippedModelTests(unittest.TestCase):
    def test_shipped_artifact_loads_and_reports_metrics(self) -> None:
        artifact = ROOT / "assistant_model" / "model.json"
        self.assertTrue(artifact.is_file())
        model = IntentModel.load(artifact)
        self.assertEqual(model.metrics.get("dataset_examples", 0) >= 1000, True)
        self.assertGreaterEqual(model.metrics.get("accuracy", 0.0), 0.85)

    def test_shipped_model_predicts_known_commands(self) -> None:
        model = load_default()
        self.assertIsNotNone(model)
        for text, expected in (
            ("привет", "greeting"),
            ("расскажи анекдот", "joke"),
            ("сколько будет 12 плюс 5", "math"),
            ("what time is it", "time"),
            ("переведи 20 градусов цельсия в фаренгейты", "convert_temperature"),
            ("кто ты", "who_am_i"),
            ("подбрось монетку", "coin_flip"),
        ):
            with self.subTest(text=text):
                prediction = model.predict(text)
                self.assertIsNotNone(prediction)
                self.assertEqual(prediction[0], expected)

    def test_unknown_text_falls_back_instead_of_guessing(self) -> None:
        model = load_default()
        self.assertIsNotNone(model)
        self.assertIsNone(model.predict("блаблабла xyzzy"))
        self.assertIsNone(model.predict("квантовая запутанность объясняет всё"))
        self.assertIsNone(model.predict(""))
        self.assertIsNone(model.predict("   "))

    def test_train_check_passes(self) -> None:
        result = subprocess.run(
            [sys.executable, "-m", "assistant_model.train", "--check"],
            capture_output=True, text=True, cwd=ROOT, timeout=60,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


class IntentSkillTests(unittest.TestCase):
    def test_greetings_and_identity(self) -> None:
        self.assertEqual(try_skill("привет", "ru"), "Здравствуйте, сэр.")
        self.assertEqual(try_skill("hello", "en"), "Hello, sir.")
        self.assertIn("Джарвис", try_skill("кто ты", "ru") or "")

    def test_math_and_percent(self) -> None:
        self.assertEqual(try_skill("сколько будет 12 плюс 5", "ru"), "Ответ: 17.")
        self.assertEqual(try_skill("what is 7 times 3", "en"), "The answer is 21.")
        self.assertEqual(try_skill("20 процентов от 50", "ru"), "Ответ: 10.")
        self.assertEqual(try_skill("what is 20 percent of 50", "en"), "The answer is 10.")

    def test_conversions_in_both_directions(self) -> None:
        self.assertEqual(try_skill("переведи 5 километров в мили", "ru"), "3.1069 миль.")
        self.assertEqual(try_skill("10 miles to kilometers", "en"), "16.0934 kilometers.")
        self.assertEqual(
            try_skill("переведи 20 градусов цельсия в фаренгейты", "ru"),
            "68° по Фаренгейту.",
        )
        self.assertEqual(
            try_skill("convert 68 fahrenheit to celsius", "en"),
            "20 degrees Celsius.",
        )
        self.assertEqual(try_skill("10 kg to pounds", "en"), "22.0462 pounds.")
        self.assertEqual(try_skill("convert 5 pounds to kilograms", "en"), "2.268 kilograms.")

    def test_random_and_coin_have_valid_shapes(self) -> None:
        self.assertRegex(try_skill("дай случайное число", "ru") or "", r"^Случайное число: \d+\.$")
        self.assertIn(try_skill("подбрось монетку", "ru") or "", {"Орел.", "Решка."})

    def test_rock_paper_scissors_requires_an_explicit_choice(self) -> None:
        self.assertEqual(
            try_skill("камень ножницы бумага", "ru"),
            "Выберите: камень, ножницы или бумага.",
        )
        answer = try_skill("я выбираю бумагу", "ru")
        self.assertIsNotNone(answer)
        assert answer is not None
        self.assertIn("Вы: бумага.", answer)

    def test_unknown_commands_still_fall_through(self) -> None:
        self.assertIsNone(try_skill("блаблабла xyzzy", "ru"))
        self.assertIsNone(try_skill("asdf qwer zxcv", "en"))


if __name__ == "__main__":
    unittest.main()
