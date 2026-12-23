from __future__ import annotations

import unittest

from agent_tools import WebToolError
from assistant_model import reasoning
from assistant_model.knowledge import answer_from_knowledge, fact_count
from desktop.skills import _is_atomic_step, try_skill


class KnowledgeTests(unittest.TestCase):
    def test_capitals_and_science(self) -> None:
        self.assertEqual(answer_from_knowledge("какая столица франции", "ru"), "Столица Франции — Париж.")
        self.assertEqual(answer_from_knowledge("capital of japan", "en"), "The capital of Japan is Tokyo.")
        self.assertIn("299 792", answer_from_knowledge("скорость света", "ru") or "")
        self.assertIn("Гвидо", answer_from_knowledge("кто создал python", "ru") or "")

    def test_unknown_and_non_factual_return_none(self) -> None:
        self.assertIsNone(answer_from_knowledge("что такое квантовая запутанность", "ru"))
        self.assertIsNone(answer_from_knowledge("какая погода", "ru"))
        self.assertIsNone(answer_from_knowledge("", "ru"))

    def test_fact_base_is_substantial(self) -> None:
        self.assertGreaterEqual(fact_count(), 140)


class PlannerTests(unittest.TestCase):
    def test_splits_compound_requests_into_atomic_steps(self) -> None:
        steps = reasoning.split_steps(
            "который час и какая сегодня дата", is_atomic=lambda part: True
        )
        self.assertEqual(steps, ["который час", "какая сегодня дата"])

    def test_rejects_splits_with_non_atomic_parts(self) -> None:
        self.assertIsNone(
            reasoning.split_steps(
                "привет и расскажи про смысл жизни вселенной",
                is_atomic=lambda part: part == "привет",
            )
        )
        self.assertIsNone(
            reasoning.split_steps("привет", is_atomic=lambda part: True)
        )

    def test_atomic_check_covers_local_mechanisms(self) -> None:
        self.assertTrue(_is_atomic_step("который час", "ru"))
        self.assertTrue(_is_atomic_step("какая столица франции", "ru"))
        self.assertTrue(_is_atomic_step("расскажи анекдот", "ru"))
        self.assertFalse(_is_atomic_step("блаблабла xyzzy", "ru"))


class CompoundSkillTests(unittest.TestCase):
    def test_time_and_date_are_combined(self) -> None:
        answer = try_skill("который час и какая сегодня дата", "ru")
        self.assertIsNotNone(answer)
        assert answer is not None
        self.assertIn("Сейчас ", answer)
        self.assertIn("Сегодня ", answer)

    def test_two_calculations_are_combined(self) -> None:
        answer = try_skill(
            "сколько будет 12 плюс 5 и сколько будет 20 процентов от 50", "ru"
        )
        self.assertEqual(answer, "Вот что я нашёл:\n1. Ответ: 17.\n2. Ответ: 10.")

    def test_knowledge_answers_without_network(self) -> None:
        self.assertEqual(
            try_skill("какая столица франции", "ru"), "Столица Франции — Париж."
        )
        self.assertEqual(
            try_skill("capital of japan", "en"), "The capital of Japan is Tokyo."
        )


class OnlineFallbackTests(unittest.TestCase):
    class OfflineTools:
        def invoke(self, name, arguments):
            raise WebToolError("no network")

    class FakeTools:
        def invoke(self, name, arguments):
            assert name == "web_search"
            return {
                "results": [
                    {
                        "title": "Бозон Хиггса",
                        "snippet": "Открыт в 2012 году.",
                        "url": "https://example.org/higgs",
                    }
                ]
            }

    def test_offline_factual_question_returns_none_not_a_guess(self) -> None:
        self.assertIsNone(
            try_skill("когда был открыт бозон Хиггса", "ru", tools=self.OfflineTools())
        )

    def test_online_factual_question_uses_web_search(self) -> None:
        answer = try_skill("когда был открыт бозон Хиггса", "ru", tools=self.FakeTools())
        self.assertIsNotNone(answer)
        assert answer is not None
        self.assertIn("Бозон Хиггса", answer)
        self.assertIn("https://example.org/higgs", answer)


if __name__ == "__main__":
    unittest.main()


class CompoundEdgeCaseTests(unittest.TestCase):
    def test_comma_and_connector_splits(self) -> None:
        answer = try_skill("который час, и какая сегодня дата", "ru")
        self.assertIsNotNone(answer)
        assert answer is not None
        self.assertIn("Сейчас ", answer)
        self.assertIn("Сегодня ", answer)

    def test_then_connector_splits(self) -> None:
        answer = try_skill("сначала который час, потом какая сегодня дата", "ru")
        self.assertIsNotNone(answer)
        assert answer is not None
        self.assertIn("Сейчас ", answer)
        self.assertIn("Сегодня ", answer)

    def test_non_atomic_compound_is_not_combined(self) -> None:
        # The plan is discarded when a part is not locally answerable;
        # at most the plain time regex may answer the first part.
        answer = try_skill("который час и расскажи про смысл жизни вселенной", "ru")
        self.assertTrue(answer is None or answer.startswith("Сейчас "))
        self.assertNotIn("Вот что я нашёл", answer or "")

    def test_single_command_is_not_planned(self) -> None:
        self.assertTrue(try_skill("который час", "ru").startswith("Сейчас "))
