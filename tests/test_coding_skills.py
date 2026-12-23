from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import desktop.skills as skills
from desktop.code_tools import CodeTools


def _make_project(root: Path) -> None:
    (root / "app.py").write_text(
        "def greet():\n    return 'hello'\n", encoding="utf-8"
    )
    (root / "tests").mkdir()
    (root / "tests" / "test_ok.py").write_text(
        "import unittest\n\n\nclass OkTests(unittest.TestCase):\n"
        "    def test_value(self):\n        self.assertEqual(1 + 1, 2)\n",
        encoding="utf-8",
    )


class CodingSkillTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        _make_project(self.root)
        patcher = patch.object(skills, "_code_tools", CodeTools(self.root))
        patcher.start()
        self.addCleanup(patcher.stop)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_show_file_via_try_skill(self) -> None:
        answer = skills.try_skill("покажи файл app.py", "ru")
        self.assertIn("def greet():", answer or "")

    def test_search_code_via_try_skill(self) -> None:
        answer = skills.try_skill("найди в коде greet", "ru")
        self.assertIn("app.py:1", answer or "")

    def test_list_files_via_try_skill(self) -> None:
        answer = skills.try_skill("какие файлы в проекте", "ru")
        self.assertIn("app.py", answer or "")

    def test_run_tests_reports_pass(self) -> None:
        answer = skills.try_skill("запусти тесты", "ru")
        self.assertIn("Тесты пройдены", answer or "")

    def test_create_file_via_try_skill(self) -> None:
        answer = skills.try_skill("создай файл data.txt с текстом привет", "ru")
        self.assertIn("создан", answer or "")
        self.assertEqual((self.root / "data.txt").read_text(encoding="utf-8"), "привет")

    def test_patch_file_via_try_skill(self) -> None:
        answer = skills.try_skill(
            "в файле app.py замени 'hello' на 'hi'", "ru"
        )
        self.assertIn("исправлен", answer or "")
        self.assertIn("'hi'", (self.root / "app.py").read_text(encoding="utf-8"))

    def test_patch_ambiguous_is_refused(self) -> None:
        (self.root / "dup.py").write_text("x = 1\nx = 1\n", encoding="utf-8")
        answer = skills.try_skill("в файле dup.py замени x = 1 на x = 2", "ru")
        self.assertIn("встречается 2 раз", answer or "")
        self.assertEqual((self.root / "dup.py").read_text(encoding="utf-8"), "x = 1\nx = 1\n")


if __name__ == "__main__":
    unittest.main()
