from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from desktop.code_tools import CodeTools, CodingToolError


def _make_project(root: Path) -> None:
    (root / "pkg").mkdir()
    (root / "pkg" / "mod.py").write_text(
        "def greet():\n    return 'hello'\n\n\ndef value():\n    return 42\n",
        encoding="utf-8",
    )
    (root / "README.md").write_text("# Demo\n", encoding="utf-8")
    (root / "tests").mkdir()
    (root / "tests" / "test_ok.py").write_text(
        "import unittest\n\n\nclass OkTests(unittest.TestCase):\n"
        "    def test_value(self):\n        self.assertEqual(1 + 1, 2)\n",
        encoding="utf-8",
    )
    (root / "tests" / "test_bad.py").write_text(
        "import unittest\n\n\nclass BadTests(unittest.TestCase):\n"
        "    def test_broken(self):\n        self.assertEqual(1 + 1, 3)\n",
        encoding="utf-8",
    )


class CodeToolsTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        _make_project(self.root)
        self.tools = CodeTools(self.root)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_read_file_returns_numbered_lines(self) -> None:
        result = self.tools.read_file("pkg/mod.py")
        self.assertEqual(result["path"], "pkg/mod.py")
        self.assertIn("1: def greet():", result["text"])
        self.assertIn("6:     return 42", result["text"])
        self.assertFalse(result["truncated"])

    def test_paths_cannot_escape_root(self) -> None:
        with self.assertRaises(CodingToolError):
            self.tools.read_file("../outside.txt")
        with self.assertRaises(CodingToolError):
            self.tools.read_file(str(self.root.parent / "outside.txt"))
        with self.assertRaises(CodingToolError):
            self.tools.write_file("../evil.py", "x = 1\n")
        with self.assertRaises(CodingToolError):
            self.tools.list_files("../*")

    def test_list_files_respects_skip_dirs_and_pattern(self) -> None:
        files = self.tools.list_files("*.py")
        self.assertIn("pkg/mod.py", files)
        self.assertIn("tests/test_ok.py", files)
        self.assertTrue(all(f.endswith(".py") for f in files))

    def test_search_code_finds_hits_case_insensitive(self) -> None:
        hits = self.tools.search_code("RETURN 42")
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0]["path"], "pkg/mod.py")
        self.assertEqual(hits[0]["line"], 6)
        self.assertEqual(self.tools.search_code("no-such-needle"), [])

    def test_write_then_read_roundtrip(self) -> None:
        self.tools.write_file("notes/new.txt", "first line\nsecond line\n")
        result = self.tools.read_file("notes/new.txt")
        self.assertIn("1: first line", result["text"])

    def test_patch_requires_unique_match(self) -> None:
        with self.assertRaises(CodingToolError):
            self.tools.patch_file("pkg/mod.py", "return", "yield")
        with self.assertRaises(CodingToolError):
            self.tools.patch_file("pkg/mod.py", "no such text", "x")
        result = self.tools.patch_file("pkg/mod.py", "return 42", "return 43")
        self.assertTrue(result["replaced"])
        self.assertIn("return 43", self.tools.read_file("pkg/mod.py")["text"])

    def test_run_tests_module_allowlist(self) -> None:
        self.assertTrue(self.tools.run_tests("tests.test_ok").ok)
        self.assertFalse(self.tools.run_tests("tests.test_bad").ok)
        with self.assertRaises(CodingToolError):
            self.tools.run_tests("os")
        with self.assertRaises(CodingToolError):
            self.tools.run_tests("tests.test_ok; rm -rf /")

    def test_run_tests_default_suite_reports_failure(self) -> None:
        result = self.tools.run_tests()
        self.assertFalse(result.ok)
        self.assertIn("FAILED", result.output)

    def test_invoke_dispatch(self) -> None:
        self.assertEqual(
            self.tools.invoke("code_search", {"needle": "def greet"})["hits"][0]["path"],
            "pkg/mod.py",
        )
        with self.assertRaises(CodingToolError):
            self.tools.invoke("code_read_file", {"path": "pkg/mod.py", "extra": 1})
        with self.assertRaises(CodingToolError):
            self.tools.invoke("unknown_tool", {})


if __name__ == "__main__":
    unittest.main()
