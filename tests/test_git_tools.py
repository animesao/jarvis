from __future__ import annotations

import subprocess
import tempfile
import unittest
from pathlib import Path

from desktop.git_tools import GitToolError, GitTools


def _git(root: Path, *args: str) -> None:
    subprocess.run(
        ["git", *args], cwd=root, check=True, capture_output=True, text=True,
        env={"GIT_AUTHOR_NAME": "Test", "GIT_AUTHOR_EMAIL": "t@example.com",
             "GIT_COMMITTER_NAME": "Test", "GIT_COMMITTER_EMAIL": "t@example.com",
             "PATH": "/usr/bin:/bin:/usr/local/bin"},
    )


class GitToolsTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        _git(self.root, "init", "-q", "-b", "main")
        (self.root / "a.txt").write_text("one\n", encoding="utf-8")
        _git(self.root, "add", ".")
        _git(self.root, "commit", "-q", "-m", "first commit")
        (self.root / "a.txt").write_text("two\n", encoding="utf-8")
        (self.root / "new.txt").write_text("new\n", encoding="utf-8")
        self.tools = GitTools(self.root)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_status_reports_branch_and_changes(self) -> None:
        branch, changes = self.tools.status_short()
        self.assertEqual(branch, "main")
        self.assertTrue(any("a.txt" in line for line in changes))
        self.assertTrue(any("new.txt" in line for line in changes))

    def test_recent_commits(self) -> None:
        commits = self.tools.recent_commits(5)
        self.assertEqual(len(commits), 1)
        self.assertIn("first commit", commits[0])

    def test_commit_limit_validated(self) -> None:
        with self.assertRaises(GitToolError):
            self.tools.recent_commits(0)
        with self.assertRaises(GitToolError):
            self.tools.recent_commits(21)

    def test_invoke_dispatch(self) -> None:
        self.assertEqual(self.tools.invoke("git_log", {"limit": 1})["commits"][0].split()[-1], "commit")
        with self.assertRaises(GitToolError):
            self.tools.invoke("git_push", {})


if __name__ == "__main__":
    unittest.main()
