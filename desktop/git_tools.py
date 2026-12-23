"""Read-only Git tools for the local agent.

Only three allowlisted, side-effect-free commands are possible:
``git status --short``, ``git log --oneline`` and
``git branch --show-current``. No commits, no checkouts, no network.
The repository root defaults to the directory containing ``VERSION``.
"""
from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import Mapping

GIT_TIMEOUT_SECONDS = 15
MAX_COMMITS = 20


class GitToolError(RuntimeError):
    """A safe, user-facing Git tool failure."""


def _default_root() -> Path:
    for parent in Path(__file__).resolve().parents:
        if (parent / "VERSION").is_file():
            return parent
    return Path.cwd().resolve()


class GitTools:
    def __init__(self, root: str | os.PathLike[str] | None = None) -> None:
        self.root = Path(root).resolve() if root is not None else _default_root()

    def _run(self, *args: str) -> str:
        try:
            completed = subprocess.run(
                ["git", *args],
                cwd=self.root,
                capture_output=True,
                text=True,
                timeout=GIT_TIMEOUT_SECONDS,
            )
        except subprocess.TimeoutExpired as error:
            raise GitToolError("Git не ответил вовремя.") from error
        except OSError as error:
            raise GitToolError(f"Git недоступен: {error}") from error
        if completed.returncode != 0:
            detail = (completed.stderr or completed.stdout or "").strip().splitlines()
            raise GitToolError(detail[0] if detail else "Команда git завершилась с ошибкой.")
        return completed.stdout

    def status_short(self) -> tuple[str, list[str]]:
        """Return ``(branch, changed lines)``; an empty list means clean."""
        branch = self._run("branch", "--show-current").strip()
        output = self._run("status", "--short").strip()
        return branch, output.splitlines() if output else []

    def recent_commits(self, limit: int = 5) -> list[str]:
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= MAX_COMMITS:
            raise GitToolError(f"Число коммитов должно быть от 1 до {MAX_COMMITS}.")
        output = self._run("log", f"-n{limit}", "--oneline").strip()
        return output.splitlines() if output else []

    @staticmethod
    def schemas() -> list[dict]:
        return [
            {
                "name": "git_status",
                "description": "Show the current branch and changed files (read-only).",
                "permission": "read_only",
            },
            {
                "name": "git_log",
                "description": "Show recent commit summaries (read-only).",
                "permission": "read_only",
            },
        ]

    def invoke(self, name: str, arguments: Mapping[str, object]) -> dict:
        if not isinstance(arguments, Mapping):
            raise GitToolError("Аргументы инструмента должны быть объектом.")
        if name == "git_status":
            if arguments:
                raise GitToolError("Неверные аргументы git_status.")
            branch, changes = self.status_short()
            return {"branch": branch, "changes": changes}
        if name == "git_log":
            if set(arguments) - {"limit"}:
                raise GitToolError("Неверные аргументы git_log.")
            limit = arguments.get("limit", 5)
            return {"commits": self.recent_commits(limit)}
        raise GitToolError(f"Неизвестный инструмент: {name}")
