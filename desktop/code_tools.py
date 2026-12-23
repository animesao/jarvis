"""Sandboxed coding tools for the local agent.

These tools let the assistant read, search and edit files inside the
project workspace and run the Python test suite — without a shell, a
network, or the ability to escape the workspace root. They are a
deliberate, narrow capability: no arbitrary command execution, no file
deletion, and writes are atomic and size-capped.

The web (read-only) tools live in :mod:`agent_tools`; this module is the
write/execute counterpart. Both are stdlib-only and CPU-only.
"""
from __future__ import annotations

import fnmatch
import fnmatch
import os
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping

MAX_FILE_BYTES = 262_144  # 256 KiB per read/write
MAX_LIST_RESULTS = 200
MAX_SEARCH_RESULTS = 100
MAX_SEARCH_LINE_CHARS = 300
TEST_TIMEOUT_SECONDS = 120

_SKIP_DIRS = {
    ".git", "__pycache__", ".venv", "venv", "node_modules", ".tox",
    ".pytest_cache", "build", "dist", "out", "target", ".mypy_cache",
    ".ruff_cache", ".next",
}

# Only these file types are searched by search_code; anything else is
# treated as binary/unknown and skipped.
_SEARCHABLE_SUFFIXES = {
    ".py", ".md", ".txt", ".json", ".toml", ".yml", ".yaml", ".cfg",
    ".ini", ".sh", ".c", ".h", ".cpp", ".hpp", ".rs", ".js", ".ts",
    ".css", ".html", ".xml", ".lock",
}

_MODULE_RE = re.compile(r"^tests(\.[A-Za-z_][A-Za-z0-9_]*)?$")


class CodingToolError(RuntimeError):
    """A safe, user-facing coding-tool failure."""


@dataclass(frozen=True)
class CommandResult:
    ok: bool
    returncode: int | None
    output: str
    truncated: bool


def _default_root() -> Path:
    """Repository root (directory containing VERSION), else the cwd."""
    for parent in Path(__file__).resolve().parents:
        if (parent / "VERSION").is_file():
            return parent
    return Path.cwd().resolve()


class CodeTools:
    """File and test tools confined to ``root``."""

    def __init__(self, root: str | os.PathLike[str] | None = None) -> None:
        self.root = Path(root).resolve() if root is not None else _default_root()

    # -- path safety -------------------------------------------------------

    def _resolve(self, relative: str) -> Path:
        if not isinstance(relative, str) or not relative.strip():
            raise CodingToolError("Укажите путь к файлу.")
        if "\x00" in relative:
            raise CodingToolError("Некорректный путь.")
        candidate = (self.root / relative).resolve()
        if candidate != self.root and not candidate.is_relative_to(self.root):
            raise CodingToolError("Путь выходит за пределы рабочего каталога.")
        return candidate

    def _relative(self, candidate: Path) -> str:
        return candidate.relative_to(self.root).as_posix()

    def _walk(self) -> Iterable[Path]:
        for path in sorted(self.root.rglob("*")):
            if any(part in _SKIP_DIRS for part in path.relative_to(self.root).parts):
                continue
            if path.is_file():
                yield path

    # -- read operations ---------------------------------------------------

    def read_file(self, relative: str, max_lines: int = 200) -> dict:
        path = self._resolve(relative)
        if not path.is_file():
            raise CodingToolError(f"Файл не найден: {relative}")
        if path.stat().st_size > MAX_FILE_BYTES:
            raise CodingToolError("Файл превышает лимит чтения (256 КБ).")
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError as error:
            raise CodingToolError(f"Не удалось прочитать файл: {error}") from error
        lines = text.splitlines()
        truncated = len(lines) > max_lines
        shown = lines[:max_lines]
        numbered = "\n".join(f"{i + 1}: {line}" for i, line in enumerate(shown))
        return {"path": self._relative(path), "text": numbered, "truncated": truncated}

    def list_files(self, pattern: str = "*") -> list[str]:
        if not isinstance(pattern, str) or not pattern.strip() or "\x00" in pattern:
            raise CodingToolError("Некорректный шаблон файлов.")
        if ".." in Path(pattern).parts:
            raise CodingToolError("Шаблон не должен выходить за пределы каталога.")
        found: list[str] = []
        for path in self._walk():
            relative = self._relative(path)
            if fnmatch.fnmatch(relative, pattern) or fnmatch.fnmatch(path.name, pattern):
                found.append(relative)
                if len(found) >= MAX_LIST_RESULTS:
                    break
        return found

    def search_code(self, needle: str, *, case_sensitive: bool = False) -> list[dict]:
        if not isinstance(needle, str) or not needle.strip():
            raise CodingToolError("Укажите, что искать в коде.")
        if len(needle) > 200:
            raise CodingToolError("Поисковый запрос длиннее 200 символов.")
        flag = 0 if case_sensitive else re.IGNORECASE
        hits: list[dict] = []
        for path in self._walk():
            if path.suffix.lower() not in _SEARCHABLE_SUFFIXES:
                continue
            try:
                if path.stat().st_size > MAX_FILE_BYTES:
                    continue
                text = path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            for index, line in enumerate(text.splitlines(), 1):
                if re.search(re.escape(needle), line, flags=flag):
                    hits.append({
                        "path": self._relative(path),
                        "line": index,
                        "text": line[:MAX_SEARCH_LINE_CHARS],
                    })
                    if len(hits) >= MAX_SEARCH_RESULTS:
                        return hits
        return hits

    # -- write operations --------------------------------------------------

    def _write_atomic(self, path: Path, content: str) -> None:
        if len(content.encode("utf-8")) > MAX_FILE_BYTES:
            raise CodingToolError("Содержимое превышает лимит записи (256 КБ).")
        if "\x00" in content:
            raise CodingToolError("Содержимое содержит недопустимые символы.")
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
                handle.write(content)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_name, path)
        except BaseException:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise

    def write_file(self, relative: str, content: str) -> dict:
        if not isinstance(content, str):
            raise CodingToolError("Содержимое должно быть текстом.")
        path = self._resolve(relative)
        try:
            self._write_atomic(path, content)
        except CodingToolError:
            raise
        except OSError as error:
            raise CodingToolError(f"Не удалось записать файл: {error}") from error
        return {"path": self._relative(path), "bytes_written": len(content.encode("utf-8"))}

    def patch_file(self, relative: str, old: str, new: str) -> dict:
        if not isinstance(old, str) or not old:
            raise CodingToolError("Укажите заменяемый текст.")
        if not isinstance(new, str):
            raise CodingToolError("Замена должна быть текстом.")
        path = self._resolve(relative)
        if not path.is_file():
            raise CodingToolError(f"Файл не найден: {relative}")
        try:
            text = path.read_text(encoding="utf-8")
        except OSError as error:
            raise CodingToolError(f"Не удалось прочитать файл: {error}") from error
        count = text.count(old)
        if count == 0:
            raise CodingToolError("Заменяемый текст не найден в файле.")
        if count > 1:
            raise CodingToolError(
                f"Заменяемый текст встречается {count} раз — уточните контекст."
            )
        try:
            self._write_atomic(path, text.replace(old, new, 1))
        except CodingToolError:
            raise
        except OSError as error:
            raise CodingToolError(f"Не удалось записать файл: {error}") from error
        return {"path": self._relative(path), "replaced": True}

    # -- execute (allowlisted only) ----------------------------------------

    def run_tests(self, module: str | None = None) -> CommandResult:
        command = [sys.executable, "-m", "unittest", "discover", "-s", "tests"]
        if module is not None:
            if not isinstance(module, str) or not _MODULE_RE.match(module):
                raise CodingToolError(
                    "Разрешён только запуск тестов из пакета tests "
                    "(например, tests.test_notes)."
                )
            command = [sys.executable, "-m", "unittest", module]
        try:
            completed = subprocess.run(
                command,
                cwd=self.root,
                capture_output=True,
                text=True,
                timeout=TEST_TIMEOUT_SECONDS,
            )
        except subprocess.TimeoutExpired as error:
            output = (error.stdout or "") + (error.stderr or "")
            if isinstance(output, bytes):
                output = output.decode("utf-8", errors="replace")
            return CommandResult(False, None, output[-2000:], bool(output) and len(output) > 2000)
        output = (completed.stdout or "") + (completed.stderr or "")
        truncated = len(output) > 2000
        return CommandResult(
            completed.returncode == 0,
            completed.returncode,
            output[-2000:],
            truncated,
        )

    # -- registry-style interface ------------------------------------------

    @staticmethod
    def schemas() -> list[dict]:
        return [
            {
                "name": "code_read_file",
                "description": "Read a text file inside the project workspace.",
                "permission": "read_only",
            },
            {
                "name": "code_list_files",
                "description": "List files in the workspace matching a glob pattern.",
                "permission": "read_only",
            },
            {
                "name": "code_search",
                "description": "Search workspace source files for a text needle.",
                "permission": "read_only",
            },
            {
                "name": "code_write_file",
                "description": "Create or overwrite a text file inside the workspace.",
                "permission": "write",
            },
            {
                "name": "code_patch_file",
                "description": "Replace one unique occurrence of text in a workspace file.",
                "permission": "write",
            },
            {
                "name": "code_run_tests",
                "description": "Run the allowlisted Python unittest suite.",
                "permission": "execute",
            },
        ]

    def invoke(self, name: str, arguments: Mapping[str, object]) -> dict:
        if not isinstance(arguments, Mapping):
            raise CodingToolError("Аргументы инструмента должны быть объектом.")
        if name == "code_read_file":
            if set(arguments) != {"path"}:
                raise CodingToolError("Неверные аргументы code_read_file.")
            return self.read_file(str(arguments["path"]))
        if name == "code_list_files":
            if set(arguments) - {"pattern"}:
                raise CodingToolError("Неверные аргументы code_list_files.")
            return {"files": self.list_files(str(arguments.get("pattern", "*")))}
        if name == "code_search":
            if set(arguments) != {"needle"}:
                raise CodingToolError("Неверные аргументы code_search.")
            return {"hits": self.search_code(str(arguments["needle"]))}
        if name == "code_write_file":
            if set(arguments) != {"path", "content"}:
                raise CodingToolError("Неверные аргументы code_write_file.")
            return self.write_file(str(arguments["path"]), str(arguments["content"]))
        if name == "code_patch_file":
            if set(arguments) != {"path", "old", "new"}:
                raise CodingToolError("Неверные аргументы code_patch_file.")
            return self.patch_file(
                str(arguments["path"]), str(arguments["old"]), str(arguments["new"])
            )
        if name == "code_run_tests":
            if set(arguments) - {"module"}:
                raise CodingToolError("Неверные аргументы code_run_tests.")
            module = arguments.get("module")
            result = self.run_tests(str(module) if module else None)
            return {
                "ok": result.ok,
                "returncode": result.returncode,
                "output": result.output,
                "truncated": result.truncated,
            }
        raise CodingToolError(f"Неизвестный инструмент: {name}")
