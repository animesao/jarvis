"""Local note storage for the offline ``remember`` skill.

Notes live in the user's config directory (``~/.config/JARVIS/notes.json``
on Linux, ``%APPDATA%/JARVIS/notes.json`` on Windows) — never in the
repository. The file is a plain JSON list of ``{key, text, updated}``
records and is written atomically so a crash cannot corrupt it.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path


def default_notes_path() -> Path:
    if os.name == "nt":
        base = Path(os.environ.get("APPDATA") or Path.home())
    else:
        base = Path(os.environ.get("XDG_CONFIG_HOME") or (Path.home() / ".config"))
    return base / "JARVIS" / "notes.json"


class NotesStore:
    def __init__(self, path: str | os.PathLike[str] | None = None) -> None:
        self.path = Path(path) if path is not None else default_notes_path()

    def _load(self) -> list[dict]:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return []
        if not isinstance(data, list):
            return []
        return [
            record
            for record in data
            if isinstance(record, dict)
            and isinstance(record.get("key"), str)
            and isinstance(record.get("text"), str)
        ]

    def _save(self, records: list[dict]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(dir=self.path.parent, suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(records, handle, ensure_ascii=False, indent=2)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_name, self.path)
        except BaseException:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise

    @staticmethod
    def _key(key: str) -> str:
        return " ".join(key.strip().lower().split())

    def remember(self, key: str, text: str) -> None:
        key = self._key(key)
        if not key or not text.strip():
            raise ValueError("a note needs both a key and text")
        records = self._load()
        records = [record for record in records if record["key"] != key]
        records.append(
            {
                "key": key,
                "text": text.strip(),
                "updated": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            }
        )
        self._save(records)

    def recall(self, key: str) -> str | None:
        key = self._key(key)
        for record in self._load():
            if record["key"] == key:
                return record["text"]
        return None

    def list_keys(self) -> list[str]:
        return sorted(record["key"] for record in self._load())

    def forget(self, key: str) -> bool:
        key = self._key(key)
        records = self._load()
        kept = [record for record in records if record["key"] != key]
        if len(kept) == len(records):
            return False
        self._save(kept)
        return True
