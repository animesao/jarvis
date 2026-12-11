"""Non-blocking startup check against the latest published GitHub release."""
from __future__ import annotations

import json
import re
import sys
import threading
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

REPOSITORY = "animesao/jarvis"
LATEST_RELEASE_API = f"https://api.github.com/repos/{REPOSITORY}/releases/latest"
_VERSION_RE = re.compile(r"^v?(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)$")
_MAX_RESPONSE_BYTES = 128 * 1024


@dataclass(frozen=True)
class AvailableUpdate:
    """A newer stable release, with its trusted GitHub download page."""

    version: str
    tag_name: str
    url: str


def _resource_root() -> Path:
    if getattr(sys, "frozen", False):
        return Path(getattr(sys, "_MEIPASS"))
    return Path(__file__).resolve().parent.parent


def current_version() -> str:
    """Read the version shipped with the source tree or frozen app."""
    version_file = _resource_root() / "VERSION"
    version = version_file.read_text(encoding="utf-8").strip()
    if _parse_version(version) is None:
        raise ValueError(f"Invalid J.A.R.V.I.S. version in {version_file}")
    return version


def _parse_version(value: str) -> tuple[int, int, int] | None:
    if not isinstance(value, str) or len(value) > 64:
        return None
    match = _VERSION_RE.fullmatch(value)
    if not match:
        return None
    return tuple(int(part) for part in match.groups())


def check_for_update(version: str | None = None, timeout: float = 3.0) -> AvailableUpdate | None:
    """Return a newer release, or ``None`` when the installed version is current.

    Network, HTTP, and malformed-response errors are allowed to propagate so the
    caller can log them. The release tag is strictly validated, and the link is
    constructed from the fixed repository rather than trusting API-provided URLs.
    """
    installed_version = version or current_version()
    installed_parts = _parse_version(installed_version)
    if installed_parts is None:
        raise ValueError(f"Invalid installed version: {installed_version!r}")

    request = urllib.request.Request(
        LATEST_RELEASE_API,
        headers={
            "Accept": "application/vnd.github+json",
            "User-Agent": "JARVIS-desktop-update-checker",
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            payload = response.read(_MAX_RESPONSE_BYTES + 1)
    except urllib.error.HTTPError as error:
        if error.code == 404:  # no public release has been published yet
            error.close()
            return None
        raise
    if len(payload) > _MAX_RESPONSE_BYTES:
        raise ValueError("GitHub latest-release response exceeded the size limit")

    release = json.loads(payload.decode("utf-8"))
    if not isinstance(release, dict):
        raise ValueError("GitHub latest-release response was not an object")
    tag_name = release.get("tag_name")
    latest_parts = _parse_version(tag_name)
    if latest_parts is None or latest_parts <= installed_parts:
        return None

    latest = tag_name.removeprefix("v")
    return AvailableUpdate(
        version=latest,
        tag_name=tag_name,
        url=f"https://github.com/{REPOSITORY}/releases/tag/{tag_name}",
    )


def start_startup_update_check(language: str, log: Callable[[str], None]) -> threading.Thread:
    """Check in the background and show a full-screen notice only when needed."""
    def check() -> None:
        try:
            update = check_for_update()
        except Exception as error:  # noqa: BLE001 - updates must never block startup
            message = ("⚠ Не удалось проверить обновления." if language == "ru"
                       else "⚠ Could not check for updates.")
            log(f"{message} {error}")
            return
        if update is None:
            return

        message = (f"✨ Доступно обновление J.A.R.V.I.S. {update.version}."
                   if language == "ru"
                   else f"✨ J.A.R.V.I.S. {update.version} is available.")
        log(message)
        try:
            from desktop.update_notice import show_update_notice

            show_update_notice(update, language)
        except Exception as error:  # noqa: BLE001 - a notice must not stop the assistant
            log(f"⚠ Не удалось показать уведомление об обновлении: {error}")

    worker = threading.Thread(target=check, name="jarvis-update-check", daemon=True)
    worker.start()
    return worker
