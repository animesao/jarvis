from __future__ import annotations

import io
import json
import types
import unittest
import urllib.error
from unittest.mock import Mock, patch

from desktop import update_checker


class FakeResponse:
    def __init__(self, payload: dict) -> None:
        self._stream = io.BytesIO(json.dumps(payload).encode("utf-8"))

    def __enter__(self) -> FakeResponse:
        return self

    def __exit__(self, *_args) -> None:
        pass

    def read(self, size: int = -1) -> bytes:
        return self._stream.read(size)


class UpdateCheckerTests(unittest.TestCase):
    def test_newer_release_returns_fixed_github_link_and_sends_api_headers(self) -> None:
        response = FakeResponse({
            "tag_name": "v0.2.0",
            "html_url": "https://attacker.example/download",
        })
        with patch.object(update_checker.urllib.request, "urlopen", return_value=response) as open_url:
            update = update_checker.check_for_update("0.1.9", timeout=1.25)

        self.assertIsNotNone(update)
        assert update is not None
        self.assertEqual(update.version, "0.2.0")
        self.assertEqual(update.tag_name, "v0.2.0")
        self.assertEqual(update.url, "https://github.com/animesao/jarvis/releases/tag/v0.2.0")
        request = open_url.call_args.args[0]
        self.assertEqual(request.full_url, update_checker.LATEST_RELEASE_API)
        self.assertEqual(request.get_header("User-agent"), "JARVIS-desktop-update-checker")
        self.assertEqual(open_url.call_args.kwargs["timeout"], 1.25)

    def test_equal_or_older_release_does_not_trigger_notice(self) -> None:
        for latest in ("v0.1.0", "v0.0.9"):
            with self.subTest(latest=latest):
                response = FakeResponse({"tag_name": latest})
                with patch.object(update_checker.urllib.request, "urlopen", return_value=response):
                    self.assertIsNone(update_checker.check_for_update("0.1.0"))

    def test_missing_public_release_is_not_reported_as_a_startup_error(self) -> None:
        response = io.BytesIO(b"no releases")
        missing_release = urllib.error.HTTPError(
            update_checker.LATEST_RELEASE_API, 404, "Not Found", {}, response
        )
        with patch.object(
            update_checker.urllib.request, "urlopen", side_effect=missing_release
        ):
            self.assertIsNone(update_checker.check_for_update("0.1.0"))
        self.assertTrue(response.closed)

    def test_malformed_release_tag_is_ignored_and_bad_local_version_fails(self) -> None:
        for tag in ("main", "v0.2.0-rc.1", "v01.2.3", "https://evil.example"):
            with self.subTest(tag=tag):
                response = FakeResponse({"tag_name": tag})
                with patch.object(update_checker.urllib.request, "urlopen", return_value=response):
                    self.assertIsNone(update_checker.check_for_update("0.1.0"))

        with patch.object(update_checker.urllib.request, "urlopen") as open_url:
            with self.assertRaisesRegex(ValueError, "Invalid installed version"):
                update_checker.check_for_update("development")
            open_url.assert_not_called()

    def test_unexpected_response_and_network_errors_are_reported(self) -> None:
        with patch.object(update_checker.urllib.request, "urlopen", return_value=FakeResponse([])):
            with self.assertRaisesRegex(ValueError, "not an object"):
                update_checker.check_for_update("0.1.0")

        with patch.object(
            update_checker.urllib.request, "urlopen", side_effect=TimeoutError("offline")
        ):
            with self.assertRaisesRegex(TimeoutError, "offline"):
                update_checker.check_for_update("0.1.0")

    def test_startup_check_shows_notice_in_background_when_update_exists(self) -> None:
        update = update_checker.AvailableUpdate(
            "0.2.0", "v0.2.0", "https://github.com/animesao/jarvis/releases/tag/v0.2.0"
        )
        show_notice = Mock()
        notice_module = types.ModuleType("desktop.update_notice")
        notice_module.show_update_notice = show_notice
        logs: list[str] = []
        with (
            patch.object(update_checker, "check_for_update", return_value=update),
            patch.dict("sys.modules", {"desktop.update_notice": notice_module}),
        ):
            worker = update_checker.start_startup_update_check("ru", logs.append)
            worker.join(timeout=2)

        self.assertFalse(worker.is_alive())
        show_notice.assert_called_once_with(update, "ru")
        self.assertTrue(any("0.2.0" in message for message in logs))

    def test_current_version_is_read_from_the_shared_version_file(self) -> None:
        self.assertEqual(update_checker.current_version(), "0.1.0")


if __name__ == "__main__":
    unittest.main()
