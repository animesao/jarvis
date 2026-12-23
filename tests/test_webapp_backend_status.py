from __future__ import annotations

import json
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from unittest.mock import patch

from ai_backends.contracts import BackendError, BackendStatus, ErrorCategory
from ai_backends.native_backend import NativeBackendAdapter
from brain import JarvisBrain
import webapp.server as web_server


def _status(
    identity: str,
    *,
    state: str = "not_initialized",
    ready: bool = False,
    error: BackendError | None = None,
) -> BackendStatus:
    return BackendStatus(
        identity=identity,
        state=state,
        selected=True,
        available=True,
        initialized=ready,
        model_identity="test-model",
        model_state="ready" if ready else "not_loaded",
        model_ready=ready,
        tokenizer_state="ready" if ready else "unavailable",
        tokenizer_ready=ready,
        inference_state="ready" if ready else "unavailable",
        token_id_inference_ready=False,
        text_generation_ready=ready,
        provider=identity,
        error_category=error.category if error else None,
        capabilities={"text_generation": ready},
        timings_ms={"request_routing": 0.01},
        _error=error,
    )


class FakeBrain:
    def __init__(
        self, identity: str = "native", error: BackendError | None = None
    ) -> None:
        self.config = {"language": "en"}
        self.backend_identity = identity
        self.backend = identity
        self.status = _status(
            identity,
            state="ready" if error is None else "not_ready",
            ready=error is None,
            error=error,
        )
        self.loading = False
        self.error_to_raise = error
        self.requests: list[tuple[list[dict], str, str | None]] = []
        self.closed_conversations: list[str] = []

    def reply(self, messages, language=None, conversation_id=None):
        self.requests.append((messages, language, conversation_id))
        if self.error_to_raise is not None:
            raise self.error_to_raise
        return "test reply"

    def close_conversation(self, conversation_id: str) -> None:
        self.closed_conversations.append(conversation_id)


class WebBackendStatusTests(unittest.TestCase):
    def setUp(self) -> None:
        self.original_brain = web_server.brain
        self.fake_brain = FakeBrain()
        web_server.brain = self.fake_brain
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), web_server.Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.base_url = f"http://127.0.0.1:{self.server.server_port}"

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)
        web_server.brain = self.original_brain

    def _request(self, path: str, payload: dict | None = None):
        if payload is None:
            request = urllib.request.Request(f"{self.base_url}{path}")
        else:
            request = urllib.request.Request(
                f"{self.base_url}{path}",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
        try:
            with urllib.request.urlopen(request, timeout=2) as response:
                return response.status, json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as error:
            return error.code, json.loads(error.read().decode("utf-8"))

    def test_serves_preview_html_and_same_origin_ui_assets(self) -> None:
        with urllib.request.urlopen(f"{self.base_url}/", timeout=2) as response:
            self.assertEqual(response.status, 200)
            self.assertEqual(response.headers.get_content_type(), "text/html")
            html = response.read().decode("utf-8")
        self.assertIn('href="/static/app.css"', html)
        self.assertIn('src="/static/app.js"', html)
        self.assertIn("welcome-message", html)

        for path, expected_type, marker in (
            ("/static/app.css", "text/css", "@media (max-width: 780px)"),
            ("/static/app.js", "text/javascript", "fetch('/api/health'"),
        ):
            with urllib.request.urlopen(f"{self.base_url}{path}", timeout=2) as response:
                self.assertEqual(response.status, 200)
                self.assertEqual(response.headers.get_content_type(), expected_type)
                self.assertIn(marker, response.read().decode("utf-8"))

    def test_health_reports_native_backend_readiness(self) -> None:
        status, data = self._request("/api/health")
        self.assertEqual(status, 200)
        self.assertEqual(data["backend_identity"], "native")
        self.assertEqual(data["provider"], "native")
        self.assertEqual(data["status"], "ready")
        self.assertTrue(data["backend_status"]["text_generation_ready"])

        error = BackendError(
            ErrorCategory.TOKENIZER_MISSING,
            "native",
            "internal native capability string",
        )
        self.fake_brain = FakeBrain(identity="native", error=error)
        web_server.brain = self.fake_brain
        status, data = self._request("/api/health")
        self.assertEqual(status, 200)
        self.assertEqual(data["backend_identity"], "native")
        self.assertEqual(data["status"], "not_ready")
        self.assertEqual(data["error_category"], "tokenizer_missing")
        self.assertFalse(data["backend_status"]["text_generation_ready"])
        self.assertNotIn("internal native capability string", data["error"])

    def test_chat_routes_to_native_and_preserves_conversation_identity(self) -> None:
        payload = {
            "messages": [{"role": "user", "content": "Describe the history of the Roman empire"}],
            "language": "en",
            "conversation_id": "web-tab-42",
        }
        status, data = self._request("/api/chat", payload)
        self.assertEqual(status, 200)
        self.assertEqual(data["reply"], "test reply")
        self.assertEqual(data["executor"], "native")
        self.assertEqual(data["provider"], "native")
        self.assertEqual(self.fake_brain.requests[0][2], "web-tab-42")

    def test_chat_labels_the_native_executor(self) -> None:
        actual_brain = JarvisBrain({"backend": "native"})
        web_server.brain = actual_brain
        try:
            with (
                patch.object(
                    NativeBackendAdapter, "generate_reply", return_value="from native"
                ),
                patch("webapp.skills_shim.try_skill", return_value=None),
            ):
                status, data = self._request(
                    "/api/chat",
                    {
                        "messages": [{"role": "user", "content": "Describe the history of the Roman empire"}],
                        "language": "en",
                        "conversation_id": "web-native-check",
                    },
                )
        finally:
            actual_brain.close()
        self.assertEqual(status, 200)
        self.assertEqual(data["reply"], "from native")
        self.assertEqual(data["executor"], "native")
        self.assertEqual(data["selected_backend"], "native")
        self.assertEqual(data["provider"], "native")

    def test_error_response_identifies_native_without_fallback(self) -> None:
        actual_brain = JarvisBrain({"backend": "native"})
        web_server.brain = actual_brain
        try:
            with (
                patch.object(
                    NativeBackendAdapter,
                    "generate_reply",
                    side_effect=RuntimeError("native-private-detail"),
                ),
                patch("webapp.skills_shim.try_skill", return_value=None),
            ):
                status, data = self._request(
                    "/api/chat",
                    {
                        "messages": [{"role": "user", "content": "Describe the history of the Roman empire"}],
                        "language": "en",
                        "conversation_id": "web-native-error",
                    },
                )
        finally:
            actual_brain.close()
        self.assertEqual(status, 500)
        self.assertEqual(data["backend_identity"], "native")
        self.assertEqual(data["provider"], "native")
        self.assertNotIn("native-private-detail", data["error"])

    def test_native_failure_returns_safe_error_without_fallback_or_reply(self) -> None:
        self.fake_brain = FakeBrain(
            identity="native",
            error=BackendError(
                ErrorCategory.MODEL_MISSING,
                "native",
                "synthetic test path leaked only to diagnostic logs",
            ),
        )
        web_server.brain = self.fake_brain
        status, data = self._request(
            "/api/chat",
            {
                "messages": [{"role": "user", "content": "Describe the history of the Roman empire"}],
                "language": "en",
                "conversation_id": "web-tab-43",
            },
        )
        self.assertEqual(status, 503)
        self.assertEqual(data["error_category"], "model_missing")
        self.assertEqual(data["backend_identity"], "native")
        self.assertNotIn("reply", data)
        self.assertNotIn("synthetic test path", data["error"])

    def test_local_skill_executor_is_not_mislabeled_as_native(self) -> None:
        self.fake_brain = FakeBrain(identity="native")
        web_server.brain = self.fake_brain
        with patch("webapp.skills_shim.try_skill", return_value="local time"):
            status, data = self._request(
                "/api/chat",
                {
                    "messages": [{"role": "user", "content": "what time is it"}],
                    "language": "en",
                    "conversation_id": "web-tab-44",
                },
            )
        self.assertEqual(status, 200)
        self.assertEqual(data["executor"], "local_skill")
        self.assertEqual(data["selected_backend"], "native")
        self.assertIsNone(data["provider"])
        self.assertEqual(self.fake_brain.requests, [])

    def test_conversation_close_route_releases_owned_session(self) -> None:
        status, data = self._request(
            "/api/conversation/close", {"conversation_id": "web-tab-45"}
        )
        self.assertEqual(status, 200)
        self.assertTrue(data["closed"])
        self.assertEqual(self.fake_brain.closed_conversations, ["web-tab-45"])

    def test_invalid_chat_payload_is_rejected_before_backend_call(self) -> None:
        status, data = self._request(
            "/api/chat",
            {"messages": [{"role": "user", "content": 17}], "language": "en"},
        )
        self.assertEqual(status, 400)
        self.assertEqual(data["error_category"], "invalid_input")
        self.assertEqual(self.fake_brain.requests, [])


if __name__ == "__main__":
    unittest.main()
