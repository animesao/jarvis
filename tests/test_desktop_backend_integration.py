from __future__ import annotations

import queue
import types
import unittest
from unittest.mock import patch

from ai_backends.contracts import BackendError, BackendStatus, ErrorCategory
from desktop.assistant import JarvisAssistant


class FakeBrain:
    def __init__(
        self, *, reply: str = "answer", error: BackendError | None = None
    ) -> None:
        self.reply_value = reply
        self.error = error
        self.requests: list[tuple[list[dict], str, str | None]] = []
        self.closed_conversations: list[str] = []
        self.status = BackendStatus(
            identity=error.backend if error else "native",
            state="not_ready" if error else "inference_ready",
            selected=True,
            available=True,
            initialized=error is None,
            model_identity="test-model",
            model_state="not_loaded" if error else "ready",
            model_ready=error is None,
            tokenizer_state="unavailable" if error else "ready",
            tokenizer_ready=error is None,
            inference_state="unavailable" if error else "ready",
            token_id_inference_ready=False,
            text_generation_ready=error is None,
            provider=None if error else "native",
            capabilities={"text_generation": error is None},
        )
        self.backend = "ollama" if self.status.identity == "python" else "native"

    def reply(self, messages, language=None, conversation_id=None):
        self.requests.append((messages, language, conversation_id))
        if self.error is not None:
            raise self.error
        return self.reply_value

    def close_conversation(self, conversation_id: str) -> None:
        self.closed_conversations.append(conversation_id)


class FakeRecognizer:
    def reset(self) -> None:
        pass


class DesktopBackendIntegrationTests(unittest.TestCase):
    def _assistant(
        self, brain: FakeBrain
    ) -> tuple[JarvisAssistant, list[str], list[str]]:
        assistant = object.__new__(JarvisAssistant)
        assistant.cfg = {"stop_words": [], "wake_words": []}
        assistant.log = lambda message: logs.append(message)
        assistant.lang = "en"
        assistant.state = "active"
        assistant._brain = brain
        assistant._rec = FakeRecognizer()
        assistant._utterance = ["hello jarvis"]
        assistant._history = []
        assistant._conversation_id = "desktop-test-conversation"
        assistant._last_activity = 0.0
        logs: list[str] = []
        spoken: list[str] = []
        assistant.say = lambda message: spoken.append(message)
        return assistant, logs, spoken

    def test_wake_word_announces_listening_and_pauses_mic_during_ack(self) -> None:
        assistant = object.__new__(JarvisAssistant)
        events: list[str] = []
        logs: list[str] = []
        spoken: list[str] = []
        notifications: list[tuple[str, bool]] = []

        class WakeMic:
            def stop(self) -> None:
                events.append("mic stopped")

            def start(self) -> None:
                events.append("mic restarted")

        assistant.cfg = {"wake_words": ["jarvis"]}
        assistant.lang = "en"
        assistant.state = "idle"
        assistant._rec = types.SimpleNamespace(
            feed=lambda _chunk: {"partial": "jarvis", "final": None},
            reset=lambda: events.append("recognizer reset"),
        )
        assistant._mic = WakeMic()
        assistant._q = queue.Queue()
        assistant._tts = types.SimpleNamespace(available=True)
        assistant._utterance = []
        assistant._last_activity = 0.0
        assistant.log = logs.append
        assistant.say = spoken.append
        assistant.set_notification_handler(
            lambda message, *, popup: notifications.append((message, popup))
        )

        with patch.object(assistant, "_beep") as beep:
            assistant._on_idle(b"wake-word audio")

        self.assertEqual(assistant.state, "active")
        self.assertEqual(spoken, ["I'm listening, sir. Go ahead."])
        self.assertEqual(notifications, [("I'm listening, sir.", True)])
        beep.assert_called_once_with(880, 120)
        self.assertEqual(events.count("mic stopped"), 1)
        self.assertEqual(events.count("mic restarted"), 1)

    def test_desktop_routes_native_reply_and_commits_history_only_on_success(
        self,
    ) -> None:
        brain = FakeBrain(reply="hello from native")
        assistant, _, spoken = self._assistant(brain)
        with patch("desktop.assistant.skills.try_skill", return_value=None):
            assistant._handle_utterance()
        self.assertEqual(spoken, ["hello from native"])
        self.assertEqual(
            assistant._history,
            [
                {"role": "user", "content": "hello jarvis"},
                {"role": "assistant", "content": "hello from native"},
            ],
        )
        self.assertEqual(brain.requests[0][2], "desktop-test-conversation")

    def test_native_not_ready_error_is_explicit_and_does_not_corrupt_history(
        self,
    ) -> None:
        brain = FakeBrain(
            error=BackendError(
                ErrorCategory.TOKENIZER_MISSING,
                "native",
                "bridge text capability is false",
            )
        )
        assistant, logs, spoken = self._assistant(brain)
        with patch("desktop.assistant.skills.try_skill", return_value=None):
            assistant._handle_utterance()
        self.assertEqual(assistant._history, [])
        self.assertEqual(len(spoken), 1)
        self.assertIn("tokenizer", spoken[0].lower())
        self.assertTrue(any("tokenizer_missing" in entry for entry in logs))

    def test_native_failure_is_reported_without_external_fallback(self) -> None:
        brain = FakeBrain(
            error=BackendError(
                ErrorCategory.INFERENCE_FAILURE,
                "native",
                "native diagnostic detail",
            )
        )
        assistant, logs, spoken = self._assistant(brain)
        with patch("desktop.assistant.skills.try_skill", return_value=None):
            assistant._handle_utterance()
        self.assertEqual(
            spoken,
            ["The AI backend could not complete the request."],
        )
        self.assertTrue(any("provider=native" in entry for entry in logs))
        self.assertEqual(assistant._history, [])

    def test_language_change_releases_native_conversation_session(self) -> None:
        brain = FakeBrain(
            error=BackendError(
                ErrorCategory.TOKENIZER_MISSING,
                "native",
                "not available",
            )
        )
        assistant, _, _ = self._assistant(brain)
        assistant.cfg = {"language": "en"}
        assistant._history = [{"role": "user", "content": "old"}]
        old_conversation = assistant._conversation_id
        assistant.state = "off"
        with patch("desktop.assistant.TTS", return_value=types.SimpleNamespace()):
            assistant.set_language("ru")
        self.assertEqual(brain.closed_conversations, [old_conversation])
        self.assertEqual(assistant._history, [])
        self.assertNotEqual(assistant._conversation_id, old_conversation)


if __name__ == "__main__":
    unittest.main()
