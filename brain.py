"""J.A.R.V.I.S. application brain and single source of backend selection.

The default Python backend preserves the existing Ollama/Transformers provider
behavior. Native is an explicit experimental option and currently exposes token
IDs only; it cannot answer application text requests without tokenizer and
verified-production-model support. Desktop and web share this orchestration API.
"""

from __future__ import annotations

import json
import os
import sys
import threading
import time
from collections.abc import Iterable, Iterator
from dataclasses import replace

from ai_backends.contracts import BackendError, BackendStatus, ErrorCategory
from ai_backends.native_backend import NativeBackendAdapter
from ai_backends.python_backend import (
    PythonBackendAdapter,
    SYSTEM_PROMPTS as SYSTEM_PROMPTS,
)

_HERE = os.path.dirname(os.path.abspath(__file__))
CONFIG_PATH = os.path.join(_HERE, "config.json")


def _user_config_path() -> str:
    if os.name == "nt":
        base = os.environ.get("APPDATA") or os.path.expanduser("~")
    else:
        base = os.environ.get("XDG_CONFIG_HOME") or os.path.join(
            os.path.expanduser("~"), ".config"
        )
    return os.path.join(base, "JARVIS", "config.json")


def load_config() -> dict:
    path = _user_config_path() if getattr(sys, "frozen", False) else CONFIG_PATH
    if getattr(sys, "frozen", False) and not os.path.isfile(path):
        # Read the packaged defaults, but persist future changes in the user's
        # config directory (the installed application directory may be read-only).
        path = CONFIG_PATH
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def save_config(cfg: dict) -> None:
    path = _user_config_path() if getattr(sys, "frozen", False) else CONFIG_PATH
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)


class JarvisBrain:
    """Application orchestrator preserving the Python brain as the default backend."""

    _BACKEND_CHOICES = {"auto", "ollama", "transformers", "python", "native"}
    _PYTHON_PROVIDER_CHOICES = {"auto", "ollama", "transformers"}

    def __init__(
        self,
        config: dict | None = None,
        *,
        native_runtime_factory=None,
    ):
        self.config = config or load_config()
        self._lock = threading.RLock()
        self._native_runtime_factory = native_runtime_factory
        self._selected_identity, self._python_provider = self._resolve_selection(
            self.config
        )
        self._adapter = self._build_adapter(
            self._selected_identity, self._python_provider
        )
        self._last_error = None
        self._routing_ms = 0.0
        self._request_local = threading.local()

    @classmethod
    def _resolve_selection(cls, config: dict) -> tuple[str, str | None]:
        if not isinstance(config, dict):
            raise BackendError(
                ErrorCategory.CONFIGURATION_INVALID,
                "application",
                "config.json must contain a JSON object",
            )
        selected = config.get("backend", "auto")
        if not isinstance(selected, str) or selected not in cls._BACKEND_CHOICES:
            raise BackendError(
                ErrorCategory.CONFIGURATION_INVALID,
                "application",
                f"unsupported backend selection: {selected!r}",
            )
        if selected == "native":
            library = config.get("native_library", "")
            model_path = config.get("native_model_path", "")
            memory_limit = config.get("native_memory_limit_bytes", 0)
            if not isinstance(library, str) or "\0" in library:
                raise BackendError(
                    ErrorCategory.CONFIGURATION_INVALID,
                    "application",
                    "native_library must be a string path without NUL characters",
                )
            if not isinstance(model_path, str) or "\0" in model_path:
                raise BackendError(
                    ErrorCategory.CONFIGURATION_INVALID,
                    "application",
                    "native_model_path must be a string path without NUL characters",
                )
            if model_path.strip() and not os.path.isabs(os.path.expanduser(model_path)):
                raise BackendError(
                    ErrorCategory.CONFIGURATION_INVALID,
                    "application",
                    "native_model_path must be an absolute local path",
                )
            if (
                isinstance(memory_limit, bool)
                or not isinstance(memory_limit, int)
                or not 0 <= memory_limit <= (1 << 64) - 1
            ):
                raise BackendError(
                    ErrorCategory.CONFIGURATION_INVALID,
                    "application",
                    "native_memory_limit_bytes must be a nonnegative uint64 integer",
                )
            model_identity = config.get("native_model_id", "Qwen/Qwen3-0.6B")
            if not isinstance(model_identity, str) or not model_identity.strip():
                raise BackendError(
                    ErrorCategory.CONFIGURATION_INVALID,
                    "application",
                    "native_model_id must be a nonempty string",
                )
            return "native", None

        if selected == "python":
            provider = config.get("python_provider", "auto")
            if (
                not isinstance(provider, str)
                or provider not in cls._PYTHON_PROVIDER_CHOICES
            ):
                raise BackendError(
                    ErrorCategory.CONFIGURATION_INVALID,
                    "application",
                    "python_provider must be auto, ollama, or transformers",
                )
            return "python", provider
        if selected in {"auto", "ollama", "transformers"}:
            # Backwards-compatible provider values remain Python-backed; auto keeps
            # its Ollama-then-Transformers behavior without ever selecting Native.
            return "python", selected
        raise AssertionError("backend selection validation is incomplete")

    def _build_adapter(self, identity: str, provider: str | None):
        if identity == "native":
            return NativeBackendAdapter(
                self.config,
                runtime_factory=self._native_runtime_factory,
            )
        return PythonBackendAdapter(self.config, provider_preference=provider or "auto")

    @property
    def backend_identity(self) -> str:
        """Selected backend family, independent of its current readiness."""
        with self._lock:
            return self._selected_identity

    @property
    def backend(self) -> str | None:
        """Legacy provider label (Ollama/Transformers), or Native when selected."""
        with self._lock:
            adapter = self._adapter
            identity = self._selected_identity
        if identity == "native":
            return "native"
        return adapter.provider

    @property
    def ollama_url(self) -> str:
        """Backward-compatible view of the legacy local Ollama endpoint."""
        return self.config.get("ollama_url", "http://127.0.0.1:11434").rstrip("/")

    @property
    def loaded(self) -> bool:
        return self.status.text_generation_ready

    @property
    def loading(self) -> bool:
        with self._lock:
            adapter = self._adapter
        return bool(adapter.loading)

    @property
    def error(self) -> str | None:
        with self._lock:
            last_error = self._last_error
            adapter = self._adapter
        if last_error is not None:
            return last_error.diagnostic_message
        return adapter.error

    @property
    def status(self) -> BackendStatus:
        with self._lock:
            adapter = self._adapter
            identity = self._selected_identity
            routing_ms = self._routing_ms
        status = adapter.status(selected=True)
        timings = dict(status.timings_ms)
        timings["request_routing_last"] = routing_ms
        return replace(status, identity=identity, timings_ms=timings)

    @property
    def diagnostics(self) -> dict[str, object]:
        language = self.config.get("language", "ru")
        return self.status.as_dict(language if language in {"ru", "en"} else "en")

    @property
    def last_request(self) -> dict[str, str | None]:
        """Thread-local executor identity for accurately labeling web responses."""
        return {
            "backend_identity": getattr(self._request_local, "backend_identity", None),
            "provider": getattr(self._request_local, "provider", None),
        }

    def load(self) -> None:
        """Initialize the selected backend; Native never falls back to Python."""
        with self._lock:
            adapter = self._adapter
            identity = self._selected_identity
        try:
            adapter.initialize()
            if identity == "native":
                status = adapter.status(selected=True)
                if not status.text_generation_ready:
                    error = status._error or BackendError(
                        ErrorCategory.MODEL_NOT_READY,
                        "native",
                        "native backend is not ready for text generation",
                    )
                    raise error
            with self._lock:
                self._last_error = None
        except BackendError as error:
            with self._lock:
                self._last_error = error
            raise
        except Exception as error:  # noqa: BLE001 - boundary errors remain typed
            wrapped = BackendError(
                ErrorCategory.BACKEND_UNAVAILABLE,
                identity,
                str(error) or type(error).__name__,
            )
            with self._lock:
                self._last_error = wrapped
            raise wrapped from error

    def reply(
        self,
        messages: list[dict],
        language: str | None = None,
        conversation_id: str | None = None,
    ) -> str:
        """Generate one text reply using the selected backend and existing chat format."""
        language = language or self.config.get("language", "ru")
        if not isinstance(messages, list) or any(
            not isinstance(message, dict)
            or message.get("role") not in {"user", "assistant", "system"}
            or not isinstance(message.get("content"), str)
            for message in messages
        ):
            raise BackendError(
                ErrorCategory.INVALID_INPUT,
                self.backend_identity,
                "messages must contain role/content text objects",
            )
        route_started = time.perf_counter()
        with self._lock:
            adapter = self._adapter
            identity = self._selected_identity
        route_elapsed = (time.perf_counter() - route_started) * 1000.0
        with self._lock:
            self._routing_ms = route_elapsed
        self._request_local.backend_identity = identity
        self._request_local.provider = getattr(adapter, "provider", None)
        record_routing = getattr(adapter, "record_routing_time", None)
        if record_routing is not None:
            record_routing(route_elapsed)
        try:
            result = adapter.generate_reply(messages[-12:], language, conversation_id)
            self._request_local.provider = (
                getattr(adapter, "provider", None) or identity
            )
            with self._lock:
                self._last_error = None
            return result
        except BackendError as error:
            actual_provider = getattr(adapter, "provider", None)
            self._request_local.provider = (
                actual_provider
                if actual_provider is not None
                else ("native" if identity == "native" else None)
            )
            with self._lock:
                self._last_error = error
            raise
        except Exception as error:  # noqa: BLE001 - prevent raw provider details crossing APIs
            actual_provider = getattr(adapter, "provider", None)
            self._request_local.provider = (
                actual_provider
                if actual_provider is not None
                else ("native" if identity == "native" else None)
            )
            wrapped = BackendError(
                ErrorCategory.INFERENCE_FAILURE,
                identity,
                str(error) or type(error).__name__,
            )
            with self._lock:
                self._last_error = wrapped
            raise wrapped from error

    def select_backend(self, backend: str) -> None:
        """Switch backend explicitly and release all resources owned by the old one."""
        updated_config = dict(self.config)
        updated_config["backend"] = backend
        identity, provider = self._resolve_selection(updated_config)
        new_adapter = self._build_adapter(identity, provider)
        with self._lock:
            old_adapter = self._adapter
            old_adapter.close()
            self.config["backend"] = backend
            self._selected_identity = identity
            self._python_provider = provider
            self._adapter = new_adapter
            self._last_error = None
            self._routing_ms = 0.0

    def forward_token_ids(self, conversation_id: str, token_ids) -> object:
        """Explicit Native-only developer API; this is not text/chat generation."""
        with self._lock:
            adapter = self._adapter
            identity = self._selected_identity
        if identity != "native":
            raise BackendError(
                ErrorCategory.INFERENCE_UNAVAILABLE,
                identity,
                "token-ID inference is available only from the explicitly selected Native backend",
            )
        return adapter.forward_token_ids(conversation_id, token_ids)

    def generate_token_ids(
        self,
        prompt_token_ids,
        max_new_tokens: int,
        eos_token_id: int | None = None,
    ) -> list[int]:
        """Expose H2 greedy IDs only; never decode them into a chat response."""
        with self._lock:
            adapter = self._adapter
            identity = self._selected_identity
        if identity != "native":
            raise BackendError(
                ErrorCategory.INFERENCE_UNAVAILABLE,
                identity,
                "token-ID generation is available only from the explicitly selected Native backend",
            )
        return adapter.generate_token_ids(
            prompt_token_ids, max_new_tokens, eos_token_id
        )

    def stream_token_ids(
        self,
        request_id: str,
        prompt_token_ids: Iterable[int],
        max_new_tokens: int,
        eos_token_id: int | None = None,
        *,
        conversation_id: str | None = None,
    ) -> Iterator[int]:
        """Explicit Native-only token iterator; it never decodes application text."""
        with self._lock:
            adapter = self._adapter
            identity = self._selected_identity
        if identity != "native":
            raise BackendError(
                ErrorCategory.INFERENCE_UNAVAILABLE,
                identity,
                "incremental token-ID generation is available only from Native",
            )
        self._request_local.backend_identity = identity
        self._request_local.provider = "native"
        try:
            yield from adapter.stream_token_ids(
                request_id,
                prompt_token_ids,
                max_new_tokens,
                eos_token_id,
                conversation_id=conversation_id,
            )
            with self._lock:
                self._last_error = None
        except BackendError as error:
            with self._lock:
                self._last_error = error
            raise

    def cancel_request(self, request_id: str) -> bool:
        """Cancel one explicit Native token stream; Python chat is unchanged."""
        with self._lock:
            adapter = self._adapter
            identity = self._selected_identity
        if identity != "native":
            return False
        try:
            return adapter.cancel_request(request_id)
        except BackendError as error:
            with self._lock:
                self._last_error = error
            raise

    def close_conversation(self, conversation_id: str) -> None:
        with self._lock:
            adapter = self._adapter
        try:
            adapter.close_conversation(conversation_id)
        except BackendError as error:
            with self._lock:
                self._last_error = error
            raise

    def close(self) -> None:
        with self._lock:
            adapter = self._adapter
        adapter.close()


# Глобальный экземпляр для обоих фронтов
_brain: JarvisBrain | None = None
_brain_lock = threading.Lock()


def get_brain() -> JarvisBrain:
    global _brain
    with _brain_lock:
        if _brain is None:
            _brain = JarvisBrain()
        return _brain
