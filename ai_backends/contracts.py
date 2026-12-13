"""Shared contracts and safe application-level errors for AI backends."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Mapping, Protocol, Sequence


class ErrorCategory(str, Enum):
    CONFIGURATION_INVALID = "configuration_invalid"
    BACKEND_UNAVAILABLE = "backend_unavailable"
    RUNTIME_LIBRARY_MISSING = "runtime_library_missing"
    ABI_MISMATCH = "abi_mismatch"
    MODEL_CONFIGURATION_UNAVAILABLE = "model_configuration_unavailable"
    MODEL_MISSING = "model_missing"
    CHECKPOINT_INVALID = "checkpoint_invalid"
    MODEL_NOT_READY = "model_not_ready"
    TOKENIZER_MISSING = "tokenizer_missing"
    INFERENCE_UNAVAILABLE = "inference_unavailable"
    INVALID_INPUT = "invalid_input"
    CONTEXT_OVERFLOW = "context_overflow"
    INFERENCE_FAILURE = "inference_failure"
    SESSION_FAILURE = "session_failure"
    REQUEST_CANCELLED = "request_cancelled"
    OPERATION_IN_PROGRESS = "operation_in_progress"
    RESOURCE_EXHAUSTION = "resource_exhaustion"
    INTERNAL_ERROR = "internal_error"


_PUBLIC_MESSAGES: dict[ErrorCategory, tuple[str, str]] = {
    ErrorCategory.CONFIGURATION_INVALID: (
        "Backend configuration is invalid. Choose Python, Native, auto, Ollama, or Transformers.",
        "Настройка бэкенда некорректна. Выберите Python, Native, auto, Ollama или Transformers.",
    ),
    ErrorCategory.BACKEND_UNAVAILABLE: (
        "The selected AI backend is unavailable.",
        "Выбранный AI-бэкенд недоступен.",
    ),
    ErrorCategory.RUNTIME_LIBRARY_MISSING: (
        "The native runtime library was not found. Configure native_library or "
        "JARVIS_NATIVE_LIBRARY.",
        "Библиотека нативного runtime не найдена. Укажите native_library или "
        "JARVIS_NATIVE_LIBRARY.",
    ),
    ErrorCategory.ABI_MISMATCH: (
        "The native runtime ABI is incompatible with this application.",
        "ABI нативного runtime несовместим с приложением.",
    ),
    ErrorCategory.MODEL_CONFIGURATION_UNAVAILABLE: (
        "No native model checkpoint is configured. Set native_model_path to a local checkpoint.",
        "Путь к нативной модели не настроен. Укажите native_model_path для локального checkpoint.",
    ),
    ErrorCategory.MODEL_MISSING: (
        "The configured native model checkpoint was not found.",
        "Настроенный checkpoint нативной модели не найден.",
    ),
    ErrorCategory.CHECKPOINT_INVALID: (
        "The configured native checkpoint is invalid or unsupported.",
        "Настроенный нативный checkpoint повреждён или не поддерживается.",
    ),
    ErrorCategory.MODEL_NOT_READY: (
        "No verified production Qwen3-0.6B model is ready for text generation.",
        "Проверенная production-модель Qwen3-0.6B не готова к генерации текста.",
    ),
    ErrorCategory.TOKENIZER_MISSING: (
        "Native text generation is unavailable: tokenizer integration and text decoding "
        "are not exposed by the current native API.",
        "Нативная генерация текста недоступна: текущий native API не предоставляет "
        "интеграцию токенизатора и декодирование текста.",
    ),
    ErrorCategory.INFERENCE_UNAVAILABLE: (
        "The selected backend does not provide the inference capability required by this request.",
        "Выбранный бэкенд не предоставляет необходимую для запроса возможность inference.",
    ),
    ErrorCategory.INVALID_INPUT: (
        "The request contains invalid input.",
        "Запрос содержит некорректные данные.",
    ),
    ErrorCategory.CONTEXT_OVERFLOW: (
        "The request exceeds the model context limit.",
        "Запрос превышает допустимую длину контекста модели.",
    ),
    ErrorCategory.INFERENCE_FAILURE: (
        "The AI backend could not complete the request.",
        "AI-бэкенд не смог выполнить запрос.",
    ),
    ErrorCategory.SESSION_FAILURE: (
        "The inference session is no longer available. Start a new conversation.",
        "Сессия inference больше недоступна. Начните новый разговор.",
    ),
    ErrorCategory.REQUEST_CANCELLED: (
        "The native token-generation request was cancelled.",
        "Запрос нативной генерации токенов отменён.",
    ),
    ErrorCategory.OPERATION_IN_PROGRESS: (
        "Another token poll is already in progress for this generation request.",
        "Для этого запроса генерации уже выполняется другой опрос токена.",
    ),
    ErrorCategory.RESOURCE_EXHAUSTION: (
        "The backend ran out of available memory or another required resource.",
        "Бэкенду не хватило памяти или другого необходимого ресурса.",
    ),
    ErrorCategory.INTERNAL_ERROR: (
        "The AI backend encountered an internal error.",
        "Во внутренней работе AI-бэкенда произошла ошибка.",
    ),
}


class BackendError(RuntimeError):
    """Safe user-facing error with a separate diagnostic detail for local logs."""

    def __init__(
        self,
        category: ErrorCategory,
        backend: str,
        diagnostic_message: str = "",
        *,
        public_message: str | None = None,
    ) -> None:
        self.category = ErrorCategory(category)
        self.backend = backend
        self.diagnostic_message = diagnostic_message or self.category.value
        self._public_message = public_message
        super().__init__(self.message_for("en"))

    def message_for(self, language: str | None = None) -> str:
        if self._public_message is not None:
            return self._public_message
        english, russian = _PUBLIC_MESSAGES[self.category]
        return russian if language == "ru" else english


@dataclass(frozen=True)
class BackendStatus:
    """Sanitized, serializable readiness and capability snapshot."""

    identity: str
    state: str
    selected: bool
    available: bool
    initialized: bool
    model_identity: str | None
    model_state: str
    model_ready: bool
    tokenizer_state: str
    tokenizer_ready: bool
    inference_state: str
    token_id_inference_ready: bool
    text_generation_ready: bool
    provider: str | None = None
    error_category: ErrorCategory | None = None
    capabilities: Mapping[str, object] = field(default_factory=dict)
    timings_ms: Mapping[str, float] = field(default_factory=dict)
    runtime_diagnostics: Mapping[str, object] = field(default_factory=dict)
    _error: BackendError | None = field(default=None, repr=False, compare=False)

    @property
    def error_message(self) -> str | None:
        return self._error.message_for("en") if self._error else None

    def as_dict(self, language: str | None = None) -> dict[str, object]:
        return {
            "identity": self.identity,
            "selected": self.selected,
            "state": self.state,
            "available": self.available,
            "initialized": self.initialized,
            "provider": self.provider,
            "model_identity": self.model_identity,
            "model_state": self.model_state,
            "model_ready": self.model_ready,
            "tokenizer_state": self.tokenizer_state,
            "tokenizer_ready": self.tokenizer_ready,
            "inference_state": self.inference_state,
            "token_id_inference_ready": self.token_id_inference_ready,
            "text_generation_ready": self.text_generation_ready,
            "capabilities": dict(self.capabilities),
            "error_category": self.error_category.value
            if self.error_category
            else None,
            "error": self._error.message_for(language) if self._error else None,
            "timings_ms": dict(self.timings_ms),
            "runtime_diagnostics": dict(self.runtime_diagnostics),
        }


class AIBackend(Protocol):
    """Text-request backend contract; optional token-ID APIs remain backend-specific."""

    identity: str

    def initialize(self) -> None: ...

    def generate_reply(
        self,
        messages: Sequence[dict[str, str]],
        language: str,
        conversation_id: str | None = None,
    ) -> str: ...

    def status(self, *, selected: bool = False) -> BackendStatus: ...

    def close_conversation(self, conversation_id: str) -> None: ...

    def close(self) -> None: ...
