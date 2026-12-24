"""ctypes bridge for the bundled J.A.R.V.I.S. native Qwen3 C ABI.

The application uses only this inference runtime. The library is loaded from an
explicit local path, ``JARVIS_NATIVE_LIBRARY``, or beside this bridge in the
packaged application; unrelated system libraries and external inference services
are never selected. Model and tokenizer assets must be local and pass the native
readiness/provenance gates. This module never builds or downloads artifacts.
"""

from __future__ import annotations

import ctypes
import json
import os
import sys
import threading
import weakref
from pathlib import Path
from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Sequence


RUNTIME_ABI_VERSION = 1
INFERENCE_API_VERSION = 1

_STATUS_OK = 0
_STATUS_INVALID_ARGUMENT = 1
_STATUS_ABI_MISMATCH = 2
_STATUS_OUT_OF_MEMORY = 3
_STATUS_INTERNAL_ERROR = 4
_STATUS_BUFFER_TOO_SMALL = 5
_STATUS_MODEL_NOT_READY = 6
_STATUS_MODEL_ALREADY_LOADED = 7
_STATUS_MODEL_LOAD_FAILED = 8
_STATUS_OUT_OF_RANGE = 9
_STATUS_INFERENCE_FAILED = 10
_STATUS_HANDLE_EXPIRED = 11
_STATUS_CANCELLED = 12
_STATUS_OPERATION_IN_PROGRESS = 13
_STATUS_TOKENIZER_LOAD_FAILED = 14
_STATUS_INVALID_UTF8 = 15
_STATUS_CONTEXT_OVERFLOW = 16
_STATUS_UNKNOWN_TOKEN = 17
_STATUS_TEMPLATE_UNSUPPORTED = 18
_UINT32_MAX = (1 << 32) - 1
_UINT64_MAX = (1 << 64) - 1
_MAX_NATIVE_STOP_SEQUENCES = 16
_MAX_NATIVE_STOP_SEQUENCE_BYTES = 1024
_MAX_NATIVE_TOTAL_STOP_SEQUENCE_BYTES = 16 * 1024


class NativeError(RuntimeError):
    """Base class for status-code failures returned by the native C ABI."""

    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class NativeLibraryUnavailableError(NativeError):
    """The shared library could not be located or loaded."""


class NativeAbiMismatchError(NativeError):
    """The loaded library does not implement the supported ABI versions."""


class NativeInvalidArgumentError(NativeError, ValueError):
    """The native API rejected an argument or versioned structure."""


class NativeOutOfMemoryError(NativeError, MemoryError):
    """A native or bridge allocation failed or exceeded its memory budget."""


class NativeBufferTooSmallError(NativeError, BufferError):
    """A caller-owned output buffer is too small for the requested operation."""


class NativeModelNotReadyError(NativeError):
    """No validated model is currently available for the requested operation."""


class NativeModelAlreadyLoadedError(NativeError):
    """The runtime already owns a model; unload it before loading another."""


class NativeModelLoadError(NativeError):
    """Checkpoint parsing, materialization, or model validation failed."""


class NativeOutOfRangeError(NativeError, ValueError):
    """A token ID, context length, or dimension was outside its supported range."""


class NativeInferenceError(NativeError):
    """Native inference failed after request validation."""


class NativeHandleExpiredError(NativeError):
    """The model or runtime backing a native handle has been destroyed."""


class NativeGenerationCancelledError(NativeError):
    """An incremental native token generation was cooperatively cancelled."""


class NativeOperationInProgressError(NativeError):
    """A conflicting poll is already executing on the same generation handle."""


class NativeTokenizerLoadError(NativeModelLoadError):
    """Pinned tokenizer assets could not be loaded and verified."""


class NativeInvalidUtf8Error(NativeInvalidArgumentError):
    """A text input was not valid UTF-8."""


class NativeContextOverflowError(NativeOutOfRangeError):
    """A complete prompt or tokenized input exceeded the configured context."""


class NativeUnknownTokenError(NativeOutOfRangeError):
    """A token ID is not present in the pinned tokenizer vocabulary."""


class NativeTemplateUnsupportedError(NativeError):
    """The loaded tokenizer does not contain the pinned chat-template profile."""


_STATUS_EXCEPTIONS: dict[int, type[NativeError]] = {
    _STATUS_INVALID_ARGUMENT: NativeInvalidArgumentError,
    _STATUS_ABI_MISMATCH: NativeAbiMismatchError,
    _STATUS_OUT_OF_MEMORY: NativeOutOfMemoryError,
    _STATUS_BUFFER_TOO_SMALL: NativeBufferTooSmallError,
    _STATUS_MODEL_NOT_READY: NativeModelNotReadyError,
    _STATUS_MODEL_ALREADY_LOADED: NativeModelAlreadyLoadedError,
    _STATUS_MODEL_LOAD_FAILED: NativeModelLoadError,
    _STATUS_OUT_OF_RANGE: NativeOutOfRangeError,
    _STATUS_INFERENCE_FAILED: NativeInferenceError,
    _STATUS_HANDLE_EXPIRED: NativeHandleExpiredError,
    _STATUS_CANCELLED: NativeGenerationCancelledError,
    _STATUS_OPERATION_IN_PROGRESS: NativeOperationInProgressError,
    _STATUS_TOKENIZER_LOAD_FAILED: NativeTokenizerLoadError,
    _STATUS_INVALID_UTF8: NativeInvalidUtf8Error,
    _STATUS_CONTEXT_OVERFLOW: NativeContextOverflowError,
    _STATUS_UNKNOWN_TOKEN: NativeUnknownTokenError,
    _STATUS_TEMPLATE_UNSUPPORTED: NativeTemplateUnsupportedError,
    _STATUS_INTERNAL_ERROR: NativeError,
}


class _RuntimeOptions(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("abi_version", ctypes.c_uint32),
        ("memory_limit_bytes", ctypes.c_uint64),
    ]


class _ModelOptions(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("api_version", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32),
    ]


class _SessionOptions(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("api_version", ctypes.c_uint32),
        ("batch_size", ctypes.c_uint64),
    ]


class _ModelConfig(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("api_version", ctypes.c_uint32),
        ("hidden_size", ctypes.c_uint64),
        ("intermediate_size", ctypes.c_uint64),
        ("num_hidden_layers", ctypes.c_uint64),
        ("num_attention_heads", ctypes.c_uint64),
        ("num_key_value_heads", ctypes.c_uint64),
        ("head_dim", ctypes.c_uint64),
        ("vocab_size", ctypes.c_uint64),
        ("max_position_embeddings", ctypes.c_uint64),
        ("rms_norm_eps", ctypes.c_double),
        ("rope_theta", ctypes.c_double),
        ("partial_rotary_factor", ctypes.c_double),
        ("attention_dropout", ctypes.c_double),
        ("tie_word_embeddings", ctypes.c_uint32),
        ("attention_bias", ctypes.c_uint32),
        ("use_sliding_window", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32 * 5),
    ]


class _SessionStatus(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("api_version", ctypes.c_uint32),
        ("batch_size", ctypes.c_uint64),
        ("sequence_length", ctypes.c_uint64),
        ("context_limit", ctypes.c_uint64),
    ]


class _GenerationStatus(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("api_version", ctypes.c_uint32),
        ("state", ctypes.c_uint32),
        ("cancellation_requested", ctypes.c_uint32),
        ("generated_token_count", ctypes.c_uint64),
        ("max_new_tokens", ctypes.c_uint64),
        ("context_used", ctypes.c_uint64),
        ("context_limit", ctypes.c_uint64),
    ]


class _TokenizerInfo(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("api_version", ctypes.c_uint32),
        ("base_vocab_size", ctypes.c_uint64),
        ("vocab_size", ctypes.c_uint64),
        ("model_max_length", ctypes.c_uint64),
        ("has_eos_token", ctypes.c_uint32),
        ("eos_token_id", ctypes.c_uint32),
    ]


class _ChatMessage(ctypes.Structure):
    _fields_ = [
        ("role_utf8", ctypes.c_char_p),
        ("role_bytes", ctypes.c_size_t),
        ("content_utf8", ctypes.c_char_p),
        ("content_bytes", ctypes.c_size_t),
        ("reasoning_content_utf8", ctypes.c_char_p),
        ("reasoning_content_bytes", ctypes.c_size_t),
        ("has_reasoning_content", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32),
    ]


class _ChatTemplateOptions(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("api_version", ctypes.c_uint32),
        ("add_generation_prompt", ctypes.c_uint32),
        ("enable_thinking", ctypes.c_uint32),
    ]


class _Utf8Span(ctypes.Structure):
    _fields_ = [("data", ctypes.c_char_p), ("bytes", ctypes.c_size_t)]


class _TextGenerationOptions(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("api_version", ctypes.c_uint32),
        ("stop_sequences", ctypes.POINTER(_Utf8Span)),
        ("stop_sequence_count", ctypes.c_size_t),
        # Sampling extension of inference API v1; see jarvis/api/c_api.h.
        ("temperature", ctypes.c_double),
        ("top_k", ctypes.c_uint64),
        ("top_p", ctypes.c_double),
        ("has_seed", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32),
        ("seed", ctypes.c_uint64),
    ]


class _TextGenerationStatus(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("api_version", ctypes.c_uint32),
        ("state", ctypes.c_uint32),
        ("stop_reason", ctypes.c_uint32),
        ("cancellation_requested", ctypes.c_uint32),
        ("error_code", ctypes.c_uint32),
        ("generated_token_count", ctypes.c_uint64),
        ("requested_max_new_tokens", ctypes.c_uint64),
        ("effective_max_new_tokens", ctypes.c_uint64),
        ("context_used", ctypes.c_uint64),
        ("context_limit", ctypes.c_uint64),
    ]


_GENERATION_STATES = {
    0: "ready",
    1: "running",
    2: "completed",
    3: "cancelled",
    4: "failed",
}
_TEXT_GENERATION_STATES = {
    0: "ready",
    1: "running",
    2: "completed",
    3: "partial",
    4: "cancelled",
    5: "failed",
}
_TEXT_STOP_REASONS = {
    0: "none",
    1: "eos",
    2: "max_new_tokens",
    3: "context_exhausted",
    4: "cancelled",
    5: "error",
    6: "stop_sequence",
}


@dataclass(frozen=True)
class Qwen3Config:
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    vocab_size: int
    max_position_embeddings: int
    rms_norm_eps: float
    rope_theta: float
    partial_rotary_factor: float
    attention_dropout: float
    tie_word_embeddings: bool
    attention_bias: bool
    use_sliding_window: bool


class Logits:
    """Batch-major F32 logits backed by a Python-owned, zero-copy memoryview."""

    __slots__ = ("shape", "values")

    def __init__(
        self,
        batch_size: int,
        sequence_length: int,
        vocab_size: int,
        raw_buffer: bytearray,
    ) -> None:
        self.shape = (batch_size, sequence_length, vocab_size)
        self.values = memoryview(raw_buffer).cast("f").toreadonly()

    def __len__(self) -> int:
        return len(self.values)

    def __iter__(self):
        return iter(self.values)

    def __getitem__(self, index: int) -> float:
        return self.values[index]

    def at(self, batch: int, sequence: int, token: int) -> float:
        batch_size, sequence_length, vocab_size = self.shape
        if not 0 <= batch < batch_size:
            raise IndexError("batch index is out of range")
        if not 0 <= sequence < sequence_length:
            raise IndexError("sequence index is out of range")
        if not 0 <= token < vocab_size:
            raise IndexError("vocabulary index is out of range")
        return self.values[(batch * sequence_length + sequence) * vocab_size + token]


def _bundled_library_path() -> Path | None:
    """Find the shared library copied beside bridge.py by the release freezer."""
    if os.name == "nt":
        names = ("jarvis_native.dll", "libjarvis_native.dll")
    elif sys.platform == "darwin":
        names = ("libjarvis_native.dylib", "jarvis_native.dylib")
    else:
        names = ("libjarvis_native.so", "libjarvis_native.so.0", "jarvis_native.so")
    package_directory = Path(__file__).resolve().parent
    search_directories = [package_directory]
    if not getattr(sys, "frozen", False):
        # ``--native-only`` and source builds stage a stable local copy here.
        search_directories.append(
            package_directory.parent / "build" / "native-runtime-package"
        )
        search_directories.append(package_directory.parent / "build" / "native")
    for directory in search_directories:
        for name in names:
            candidate = directory / name
            if candidate.is_file():
                return candidate
    return None


def _load_library(library_path: os.PathLike[str] | str | None) -> ctypes.CDLL:
    selected: str | None
    if library_path is not None:
        selected = os.fspath(library_path)
    else:
        selected = os.environ.get("JARVIS_NATIVE_LIBRARY")
        if not selected:
            bundled = _bundled_library_path()
            selected = os.fspath(bundled) if bundled is not None else None
    if not selected:
        raise NativeLibraryUnavailableError(
            "bundled native library not found; configure native_library or set "
            "JARVIS_NATIVE_LIBRARY to a local jarvis_native shared library"
        )
    try:
        library = ctypes.CDLL(selected)
    except OSError as error:
        raise NativeLibraryUnavailableError(
            f"could not load native library: {error}"
        ) from error

    library.jarvis_get_abi_version.restype = ctypes.c_uint32
    library.jarvis_get_inference_api_version.restype = ctypes.c_uint32
    library.jarvis_runtime_create.argtypes = [
        ctypes.POINTER(_RuntimeOptions),
        ctypes.POINTER(ctypes.c_void_p),
    ]
    library.jarvis_runtime_create.restype = ctypes.c_int
    library.jarvis_runtime_destroy.argtypes = [ctypes.c_void_p]
    library.jarvis_runtime_destroy.restype = None
    library.jarvis_get_runtime_status.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_char),
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_size_t),
    ]
    library.jarvis_get_runtime_status.restype = ctypes.c_int
    library.jarvis_get_last_error.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_char),
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_size_t),
    ]
    library.jarvis_get_last_error.restype = ctypes.c_int
    library.jarvis_clear_last_error.argtypes = [ctypes.c_void_p]
    library.jarvis_clear_last_error.restype = ctypes.c_int
    library.jarvis_get_capabilities.argtypes = [
        ctypes.POINTER(ctypes.c_char),
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_size_t),
    ]
    library.jarvis_get_capabilities.restype = ctypes.c_int
    library.jarvis_model_load.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.POINTER(_ModelOptions),
        ctypes.POINTER(ctypes.c_void_p),
    ]
    library.jarvis_model_load.restype = ctypes.c_int
    library.jarvis_model_destroy.argtypes = [ctypes.c_void_p]
    library.jarvis_model_destroy.restype = None
    library.jarvis_model_get_status.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_char),
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_size_t),
    ]
    library.jarvis_model_get_status.restype = ctypes.c_int
    library.jarvis_model_get_config.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(_ModelConfig),
    ]
    library.jarvis_model_get_config.restype = ctypes.c_int
    library.jarvis_model_generate_greedy.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.POINTER(ctypes.c_size_t),
    ]
    library.jarvis_model_generate_greedy.restype = ctypes.c_int
    streaming_api = True
    try:
        library.jarvis_generation_create.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_void_p),
        ]
        library.jarvis_generation_create.restype = ctypes.c_int
        library.jarvis_generation_next.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_uint32),
        ]
        library.jarvis_generation_next.restype = ctypes.c_int
        library.jarvis_generation_cancel.argtypes = [ctypes.c_void_p]
        library.jarvis_generation_cancel.restype = ctypes.c_int
        library.jarvis_generation_get_status.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(_GenerationStatus),
        ]
        library.jarvis_generation_get_status.restype = ctypes.c_int
        library.jarvis_generation_destroy.argtypes = [ctypes.c_void_p]
        library.jarvis_generation_destroy.restype = None
    except AttributeError:
        # A previously built API-v1 library remains usable for its old methods;
        # new incremental operations are gated by this feature check.
        streaming_api = False
    library._jarvis_streaming_api_available = streaming_api

    tokenizer_api = True
    try:
        library.jarvis_tokenizer_load.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.POINTER(ctypes.c_void_p),
        ]
        library.jarvis_tokenizer_load.restype = ctypes.c_int
        library.jarvis_tokenizer_destroy.argtypes = [ctypes.c_void_p]
        library.jarvis_tokenizer_destroy.restype = None
        library.jarvis_tokenizer_get_info.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(_TokenizerInfo),
        ]
        library.jarvis_tokenizer_get_info.restype = ctypes.c_int
        library.jarvis_tokenizer_encode.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_size_t),
        ]
        library.jarvis_tokenizer_encode.restype = ctypes.c_int
        library.jarvis_tokenizer_decode.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_size_t,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_char),
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_size_t),
        ]
        library.jarvis_tokenizer_decode.restype = ctypes.c_int
        library.jarvis_tokenizer_render_chat.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(_ChatMessage),
            ctypes.c_size_t,
            ctypes.POINTER(_ChatTemplateOptions),
            ctypes.POINTER(ctypes.c_char),
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_size_t),
        ]
        library.jarvis_tokenizer_render_chat.restype = ctypes.c_int
    except AttributeError:
        tokenizer_api = False
    library._jarvis_tokenizer_api_available = tokenizer_api

    text_generation_api = True
    try:
        library.jarvis_text_generation_create.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_void_p),
        ]
        library.jarvis_text_generation_create.restype = ctypes.c_int
        library.jarvis_text_generation_next.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_char),
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_size_t),
            ctypes.POINTER(ctypes.c_uint32),
        ]
        library.jarvis_text_generation_next.restype = ctypes.c_int
        library.jarvis_text_generation_cancel.argtypes = [ctypes.c_void_p]
        library.jarvis_text_generation_cancel.restype = ctypes.c_int
        library.jarvis_text_generation_get_status.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(_TextGenerationStatus),
        ]
        library.jarvis_text_generation_get_status.restype = ctypes.c_int
        library.jarvis_text_generation_destroy.argtypes = [ctypes.c_void_p]
        library.jarvis_text_generation_destroy.restype = None
    except AttributeError:
        text_generation_api = False
    library._jarvis_text_generation_api_available = (
        tokenizer_api and text_generation_api
    )

    text_generation_options_api = True
    try:
        library.jarvis_text_generation_create_with_options.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.POINTER(_TextGenerationOptions),
            ctypes.POINTER(ctypes.c_void_p),
        ]
        library.jarvis_text_generation_create_with_options.restype = ctypes.c_int
    except AttributeError:
        text_generation_options_api = False
    library._jarvis_text_generation_options_api_available = (
        tokenizer_api and text_generation_api and text_generation_options_api
    )

    library.jarvis_session_create.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(_SessionOptions),
        ctypes.POINTER(ctypes.c_void_p),
    ]
    library.jarvis_session_create.restype = ctypes.c_int
    library.jarvis_session_destroy.argtypes = [ctypes.c_void_p]
    library.jarvis_session_destroy.restype = None
    library.jarvis_session_reset.argtypes = [ctypes.c_void_p]
    library.jarvis_session_reset.restype = ctypes.c_int
    library.jarvis_session_get_status.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(_SessionStatus),
    ]
    library.jarvis_session_get_status.restype = ctypes.c_int
    library.jarvis_session_forward.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_size_t),
    ]
    library.jarvis_session_forward.restype = ctypes.c_int

    runtime_version = int(library.jarvis_get_abi_version())
    inference_version = int(library.jarvis_get_inference_api_version())
    if runtime_version != RUNTIME_ABI_VERSION:
        raise NativeAbiMismatchError(
            f"runtime ABI {runtime_version} is not supported (expected {RUNTIME_ABI_VERSION})",
            _STATUS_ABI_MISMATCH,
        )
    if inference_version != INFERENCE_API_VERSION:
        raise NativeAbiMismatchError(
            "inference API version "
            f"{inference_version} is not supported (expected {INFERENCE_API_VERSION})",
            _STATUS_ABI_MISMATCH,
        )
    return library


def _checked_nonnegative_int(value: int, name: str, maximum: int = _UINT64_MAX) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    if value < 0 or value > maximum:
        raise ValueError(f"{name} must be between zero and {maximum}")
    return value


def _checked_sampling_options(
    temperature: float = 0.0,
    top_k: int = 0,
    top_p: float = 1.0,
    seed: int | None = None,
) -> tuple[float, int, float, int | None]:
    """Validate text-generation sampling; defaults are deterministic greedy."""
    import math

    if isinstance(temperature, bool) or not isinstance(temperature, (int, float)):
        raise TypeError("temperature must be a number")
    if not math.isfinite(float(temperature)) or float(temperature) < 0.0:
        raise ValueError("temperature must be finite and nonnegative")
    top_k = _checked_nonnegative_int(top_k, "top_k")
    if isinstance(top_p, bool) or not isinstance(top_p, (int, float)):
        raise TypeError("top_p must be a number")
    if not math.isfinite(float(top_p)) or not 0.0 < float(top_p) <= 1.0:
        raise ValueError("top_p must be finite and in (0, 1]")
    if seed is not None:
        seed = _checked_nonnegative_int(seed, "seed")
    return float(temperature), top_k, float(top_p), seed


def _marshal_token_ids(values: Iterable[int], name: str) -> tuple[list[int], Any]:
    try:
        tokens = list(values)
    except TypeError as error:
        raise TypeError(f"{name} must be an iterable of integer token IDs") from error
    converted: list[int] = []
    for index, token in enumerate(tokens):
        if isinstance(token, bool) or not isinstance(token, int):
            raise TypeError(f"{name}[{index}] must be an integer token ID")
        if token < 0 or token > _UINT32_MAX:
            raise ValueError(f"{name}[{index}] does not fit the uint32 token-ID ABI")
        converted.append(token)
    if converted:
        array_type = ctypes.c_uint32 * len(converted)
        native_array: Any = array_type(*converted)
    else:
        native_array = None
    return converted, native_array


class ExperimentalNativeRuntime:
    """Owner for the native runtime, one model, tokenizers, and sessions.

    ``library_path`` or ``JARVIS_NATIVE_LIBRARY`` may identify a developer-built
    library; packaged releases load the shared library beside this bridge module.
    The bridge never builds or downloads artifacts and never invokes another
    inference runtime.
    """

    def __init__(
        self,
        library_path: os.PathLike[str] | str | None = None,
        memory_limit_bytes: int = 0,
    ) -> None:
        self._lock = threading.RLock()
        self._closed = False
        self._models: weakref.WeakSet[Qwen3Model] = weakref.WeakSet()
        self._tokenizers: weakref.WeakSet[Qwen3Tokenizer] = weakref.WeakSet()
        self._library = _load_library(library_path)
        memory_limit = _checked_nonnegative_int(
            memory_limit_bytes, "memory_limit_bytes"
        )
        options = _RuntimeOptions(
            ctypes.sizeof(_RuntimeOptions), RUNTIME_ABI_VERSION, memory_limit
        )
        handle = ctypes.c_void_p()
        status = int(
            self._library.jarvis_runtime_create(
                ctypes.byref(options), ctypes.byref(handle)
            )
        )
        if status != _STATUS_OK or not handle.value:
            self._raise_status(status, None, "native runtime creation failed")
        self._handle: ctypes.c_void_p | None = handle

    def _ensure_open(self) -> ctypes.c_void_p:
        if self._closed or self._handle is None:
            raise NativeHandleExpiredError(
                "native runtime is closed", _STATUS_HANDLE_EXPIRED
            )
        return self._handle

    def _last_error_message(self, handle: ctypes.c_void_p | None) -> str:
        if handle is None or not handle.value:
            return ""
        required = ctypes.c_size_t(0)
        status = int(
            self._library.jarvis_get_last_error(handle, None, 0, ctypes.byref(required))
        )
        if status not in (_STATUS_BUFFER_TOO_SMALL, _STATUS_OK) or required.value == 0:
            return ""
        buffer = ctypes.create_string_buffer(required.value)
        status = int(
            self._library.jarvis_get_last_error(
                handle, buffer, len(buffer), ctypes.byref(required)
            )
        )
        if status != _STATUS_OK:
            return ""
        return buffer.value.decode("utf-8", errors="replace")

    def _raise_status(
        self, status: int, handle: ctypes.c_void_p | None, context: str
    ) -> None:
        if status == _STATUS_OK:
            return
        message = self._last_error_message(handle)
        if not message:
            message = context
        exception_type = _STATUS_EXCEPTIONS.get(status, NativeError)
        raise exception_type(message, status)

    def _copy_string(
        self, function: Any, handle: ctypes.c_void_p | None, context: str
    ) -> str:
        required = ctypes.c_size_t(0)
        if handle is None:
            status = int(function(None, 0, ctypes.byref(required)))
        else:
            status = int(function(handle, None, 0, ctypes.byref(required)))
        if status != _STATUS_BUFFER_TOO_SMALL or required.value == 0:
            self._raise_status(status, self._handle, context)
            raise NativeError(context)
        buffer = ctypes.create_string_buffer(required.value)
        if handle is None:
            status = int(function(buffer, len(buffer), ctypes.byref(required)))
        else:
            status = int(function(handle, buffer, len(buffer), ctypes.byref(required)))
        self._raise_status(status, self._handle, context)
        try:
            return buffer.value.decode("utf-8", errors="strict")
        except UnicodeDecodeError as error:
            raise NativeError(
                "native API returned invalid UTF-8", _STATUS_INTERNAL_ERROR
            ) from error

    @property
    def status(self) -> dict[str, Any]:
        with self._lock:
            handle = self._ensure_open()
            encoded = self._copy_string(
                self._library.jarvis_get_runtime_status,
                handle,
                "runtime status query failed",
            )
            return json.loads(encoded)

    @property
    def capabilities(self) -> dict[str, Any]:
        with self._lock:
            self._ensure_open()
            encoded = self._copy_string(
                self._library.jarvis_get_capabilities, None, "capability query failed"
            )
            return json.loads(encoded)

    @property
    def last_error(self) -> str:
        with self._lock:
            handle = self._ensure_open()
            return self._last_error_message(handle)

    @property
    def streaming_available(self) -> bool:
        return bool(getattr(self._library, "_jarvis_streaming_api_available", False))

    @property
    def tokenizer_api_available(self) -> bool:
        return bool(getattr(self._library, "_jarvis_tokenizer_api_available", False))

    @property
    def text_generation_api_available(self) -> bool:
        return bool(
            getattr(self._library, "_jarvis_text_generation_api_available", False)
        )

    @property
    def text_generation_options_api_available(self) -> bool:
        return bool(
            getattr(
                self._library,
                "_jarvis_text_generation_options_api_available",
                False,
            )
        )

    def clear_error(self) -> None:
        with self._lock:
            handle = self._ensure_open()
            status = int(self._library.jarvis_clear_last_error(handle))
            self._raise_status(status, handle, "could not clear native last error")

    def load_model(self, model_directory: os.PathLike[str] | str) -> Qwen3Model:
        path = os.fspath(model_directory)
        if not isinstance(path, str):
            raise TypeError("model_directory must be a Unicode path string")
        encoded_path = path.encode("utf-8", errors="strict")
        if not encoded_path or b"\0" in encoded_path:
            raise ValueError(
                "model_directory must be a nonempty path without NUL characters"
            )
        options = _ModelOptions(
            ctypes.sizeof(_ModelOptions), INFERENCE_API_VERSION, 0, 0
        )
        with self._lock:
            handle = self._ensure_open()
            native_model = ctypes.c_void_p()
            status = int(
                self._library.jarvis_model_load(
                    handle,
                    encoded_path,
                    ctypes.byref(options),
                    ctypes.byref(native_model),
                )
            )
            self._raise_status(status, handle, "model load failed")
            if not native_model.value:
                raise NativeError(
                    "native model load returned a NULL handle", _STATUS_INTERNAL_ERROR
                )
            model = Qwen3Model(self, native_model)
            self._models.add(model)
            return model

    def load_tokenizer(self, asset_directory: os.PathLike[str] | str) -> Qwen3Tokenizer:
        if not self.tokenizer_api_available:
            raise NativeInferenceError(
                "loaded native library does not expose the pinned tokenizer API",
                _STATUS_INFERENCE_FAILED,
            )
        path = os.fspath(asset_directory)
        if not isinstance(path, str):
            raise TypeError("asset_directory must be a Unicode path string")
        encoded_path = path.encode("utf-8", errors="strict")
        if not encoded_path or b"\0" in encoded_path:
            raise ValueError(
                "asset_directory must be a nonempty path without NUL characters"
            )
        with self._lock:
            handle = self._ensure_open()
            native_tokenizer = ctypes.c_void_p()
            status = int(
                self._library.jarvis_tokenizer_load(
                    handle, encoded_path, ctypes.byref(native_tokenizer)
                )
            )
            self._raise_status(status, handle, "pinned tokenizer load failed")
            if not native_tokenizer.value:
                raise NativeError(
                    "native tokenizer load returned a NULL handle",
                    _STATUS_INTERNAL_ERROR,
                )
            tokenizer = Qwen3Tokenizer(self, native_tokenizer)
            self._tokenizers.add(tokenizer)
            return tokenizer

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            for model in list(self._models):
                model.close()
            for tokenizer in list(self._tokenizers):
                tokenizer.close()
            handle = self._handle
            if handle is not None and handle.value:
                self._library.jarvis_runtime_destroy(handle)
            self._handle = None
            self._closed = True

    def __enter__(self) -> ExperimentalNativeRuntime:
        self._ensure_open()
        return self

    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


class Qwen3Tokenizer:
    """Handle for the exact pinned Qwen3 tokenizer and chat-template profile."""

    def __init__(
        self, runtime: ExperimentalNativeRuntime, handle: ctypes.c_void_p
    ) -> None:
        self._runtime = runtime
        self._library = runtime._library
        self._handle: ctypes.c_void_p | None = handle
        self._closed = False
        self._lock = threading.RLock()

    def _ensure_open(self) -> ctypes.c_void_p:
        if self._closed or self._handle is None:
            raise NativeHandleExpiredError(
                "native tokenizer is closed", _STATUS_HANDLE_EXPIRED
            )
        self._runtime._ensure_open()
        return self._handle

    @staticmethod
    def _encode_text(text: str, name: str) -> bytes:
        if not isinstance(text, str):
            raise TypeError(f"{name} must be a string")
        try:
            return text.encode("utf-8", errors="strict")
        except UnicodeEncodeError as error:
            raise NativeInvalidUtf8Error(
                f"{name} contains an unpaired Unicode surrogate", _STATUS_INVALID_UTF8
            ) from error

    @property
    def info(self) -> dict[str, int | bool]:
        with self._lock:
            handle = self._ensure_open()
            info = _TokenizerInfo()
            info.struct_size = ctypes.sizeof(_TokenizerInfo)
            info.api_version = INFERENCE_API_VERSION
            status = int(
                self._library.jarvis_tokenizer_get_info(handle, ctypes.byref(info))
            )
            self._runtime._raise_status(
                status, self._runtime._handle, "tokenizer info query failed"
            )
            return {
                "base_vocab_size": int(info.base_vocab_size),
                "vocab_size": int(info.vocab_size),
                "model_max_length": int(info.model_max_length),
                "has_eos_token": bool(info.has_eos_token),
                "eos_token_id": int(info.eos_token_id),
            }

    def encode(self, text: str) -> list[int]:
        encoded = self._encode_text(text, "text")
        required = ctypes.c_size_t(0)
        with self._lock:
            handle = self._ensure_open()
            status = int(
                self._library.jarvis_tokenizer_encode(
                    handle,
                    encoded,
                    len(encoded),
                    None,
                    0,
                    ctypes.byref(required),
                )
            )
            if status == _STATUS_OK:
                if required.value != 0:
                    raise NativeError(
                        "tokenizer encode returned IDs without an output buffer",
                        _STATUS_INTERNAL_ERROR,
                    )
                return []
            if status != _STATUS_BUFFER_TOO_SMALL:
                self._runtime._raise_status(
                    status, self._runtime._handle, "tokenizer encode failed"
                )
            try:
                output = (
                    (ctypes.c_uint32 * required.value)() if required.value else None
                )
            except (MemoryError, OverflowError) as error:
                raise NativeOutOfMemoryError(
                    "could not allocate encoded token-ID buffer", _STATUS_OUT_OF_MEMORY
                ) from error
            status = int(
                self._library.jarvis_tokenizer_encode(
                    handle,
                    encoded,
                    len(encoded),
                    output,
                    required.value,
                    ctypes.byref(required),
                )
            )
            self._runtime._raise_status(
                status, self._runtime._handle, "tokenizer encode failed"
            )
            return (
                [int(output[index]) for index in range(required.value)]
                if output
                else []
            )

    def decode(
        self, token_ids: Iterable[int], *, skip_special_tokens: bool = False
    ) -> str:
        if not isinstance(skip_special_tokens, bool):
            raise TypeError("skip_special_tokens must be a bool")
        tokens, native_tokens = _marshal_token_ids(token_ids, "token_ids")
        required = ctypes.c_size_t(0)
        with self._lock:
            handle = self._ensure_open()
            status = int(
                self._library.jarvis_tokenizer_decode(
                    handle,
                    native_tokens,
                    len(tokens),
                    int(skip_special_tokens),
                    None,
                    0,
                    ctypes.byref(required),
                )
            )
            if status != _STATUS_BUFFER_TOO_SMALL:
                self._runtime._raise_status(
                    status, self._runtime._handle, "tokenizer decode failed"
                )
            try:
                output = ctypes.create_string_buffer(required.value)
            except (MemoryError, OverflowError) as error:
                raise NativeOutOfMemoryError(
                    "could not allocate decoded UTF-8 buffer", _STATUS_OUT_OF_MEMORY
                ) from error
            status = int(
                self._library.jarvis_tokenizer_decode(
                    handle,
                    native_tokens,
                    len(tokens),
                    int(skip_special_tokens),
                    output,
                    len(output),
                    ctypes.byref(required),
                )
            )
            self._runtime._raise_status(
                status, self._runtime._handle, "tokenizer decode failed"
            )
        try:
            return output.value.decode("utf-8", errors="strict")
        except UnicodeDecodeError as error:
            raise NativeError(
                "native tokenizer returned invalid UTF-8", _STATUS_INTERNAL_ERROR
            ) from error

    def render_chat(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        add_generation_prompt: bool = False,
        enable_thinking: bool = True,
    ) -> str:
        if isinstance(messages, (str, bytes)) or not isinstance(messages, Sequence):
            raise TypeError("messages must be a sequence of role/content mappings")
        if not messages:
            raise ValueError("messages must be nonempty")
        if not isinstance(add_generation_prompt, bool) or not isinstance(
            enable_thinking, bool
        ):
            raise TypeError("chat-template options must be bool values")

        message_array = (_ChatMessage * len(messages))()
        keepalive: list[bytes] = []
        for index, message in enumerate(messages):
            if not isinstance(message, Mapping):
                raise TypeError(f"messages[{index}] must be a mapping")
            unsupported = set(message) - {"role", "content", "reasoning_content"}
            if unsupported:
                raise ValueError(
                    f"messages[{index}] contains unsupported fields: "
                    + ", ".join(sorted(str(key) for key in unsupported))
                )
            if "role" not in message or "content" not in message:
                raise ValueError(f"messages[{index}] requires role and content fields")
            role = self._encode_text(message["role"], f"messages[{index}].role")
            content = self._encode_text(
                message["content"], f"messages[{index}].content"
            )
            reasoning_value = message.get("reasoning_content")
            if reasoning_value is None:
                reasoning = b""
                has_reasoning = 0
            else:
                reasoning = self._encode_text(
                    reasoning_value, f"messages[{index}].reasoning_content"
                )
                has_reasoning = 1
            keepalive.extend((role, content, reasoning))
            message_array[index] = _ChatMessage(
                role,
                len(role),
                content,
                len(content),
                reasoning if has_reasoning else None,
                len(reasoning),
                has_reasoning,
                0,
            )
        options = _ChatTemplateOptions(
            ctypes.sizeof(_ChatTemplateOptions),
            INFERENCE_API_VERSION,
            int(add_generation_prompt),
            int(enable_thinking),
        )
        required = ctypes.c_size_t(0)
        with self._lock:
            handle = self._ensure_open()
            status = int(
                self._library.jarvis_tokenizer_render_chat(
                    handle,
                    message_array,
                    len(messages),
                    ctypes.byref(options),
                    None,
                    0,
                    ctypes.byref(required),
                )
            )
            if status != _STATUS_BUFFER_TOO_SMALL:
                self._runtime._raise_status(
                    status, self._runtime._handle, "chat-template rendering failed"
                )
            try:
                output = ctypes.create_string_buffer(required.value)
            except (MemoryError, OverflowError) as error:
                raise NativeOutOfMemoryError(
                    "could not allocate rendered chat buffer", _STATUS_OUT_OF_MEMORY
                ) from error
            status = int(
                self._library.jarvis_tokenizer_render_chat(
                    handle,
                    message_array,
                    len(messages),
                    ctypes.byref(options),
                    output,
                    len(output),
                    ctypes.byref(required),
                )
            )
            self._runtime._raise_status(
                status, self._runtime._handle, "chat-template rendering failed"
            )
        try:
            return output.value.decode("utf-8", errors="strict")
        except UnicodeDecodeError as error:
            raise NativeError(
                "native chat-template renderer returned invalid UTF-8",
                _STATUS_INTERNAL_ERROR,
            ) from error

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            handle = self._handle
            self._handle = None
            self._closed = True
        if handle is not None and handle.value:
            self._library.jarvis_tokenizer_destroy(handle)
        self._runtime._tokenizers.discard(self)

    def __enter__(self) -> Qwen3Tokenizer:
        self._ensure_open()
        return self

    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


class Qwen3Model:
    """Opaque native model handle; exposes token IDs, text streams, and greedy IDs."""

    def __init__(
        self, runtime: ExperimentalNativeRuntime, handle: ctypes.c_void_p
    ) -> None:
        self._runtime = runtime
        self._library = runtime._library
        self._handle: ctypes.c_void_p | None = handle
        self._closed = False
        self._lock = threading.RLock()
        self._sessions: weakref.WeakSet[Qwen3Session] = weakref.WeakSet()
        self._generations: weakref.WeakSet[Qwen3Generation] = weakref.WeakSet()
        self._text_generations: weakref.WeakSet[Qwen3TextGeneration] = weakref.WeakSet()

    def _ensure_open(self) -> ctypes.c_void_p:
        if self._closed or self._handle is None:
            raise NativeHandleExpiredError(
                "native model is closed", _STATUS_HANDLE_EXPIRED
            )
        self._runtime._ensure_open()
        return self._handle

    @property
    def config(self) -> Qwen3Config:
        with self._lock:
            handle = self._ensure_open()
            config = _ModelConfig()
            config.struct_size = ctypes.sizeof(_ModelConfig)
            config.api_version = INFERENCE_API_VERSION
            status = int(
                self._library.jarvis_model_get_config(handle, ctypes.byref(config))
            )
            self._runtime._raise_status(
                status, self._runtime._handle, "model config query failed"
            )
            return Qwen3Config(
                hidden_size=config.hidden_size,
                intermediate_size=config.intermediate_size,
                num_hidden_layers=config.num_hidden_layers,
                num_attention_heads=config.num_attention_heads,
                num_key_value_heads=config.num_key_value_heads,
                head_dim=config.head_dim,
                vocab_size=config.vocab_size,
                max_position_embeddings=config.max_position_embeddings,
                rms_norm_eps=config.rms_norm_eps,
                rope_theta=config.rope_theta,
                partial_rotary_factor=config.partial_rotary_factor,
                attention_dropout=config.attention_dropout,
                tie_word_embeddings=bool(config.tie_word_embeddings),
                attention_bias=bool(config.attention_bias),
                use_sliding_window=bool(config.use_sliding_window),
            )

    @property
    def status(self) -> dict[str, Any]:
        with self._lock:
            handle = self._ensure_open()
            encoded = self._runtime._copy_string(
                self._library.jarvis_model_get_status,
                handle,
                "model status query failed",
            )
            return json.loads(encoded)

    def create_session(self, batch_size: int = 1) -> Qwen3Session:
        batch = _checked_nonnegative_int(batch_size, "batch_size")
        if batch == 0:
            raise ValueError("batch_size must be positive")
        options = _SessionOptions(
            ctypes.sizeof(_SessionOptions), INFERENCE_API_VERSION, batch
        )
        with self._lock:
            handle = self._ensure_open()
            native_session = ctypes.c_void_p()
            status = int(
                self._library.jarvis_session_create(
                    handle, ctypes.byref(options), ctypes.byref(native_session)
                )
            )
            self._runtime._raise_status(
                status, self._runtime._handle, "session creation failed"
            )
            if not native_session.value:
                raise NativeError(
                    "native session creation returned a NULL handle",
                    _STATUS_INTERNAL_ERROR,
                )
            session = Qwen3Session(self, native_session, batch)
            self._sessions.add(session)
            return session

    def begin_generation(
        self,
        prompt_token_ids: Iterable[int],
        max_new_tokens: int,
        eos_token_id: int | None = None,
    ) -> Qwen3Generation:
        """Create a pull-based greedy token iterator with cancellable native state."""
        if not self._runtime.streaming_available:
            raise NativeInferenceError(
                "loaded native library does not expose incremental generation",
                _STATUS_INFERENCE_FAILED,
            )
        prompt, native_prompt = _marshal_token_ids(prompt_token_ids, "prompt_token_ids")
        maximum = _checked_nonnegative_int(
            max_new_tokens, "max_new_tokens", ctypes.c_size_t(-1).value
        )
        if not prompt:
            raise NativeInvalidArgumentError(
                "incremental generation requires a nonempty prompt",
                _STATUS_INVALID_ARGUMENT,
            )
        config = self.config
        if len(prompt) > config.max_position_embeddings:
            raise NativeOutOfRangeError(
                "prompt exceeds max_position_embeddings", _STATUS_OUT_OF_RANGE
            )
        if maximum > config.max_position_embeddings - len(prompt):
            raise NativeOutOfRangeError(
                "prompt plus requested generation exceeds max_position_embeddings",
                _STATUS_OUT_OF_RANGE,
            )
        if any(token >= config.vocab_size for token in prompt):
            raise NativeOutOfRangeError(
                "prompt token ID is outside the loaded model vocabulary",
                _STATUS_OUT_OF_RANGE,
            )
        has_eos = 0
        eos = 0
        if eos_token_id is not None:
            eos = _checked_nonnegative_int(eos_token_id, "eos_token_id", _UINT32_MAX)
            if eos >= config.vocab_size:
                raise NativeOutOfRangeError(
                    "EOS token ID is outside the loaded model vocabulary",
                    _STATUS_OUT_OF_RANGE,
                )
            has_eos = 1
        with self._lock:
            handle = self._ensure_open()
            native_generation = ctypes.c_void_p()
            status = int(
                self._library.jarvis_generation_create(
                    handle,
                    native_prompt,
                    len(prompt),
                    maximum,
                    has_eos,
                    eos,
                    ctypes.byref(native_generation),
                )
            )
            self._runtime._raise_status(
                status, self._runtime._handle, "incremental generation creation failed"
            )
            if not native_generation.value:
                raise NativeError(
                    "native generation creation returned a NULL handle",
                    _STATUS_INTERNAL_ERROR,
                )
            generation = Qwen3Generation(
                self,
                native_generation,
                len(prompt),
                maximum,
                config.max_position_embeddings,
            )
            self._generations.add(generation)
            return generation

    def begin_text_generation(
        self,
        tokenizer: Qwen3Tokenizer,
        prompt: str,
        max_new_tokens: int,
        *,
        stop_sequences: Iterable[str] = (),
        temperature: float = 0.0,
        top_k: int = 0,
        top_p: float = 1.0,
        seed: int | None = None,
    ) -> Qwen3TextGeneration:
        """Create a cancellable UTF-8 stream.

        Defaults are deterministic greedy decoding. Positive ``temperature``
        enables native sampling with optional top-k / nucleus filtering; an
        explicit ``seed`` makes a sampling stream reproducible.
        """
        if not self._runtime.text_generation_api_available:
            raise NativeInferenceError(
                "loaded native library does not expose text-generation streaming",
                _STATUS_INFERENCE_FAILED,
            )
        if not isinstance(tokenizer, Qwen3Tokenizer):
            raise TypeError("tokenizer must be a Qwen3Tokenizer handle")
        if tokenizer._runtime is not self._runtime:
            raise NativeInvalidArgumentError(
                "model and tokenizer must belong to the same native runtime",
                _STATUS_INVALID_ARGUMENT,
            )
        temperature, top_k, top_p, seed = _checked_sampling_options(
            temperature, top_k, top_p, seed
        )
        sampling_requested = (
            temperature > 0.0 or top_k != 0 or top_p != 1.0 or seed is not None
        )
        if isinstance(stop_sequences, str):
            raise TypeError("stop_sequences must be an iterable of nonempty strings")
        encoded_stops: list[bytes] = []
        total_stop_bytes = 0
        stop_sequence_count = 0
        for sequence in stop_sequences:
            stop_sequence_count += 1
            if stop_sequence_count > _MAX_NATIVE_STOP_SEQUENCES:
                raise ValueError("at most 16 native stop sequences are supported")
            if not isinstance(sequence, str) or not sequence or "\x00" in sequence:
                raise ValueError("stop sequences must be nonempty strings without NUL characters")
            encoded = sequence.encode("utf-8", errors="strict")
            if len(encoded) > _MAX_NATIVE_STOP_SEQUENCE_BYTES:
                raise ValueError("a stop sequence exceeds the native 1024-byte limit")
            total_stop_bytes += len(encoded)
            if total_stop_bytes > _MAX_NATIVE_TOTAL_STOP_SEQUENCE_BYTES:
                raise ValueError("stop sequences exceed the native total byte limit")
            if encoded not in encoded_stops:
                encoded_stops.append(encoded)
        if len(encoded_stops) > _MAX_NATIVE_STOP_SEQUENCES:
            raise ValueError("at most 16 native stop sequences are supported")
        if (encoded_stops or sampling_requested) and not self._runtime.text_generation_options_api_available:
            raise NativeInferenceError(
                "loaded native library does not expose text-generation options "
                "(stop sequences or sampling)",
                _STATUS_INFERENCE_FAILED,
            )

        encoded_prompt = Qwen3Tokenizer._encode_text(prompt, "prompt")
        maximum = _checked_nonnegative_int(
            max_new_tokens, "max_new_tokens", ctypes.c_size_t(-1).value
        )
        stop_array = None
        stop_options = None
        if encoded_stops or sampling_requested:
            if encoded_stops:
                stop_array = (_Utf8Span * len(encoded_stops))(
                    *(_Utf8Span(value, len(value)) for value in encoded_stops)
                )
                stop_pointer = ctypes.cast(stop_array, ctypes.POINTER(_Utf8Span))
            else:
                stop_pointer = None
            stop_options = _TextGenerationOptions(
                ctypes.sizeof(_TextGenerationOptions),
                INFERENCE_API_VERSION,
                stop_pointer,
                len(encoded_stops),
                temperature,
                top_k,
                top_p,
                1 if seed is not None else 0,
                0,
                seed if seed is not None else 0,
            )
        with self._lock:
            model_handle = self._ensure_open()
            with tokenizer._lock:
                tokenizer_handle = tokenizer._ensure_open()
                native_generation = ctypes.c_void_p()
                if stop_options is not None:
                    status = int(
                        self._library.jarvis_text_generation_create_with_options(
                            model_handle,
                            tokenizer_handle,
                            encoded_prompt,
                            len(encoded_prompt),
                            maximum,
                            ctypes.byref(stop_options),
                            ctypes.byref(native_generation),
                        )
                    )
                else:
                    status = int(
                        self._library.jarvis_text_generation_create(
                            model_handle,
                            tokenizer_handle,
                            encoded_prompt,
                            len(encoded_prompt),
                            maximum,
                            ctypes.byref(native_generation),
                        )
                    )
                self._runtime._raise_status(
                    status,
                    self._runtime._handle,
                    "native text-generation creation failed",
                )
                if not native_generation.value:
                    raise NativeError(
                        "native text-generation creation returned a NULL handle",
                        _STATUS_INTERNAL_ERROR,
                    )
                try:
                    generation = Qwen3TextGeneration(self, native_generation)
                except BaseException:
                    self._library.jarvis_text_generation_destroy(native_generation)
                    raise
                self._text_generations.add(generation)
                return generation

    def begin_chat_generation(
        self,
        tokenizer: Qwen3Tokenizer,
        messages: Sequence[Mapping[str, Any]],
        max_new_tokens: int,
        *,
        add_generation_prompt: bool = True,
        enable_thinking: bool = True,
        stop_sequences: Iterable[str] = (),
        temperature: float = 0.0,
        top_k: int = 0,
        top_p: float = 1.0,
        seed: int | None = None,
    ) -> Qwen3TextGeneration:
        """Render the pinned chat template, then stream generated UTF-8 chunks."""
        prompt = tokenizer.render_chat(
            messages,
            add_generation_prompt=add_generation_prompt,
            enable_thinking=enable_thinking,
        )
        return self.begin_text_generation(
            tokenizer,
            prompt,
            max_new_tokens,
            stop_sequences=stop_sequences,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            seed=seed,
        )

    def generate_greedy(
        self,
        prompt_token_ids: Iterable[int],
        max_new_tokens: int,
        eos_token_id: int | None = None,
    ) -> list[int]:
        prompt, native_prompt = _marshal_token_ids(prompt_token_ids, "prompt_token_ids")
        maximum = _checked_nonnegative_int(
            max_new_tokens, "max_new_tokens", ctypes.c_size_t(-1).value
        )
        if not prompt:
            raise NativeInvalidArgumentError(
                "greedy generation requires a nonempty prompt", _STATUS_INVALID_ARGUMENT
            )
        config = self.config
        if len(prompt) > config.max_position_embeddings:
            raise NativeOutOfRangeError(
                "prompt exceeds max_position_embeddings", _STATUS_OUT_OF_RANGE
            )
        if maximum > config.max_position_embeddings - len(prompt):
            raise NativeOutOfRangeError(
                "prompt plus requested generation exceeds max_position_embeddings",
                _STATUS_OUT_OF_RANGE,
            )
        if any(token >= config.vocab_size for token in prompt):
            raise NativeOutOfRangeError(
                "prompt token ID is outside the loaded model vocabulary",
                _STATUS_OUT_OF_RANGE,
            )
        has_eos = 0
        eos = 0
        if eos_token_id is not None:
            eos = _checked_nonnegative_int(eos_token_id, "eos_token_id", _UINT32_MAX)
            if eos >= config.vocab_size:
                raise NativeOutOfRangeError(
                    "EOS token ID is outside the loaded model vocabulary",
                    _STATUS_OUT_OF_RANGE,
                )
            has_eos = 1
        try:
            output_array = (ctypes.c_uint32 * maximum)() if maximum else None
        except (MemoryError, OverflowError) as error:
            raise NativeOutOfMemoryError(
                "could not allocate greedy output buffer", _STATUS_OUT_OF_MEMORY
            ) from error
        required_capacity = ctypes.c_size_t(0)
        generated_count = ctypes.c_size_t(0)
        with self._lock:
            handle = self._ensure_open()
            status = int(
                self._library.jarvis_model_generate_greedy(
                    handle,
                    native_prompt,
                    len(prompt),
                    maximum,
                    has_eos,
                    eos,
                    output_array,
                    maximum,
                    ctypes.byref(required_capacity),
                    ctypes.byref(generated_count),
                )
            )
            self._runtime._raise_status(
                status, self._runtime._handle, "greedy token-ID generation failed"
            )
        return (
            [int(output_array[index]) for index in range(generated_count.value)]
            if maximum
            else []
        )

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            for generation in list(self._text_generations):
                generation.close()
            for generation in list(self._generations):
                generation.close()
            for session in list(self._sessions):
                session.close()
            handle = self._handle
            if handle is not None and handle.value:
                self._library.jarvis_model_destroy(handle)
            self._handle = None
            self._closed = True
            self._runtime._models.discard(self)

    def __enter__(self) -> Qwen3Model:
        self._ensure_open()
        return self

    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


class Qwen3Generation:
    """Thread-safe pull iterator over one token at a time from a private KV cache.

    ``cancel()`` may be called from another Python thread while ``next()`` is
    inside native inference. The C ABI observes it after the current forward;
    ``close()`` cancels then waits for in-flight calls before destroying the
    native handle. The native cache and output state are released on completion,
    cancellation, failure, or explicit close.
    """

    def __init__(
        self,
        model: Qwen3Model,
        handle: ctypes.c_void_p,
        prompt_token_count: int,
        max_new_tokens: int,
        context_limit: int,
    ) -> None:
        self._model = model
        self._library = model._library
        self._handle: ctypes.c_void_p | None = handle
        self._condition = threading.Condition(threading.RLock())
        self._next_lock = threading.Lock()
        self._active_calls = 0
        self._closing = False
        self._closed = False
        self._snapshot: dict[str, Any] = {
            "state": "ready" if max_new_tokens else "completed",
            "cancellation_requested": False,
            "generated_token_count": 0,
            "max_new_tokens": max_new_tokens,
            "context_used": prompt_token_count,
            "context_limit": context_limit,
        }

    def _enter_call(self) -> ctypes.c_void_p:
        with self._condition:
            if self._closed or self._closing or self._handle is None:
                raise NativeHandleExpiredError(
                    "native generation is closed", _STATUS_HANDLE_EXPIRED
                )
            self._active_calls += 1
            return self._handle

    def _leave_call(self) -> None:
        with self._condition:
            self._active_calls -= 1
            self._condition.notify_all()

    def _read_status(self, handle: ctypes.c_void_p) -> dict[str, Any]:
        status = _GenerationStatus()
        status.struct_size = ctypes.sizeof(_GenerationStatus)
        status.api_version = INFERENCE_API_VERSION
        result = int(
            self._library.jarvis_generation_get_status(handle, ctypes.byref(status))
        )
        self._model._runtime._raise_status(
            result,
            self._model._runtime._handle,
            "incremental generation status query failed",
        )
        return {
            "state": _GENERATION_STATES.get(int(status.state), "unknown"),
            "cancellation_requested": bool(status.cancellation_requested),
            "generated_token_count": int(status.generated_token_count),
            "max_new_tokens": int(status.max_new_tokens),
            "context_used": int(status.context_used),
            "context_limit": int(status.context_limit),
        }

    @property
    def status(self) -> dict[str, Any]:
        with self._condition:
            if self._closed:
                return dict(self._snapshot)
        handle = self._enter_call()
        try:
            snapshot = self._read_status(handle)
            with self._condition:
                self._snapshot = snapshot
            return dict(snapshot)
        finally:
            self._leave_call()

    @property
    def state(self) -> str:
        return str(self.status["state"])

    @property
    def generated_token_count(self) -> int:
        return int(self.status["generated_token_count"])

    def cancel(self) -> bool:
        with self._condition:
            if self._closed or self._closing or self._handle is None:
                return False
            self._active_calls += 1
            handle = self._handle
        try:
            result = int(self._library.jarvis_generation_cancel(handle))
            self._model._runtime._raise_status(
                result,
                self._model._runtime._handle,
                "native generation cancellation failed",
            )
            return True
        finally:
            self._leave_call()

    def __iter__(self) -> Qwen3Generation:
        return self

    def __next__(self) -> int:
        with self._condition:
            if self._closed:
                terminal = self._snapshot["state"]
                if terminal == "completed":
                    raise StopIteration
                if terminal == "cancelled":
                    raise NativeGenerationCancelledError(
                        "incremental token generation was cancelled", _STATUS_CANCELLED
                    )
                if terminal == "failed":
                    raise NativeInferenceError(
                        "incremental token generation failed", _STATUS_INFERENCE_FAILED
                    )
                raise NativeHandleExpiredError(
                    "native generation is closed", _STATUS_HANDLE_EXPIRED
                )
        if not self._next_lock.acquire(blocking=False):
            raise NativeOperationInProgressError(
                "another token poll is executing for this generation",
                _STATUS_OPERATION_IN_PROGRESS,
            )
        pending_error: BaseException | None = None
        token: int | None = None
        completed = False
        handle: ctypes.c_void_p | None = None
        try:
            handle = self._enter_call()
            output = ctypes.c_uint32(0)
            has_token = ctypes.c_uint32(0)
            result = int(
                self._library.jarvis_generation_next(
                    handle, ctypes.byref(output), ctypes.byref(has_token)
                )
            )
            if result == _STATUS_OK:
                snapshot = self._read_status(handle)
                with self._condition:
                    self._snapshot = snapshot
                if has_token.value:
                    token = int(output.value)
                else:
                    completed = snapshot["state"] == "completed"
                    if not completed:
                        pending_error = NativeError(
                            "native generation stopped without a terminal state",
                            _STATUS_INTERNAL_ERROR,
                        )
            else:
                try:
                    snapshot = self._read_status(handle)
                    with self._condition:
                        self._snapshot = snapshot
                except Exception:
                    pass
                try:
                    self._model._runtime._raise_status(
                        result,
                        self._model._runtime._handle,
                        "incremental token generation failed",
                    )
                except BaseException as error:
                    pending_error = error
        except BaseException as error:
            pending_error = error
        finally:
            if handle is not None:
                self._leave_call()
            self._next_lock.release()

        if pending_error is not None:
            with self._condition:
                if isinstance(pending_error, NativeGenerationCancelledError):
                    self._snapshot["state"] = "cancelled"
                    self._snapshot["cancellation_requested"] = True
                elif not isinstance(pending_error, NativeOperationInProgressError):
                    self._snapshot["state"] = "failed"
            self.close()
            raise pending_error
        if completed:
            self.close()
            raise StopIteration
        if token is None:
            self.close()
            raise NativeError(
                "native generation returned no token", _STATUS_INTERNAL_ERROR
            )
        return token

    def close(self) -> None:
        with self._condition:
            if self._closed:
                return
            if self._closing:
                while not self._closed:
                    self._condition.wait()
                return
            self._closing = True
            handle = self._handle
            should_cancel = self._snapshot["state"] in {"ready", "running"}
            if should_cancel and handle is not None and handle.value:
                self._active_calls += 1
        if should_cancel and handle is not None and handle.value:
            try:
                self._library.jarvis_generation_cancel(handle)
            finally:
                self._leave_call()
        with self._condition:
            while self._active_calls:
                self._condition.wait()
            handle = self._handle
            if self._snapshot["state"] in {"ready", "running"}:
                self._snapshot["state"] = "cancelled"
                self._snapshot["cancellation_requested"] = True
            self._handle = None
            self._closed = True
            self._condition.notify_all()
        if handle is not None and handle.value:
            self._library.jarvis_generation_destroy(handle)
        self._model._generations.discard(self)

    def __enter__(self) -> Qwen3Generation:
        with self._condition:
            if self._closed:
                raise NativeHandleExpiredError(
                    "native generation is closed", _STATUS_HANDLE_EXPIRED
                )
        return self

    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


class Qwen3TextGeneration:
    """Thread-safe pull iterator over native UTF-8 text chunks.

    Polls return only complete UTF-8 strings. ``cancel()`` can be called from a
    separate Python thread, and ``close()`` cancels/waits for in-flight native
    calls before destroying the C handle. A context-limited response is yielded
    normally; inspect ``status`` for the ``partial`` state and stop reason.
    """

    _TERMINAL_STATES = {"completed", "partial", "cancelled", "failed"}

    def __init__(self, model: Qwen3Model, handle: ctypes.c_void_p) -> None:
        self._model = model
        self._library = model._library
        self._handle: ctypes.c_void_p | None = handle
        self._condition = threading.Condition(threading.RLock())
        self._next_lock = threading.Lock()
        self._active_calls = 0
        self._closing = False
        self._closed = False
        self._snapshot: dict[str, Any] = {
            "state": "ready",
            "stop_reason": "none",
            "cancellation_requested": False,
            "error_code": _STATUS_OK,
            "generated_token_count": 0,
            "requested_max_new_tokens": 0,
            "effective_max_new_tokens": 0,
            "context_used": 0,
            "context_limit": 0,
        }

    def _enter_call(self) -> ctypes.c_void_p:
        with self._condition:
            if self._closed or self._closing or self._handle is None:
                raise NativeHandleExpiredError(
                    "native text generation is closed", _STATUS_HANDLE_EXPIRED
                )
            self._active_calls += 1
            return self._handle

    def _leave_call(self) -> None:
        with self._condition:
            self._active_calls -= 1
            self._condition.notify_all()

    def _read_status(self, handle: ctypes.c_void_p) -> dict[str, Any]:
        status = _TextGenerationStatus()
        status.struct_size = ctypes.sizeof(_TextGenerationStatus)
        status.api_version = INFERENCE_API_VERSION
        result = int(
            self._library.jarvis_text_generation_get_status(
                handle, ctypes.byref(status)
            )
        )
        self._model._runtime._raise_status(
            result,
            self._model._runtime._handle,
            "text-generation status query failed",
        )
        return {
            "state": _TEXT_GENERATION_STATES.get(int(status.state), "unknown"),
            "stop_reason": _TEXT_STOP_REASONS.get(int(status.stop_reason), "unknown"),
            "cancellation_requested": bool(status.cancellation_requested),
            "error_code": int(status.error_code),
            "generated_token_count": int(status.generated_token_count),
            "requested_max_new_tokens": int(status.requested_max_new_tokens),
            "effective_max_new_tokens": int(status.effective_max_new_tokens),
            "context_used": int(status.context_used),
            "context_limit": int(status.context_limit),
        }

    @property
    def status(self) -> dict[str, Any]:
        with self._condition:
            if self._closed:
                return dict(self._snapshot)
        handle = self._enter_call()
        try:
            snapshot = self._read_status(handle)
            with self._condition:
                self._snapshot = snapshot
            return dict(snapshot)
        finally:
            self._leave_call()

    @property
    def state(self) -> str:
        return str(self.status["state"])

    @property
    def generated_token_count(self) -> int:
        return int(self.status["generated_token_count"])

    def cancel(self) -> bool:
        with self._condition:
            if self._closed or self._closing or self._handle is None:
                return False
            self._active_calls += 1
            handle = self._handle
        try:
            result = int(self._library.jarvis_text_generation_cancel(handle))
            self._model._runtime._raise_status(
                result,
                self._model._runtime._handle,
                "native text-generation cancellation failed",
            )
            return True
        finally:
            self._leave_call()

    def __iter__(self) -> Qwen3TextGeneration:
        return self

    def __next__(self) -> str:
        with self._condition:
            if self._closed:
                terminal = self._snapshot["state"]
                if terminal in {"completed", "partial"}:
                    raise StopIteration
                if terminal == "cancelled":
                    raise NativeGenerationCancelledError(
                        "native text generation was cancelled", _STATUS_CANCELLED
                    )
                if terminal == "failed":
                    error_code = int(self._snapshot.get("error_code", 0))
                    if error_code in _STATUS_EXCEPTIONS:
                        self._model._runtime._raise_status(
                            error_code,
                            self._model._runtime._handle,
                            "native text generation failed",
                        )
                    raise NativeInferenceError(
                        "native text generation failed", _STATUS_INFERENCE_FAILED
                    )
                raise NativeHandleExpiredError(
                    "native text generation is closed", _STATUS_HANDLE_EXPIRED
                )
        if not self._next_lock.acquire(blocking=False):
            raise NativeOperationInProgressError(
                "another text poll is executing for this generation",
                _STATUS_OPERATION_IN_PROGRESS,
            )

        pending_error: BaseException | None = None
        text_chunk: str | None = None
        terminal_state: str | None = None
        handle: ctypes.c_void_p | None = None
        try:
            handle = self._enter_call()
            required = ctypes.c_size_t(0)
            has_chunk = ctypes.c_uint32(0)
            result = int(
                self._library.jarvis_text_generation_next(
                    handle, None, 0, ctypes.byref(required), ctypes.byref(has_chunk)
                )
            )
            if result == _STATUS_BUFFER_TOO_SMALL:
                if not has_chunk.value or required.value <= 1:
                    raise NativeError(
                        "native text poll requested a buffer without a text chunk",
                        _STATUS_INTERNAL_ERROR,
                    )
                try:
                    output = ctypes.create_string_buffer(required.value)
                except (MemoryError, OverflowError) as error:
                    raise NativeOutOfMemoryError(
                        "could not allocate native text chunk buffer",
                        _STATUS_OUT_OF_MEMORY,
                    ) from error
                result = int(
                    self._library.jarvis_text_generation_next(
                        handle,
                        output,
                        len(output),
                        ctypes.byref(required),
                        ctypes.byref(has_chunk),
                    )
                )
                self._model._runtime._raise_status(
                    result,
                    self._model._runtime._handle,
                    "native text chunk retrieval failed",
                )
                if not has_chunk.value or required.value > len(output):
                    raise NativeError(
                        "native text chunk retrieval returned inconsistent lengths",
                        _STATUS_INTERNAL_ERROR,
                    )
                try:
                    text_chunk = output.raw[: required.value - 1].decode(
                        "utf-8", errors="strict"
                    )
                except UnicodeDecodeError as error:
                    raise NativeError(
                        "native text generation returned invalid UTF-8",
                        _STATUS_INTERNAL_ERROR,
                    ) from error
            elif result != _STATUS_OK:
                self._model._runtime._raise_status(
                    result,
                    self._model._runtime._handle,
                    "native text-generation poll failed",
                )
            elif has_chunk.value:
                raise NativeError(
                    "native text poll reported a chunk without output capacity",
                    _STATUS_INTERNAL_ERROR,
                )

            snapshot = self._read_status(handle)
            with self._condition:
                self._snapshot = snapshot
            if text_chunk is None:
                state = snapshot["state"]
                if state in {"completed", "partial"}:
                    terminal_state = state
                elif state == "cancelled":
                    pending_error = NativeGenerationCancelledError(
                        "native text generation was cancelled", _STATUS_CANCELLED
                    )
                elif state == "failed":
                    error_code = int(snapshot["error_code"])
                    if error_code in _STATUS_EXCEPTIONS:
                        try:
                            self._model._runtime._raise_status(
                                error_code,
                                self._model._runtime._handle,
                                "native text generation failed",
                            )
                        except BaseException as error:
                            pending_error = error
                    if pending_error is None:
                        pending_error = NativeInferenceError(
                            "native text generation failed", _STATUS_INFERENCE_FAILED
                        )
                else:
                    pending_error = NativeError(
                        "native text generation produced no text but is not terminal",
                        _STATUS_INTERNAL_ERROR,
                    )
            elif snapshot["state"] in {"completed", "partial"}:
                terminal_state = str(snapshot["state"])
        except BaseException as error:
            pending_error = error
        finally:
            if handle is not None:
                self._leave_call()
            self._next_lock.release()

        if pending_error is not None:
            with self._condition:
                if isinstance(pending_error, NativeGenerationCancelledError):
                    self._snapshot["state"] = "cancelled"
                    self._snapshot["stop_reason"] = "cancelled"
                    self._snapshot["cancellation_requested"] = True
                elif not isinstance(pending_error, NativeOperationInProgressError):
                    if self._snapshot.get("state") != "failed":
                        self._snapshot["state"] = "failed"
                    if self._snapshot.get("stop_reason") == "none":
                        self._snapshot["stop_reason"] = "error"
            self.close()
            raise pending_error
        if terminal_state is not None:
            self.close()
            if text_chunk is None:
                raise StopIteration
        if text_chunk is None:
            self.close()
            raise NativeError(
                "native text generation returned no chunk", _STATUS_INTERNAL_ERROR
            )
        return text_chunk

    def close(self) -> None:
        with self._condition:
            if self._closed:
                return
            if self._closing:
                while not self._closed:
                    self._condition.wait()
                return
            self._closing = True
            handle = self._handle
            should_cancel = self._snapshot["state"] in {"ready", "running"}
            if should_cancel and handle is not None and handle.value:
                self._active_calls += 1
        if should_cancel and handle is not None and handle.value:
            try:
                self._library.jarvis_text_generation_cancel(handle)
            finally:
                self._leave_call()
        with self._condition:
            while self._active_calls:
                self._condition.wait()
            handle = self._handle
            if self._snapshot["state"] in {"ready", "running"}:
                self._snapshot["state"] = "cancelled"
                self._snapshot["stop_reason"] = "cancelled"
                self._snapshot["cancellation_requested"] = True
            self._handle = None
            self._closed = True
            self._condition.notify_all()
        if handle is not None and handle.value:
            self._library.jarvis_text_generation_destroy(handle)
        self._model._text_generations.discard(self)

    def __enter__(self) -> Qwen3TextGeneration:
        with self._condition:
            if self._closed:
                raise NativeHandleExpiredError(
                    "native text generation is closed", _STATUS_HANDLE_EXPIRED
                )
        return self

    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


class Qwen3Session:
    """Independent cached token-ID context associated with a Qwen3 model."""

    def __init__(
        self, model: Qwen3Model, handle: ctypes.c_void_p, batch_size: int
    ) -> None:
        self._model = model
        self._library = model._library
        self._handle: ctypes.c_void_p | None = handle
        self._batch_size = batch_size
        self._closed = False
        self._lock = threading.RLock()

    def _ensure_open(self) -> ctypes.c_void_p:
        if self._closed or self._handle is None:
            raise NativeHandleExpiredError(
                "native session is closed", _STATUS_HANDLE_EXPIRED
            )
        self._model._ensure_open()
        return self._handle

    @property
    def batch_size(self) -> int:
        return self._batch_size

    def _status(self) -> _SessionStatus:
        handle = self._ensure_open()
        status = _SessionStatus()
        status.struct_size = ctypes.sizeof(_SessionStatus)
        status.api_version = INFERENCE_API_VERSION
        result = int(
            self._library.jarvis_session_get_status(handle, ctypes.byref(status))
        )
        self._model._runtime._raise_status(
            result, self._model._runtime._handle, "session status query failed"
        )
        return status

    @property
    def sequence_length(self) -> int:
        with self._lock:
            return int(self._status().sequence_length)

    @property
    def context_limit(self) -> int:
        with self._lock:
            return int(self._status().context_limit)

    def reset(self) -> None:
        with self._lock:
            handle = self._ensure_open()
            status = int(self._library.jarvis_session_reset(handle))
            self._model._runtime._raise_status(
                status, self._model._runtime._handle, "session reset failed"
            )

    def forward(self, token_ids: Sequence[int] | Sequence[Sequence[int]]) -> Logits:
        try:
            rows_or_flat = list(token_ids)
        except TypeError as error:
            raise TypeError(
                "token_ids must be a flat sequence or a batch of sequences"
            ) from error
        if not rows_or_flat:
            raise ValueError("token_ids must be nonempty")
        first = rows_or_flat[0]
        if isinstance(first, int) and not isinstance(first, bool):
            rows = [rows_or_flat]
        else:
            try:
                rows = [list(row) for row in rows_or_flat]
            except TypeError as error:
                raise TypeError(
                    "token_ids must be a flat sequence or a batch of sequences"
                ) from error
        if len(rows) != self._batch_size:
            raise ValueError(
                f"token_ids contains {len(rows)} rows; session batch size is {self._batch_size}"
            )
        sequence_length = len(rows[0])
        if sequence_length == 0 or any(len(row) != sequence_length for row in rows):
            raise ValueError(
                "every batch row must contain the same nonzero number of token IDs"
            )
        flat, native_tokens = _marshal_token_ids(
            (token for row in rows for token in row), "token_ids"
        )
        config = self._model.config
        element_count = self._batch_size * sequence_length * config.vocab_size
        if element_count > ctypes.c_size_t(-1).value // ctypes.sizeof(ctypes.c_float):
            raise NativeOutOfMemoryError(
                "logits output size overflows the Python buffer size",
                _STATUS_OUT_OF_MEMORY,
            )
        required = ctypes.c_size_t(0)
        with self._lock:
            handle = self._ensure_open()
            current = int(self._status().sequence_length)
            if (
                current > config.max_position_embeddings
                or sequence_length > config.max_position_embeddings - current
            ):
                raise NativeOutOfRangeError(
                    "session input exceeds max_position_embeddings",
                    _STATUS_OUT_OF_RANGE,
                )
            try:
                raw_buffer = bytearray(element_count * ctypes.sizeof(ctypes.c_float))
                native_logits = (ctypes.c_float * element_count).from_buffer(raw_buffer)
            except (MemoryError, OverflowError, ValueError) as error:
                raise NativeOutOfMemoryError(
                    "could not allocate the caller-owned logits buffer",
                    _STATUS_OUT_OF_MEMORY,
                ) from error
            status = int(
                self._library.jarvis_session_forward(
                    handle,
                    native_tokens,
                    len(flat),
                    sequence_length,
                    native_logits,
                    element_count,
                    ctypes.byref(required),
                )
            )
            self._model._runtime._raise_status(
                status, self._model._runtime._handle, "token-ID forward failed"
            )
        if required.value != element_count:
            raise NativeError(
                "native logits element count did not match the model config",
                _STATUS_INTERNAL_ERROR,
            )
        return Logits(self._batch_size, sequence_length, config.vocab_size, raw_buffer)

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            handle = self._handle
            if handle is not None and handle.value:
                self._library.jarvis_session_destroy(handle)
            self._handle = None
            self._closed = True
            self._model._sessions.discard(self)

    def __enter__(self) -> Qwen3Session:
        self._ensure_open()
        return self

    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


__all__ = [
    "ExperimentalNativeRuntime",
    "Logits",
    "NativeAbiMismatchError",
    "NativeBufferTooSmallError",
    "NativeError",
    "NativeGenerationCancelledError",
    "NativeHandleExpiredError",
    "NativeInferenceError",
    "NativeOperationInProgressError",
    "NativeInvalidArgumentError",
    "NativeLibraryUnavailableError",
    "NativeModelAlreadyLoadedError",
    "NativeModelLoadError",
    "NativeModelNotReadyError",
    "NativeOutOfMemoryError",
    "NativeOutOfRangeError",
    "Qwen3Config",
    "Qwen3Generation",
    "Qwen3Model",
    "Qwen3Session",
]
