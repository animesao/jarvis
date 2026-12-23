"""Application adapter over the native Qwen3 runtime and Python bridge."""

from __future__ import annotations

import json
import os
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator

from .contracts import BackendError, BackendStatus, ErrorCategory
from .prompts import SYSTEM_PROMPTS


class NativeBackendAdapter:
    """Own the native runtime, Qwen3 model, tokenizer, and chat generations.

    Application chat uses the native text-generation API only when every runtime,
    tokenizer-provenance, and official-checkpoint readiness gate passes. Missing
    models or trust evidence are errors, never a reason to invoke another runtime.
    """

    identity = "native"
    _MAX_CONVERSATION_ID_CHARS = 256
    _MAX_REPLY_CHARS = 131_072

    def __init__(
        self,
        config: dict,
        *,
        runtime_factory: Callable[..., Any] | None = None,
    ) -> None:
        self.config = config
        self._runtime_factory = runtime_factory
        self._bridge_module: Any | None = None
        self._condition = threading.Condition(threading.RLock())
        self._runtime: Any | None = None
        self._model: Any | None = None
        self._tokenizer: Any | None = None
        self._tokenizer_path: str | None = None
        self._sessions: dict[str, tuple[int, Any]] = {}
        self._active_generations: dict[str, tuple[str, Any]] = {}
        self._model_generation = 0
        self._model_loading = False
        self._tokenizer_loading = False
        self._capabilities: dict[str, Any] = {}
        self._initialization_state = "not_started"
        self._initializing = False
        self._closed = False
        self._runtime_error: BackendError | None = None
        self._checkpoint_error: BackendError | None = None
        self._runtime_initialization_ms = 0.0
        self._model_load_ms = 0.0
        self._session_creation_ms = 0.0
        self._token_forward_ms = 0.0
        self._greedy_generation_ms = 0.0
        self._stream_generation_ms = 0.0
        self._routing_ms = 0.0

    @property
    def loaded(self) -> bool:
        """True only when a native model handle exists; not a production-ready claim."""
        with self._condition:
            return self._model is not None

    @property
    def loading(self) -> bool:
        with self._condition:
            return self._initializing

    @property
    def error(self) -> str | None:
        status = self.status()
        if status._error is None:
            return None
        return status._error.diagnostic_message

    def _native_module(self) -> Any:
        if self._bridge_module is None:
            try:
                from neural_runtime import bridge

                self._bridge_module = bridge
            except Exception as error:  # noqa: BLE001 - bridge import is an optional runtime boundary
                raise BackendError(
                    ErrorCategory.RUNTIME_LIBRARY_MISSING,
                    self.identity,
                    f"could not import native Python bridge: {error}",
                ) from error
        return self._bridge_module

    def _native_error(self, error: Exception, operation: str) -> BackendError:
        if isinstance(error, BackendError):
            return error
        module = self._bridge_module
        name = type(error).__name__
        status_code = getattr(error, "status_code", None)
        detail = str(error) or name
        detail_lower = detail.lower()
        category = ErrorCategory.INFERENCE_FAILURE
        if name == "NativeLibraryUnavailableError":
            category = ErrorCategory.RUNTIME_LIBRARY_MISSING
        elif name == "NativeAbiMismatchError" or status_code == 2:
            category = ErrorCategory.ABI_MISMATCH
        elif name == "NativeOutOfMemoryError" or status_code == 3:
            category = ErrorCategory.RESOURCE_EXHAUSTION
        elif name == "NativeModelLoadError" or status_code == 8:
            category = ErrorCategory.CHECKPOINT_INVALID
        elif name == "NativeModelNotReadyError" or status_code == 6:
            category = ErrorCategory.MODEL_NOT_READY
        elif name in {"NativeContextOverflowError"} or status_code == 16:
            category = ErrorCategory.CONTEXT_OVERFLOW
        elif name == "NativeOutOfRangeError" or status_code == 9:
            category = (
                ErrorCategory.CONTEXT_OVERFLOW
                if any(
                    word in detail_lower
                    for word in ("context", "position", "sequence length")
                )
                else ErrorCategory.INVALID_INPUT
            )
        elif name in {
            "NativeTokenizerLoadError",
            "NativeTemplateUnsupportedError",
        } or status_code in {14, 18}:
            category = ErrorCategory.TOKENIZER_MISSING
        elif name in {
            "NativeInvalidUtf8Error",
            "NativeUnknownTokenError",
        } or status_code in {15, 17}:
            category = ErrorCategory.INVALID_INPUT
        elif name in {
            "NativeInvalidArgumentError",
            "NativeBufferTooSmallError",
        } or status_code in {1, 5}:
            category = ErrorCategory.INVALID_INPUT
        elif name == "NativeGenerationCancelledError" or status_code == 12:
            category = ErrorCategory.REQUEST_CANCELLED
        elif name in {"NativeHandleExpiredError"} or status_code == 11:
            category = ErrorCategory.SESSION_FAILURE
        elif name == "NativeOperationInProgressError" or status_code == 13:
            category = ErrorCategory.OPERATION_IN_PROGRESS
        elif name == "NativeInferenceError" or status_code == 10:
            category = ErrorCategory.INFERENCE_FAILURE
        elif module is not None and isinstance(
            error, getattr(module, "NativeError", ())
        ):
            category = ErrorCategory.INFERENCE_FAILURE
        return BackendError(
            category,
            self.identity,
            f"{operation}: {detail}",
        )

    def initialize(self) -> None:
        """Discover/load the native library, check ABI versions, and create runtime.

        Model and tokenizer artifacts are opened only by the explicitly gated text
        preparation path. Initialization itself never downloads or substitutes data.
        """
        with self._condition:
            if self._closed:
                raise BackendError(
                    ErrorCategory.SESSION_FAILURE,
                    self.identity,
                    "native backend has been shut down",
                )
            if self._runtime is not None:
                return
            if self._initializing:
                while self._initializing:
                    self._condition.wait()
                if self._runtime is not None:
                    return
                if self._runtime_error is not None:
                    raise self._runtime_error
            if self._runtime_error is not None:
                raise self._runtime_error
            self._initializing = True
            self._initialization_state = "initializing"

        started = time.perf_counter()
        runtime: Any | None = None
        try:
            module = self._native_module()
            factory = self._runtime_factory or module.ExperimentalNativeRuntime
            library_path = self.config.get("native_library") or None
            memory_limit = self.config.get("native_memory_limit_bytes", 0)
            runtime = factory(
                library_path=library_path,
                memory_limit_bytes=memory_limit,
            )
            capabilities = runtime.capabilities
            runtime_status = runtime.status
            if not isinstance(capabilities, dict) or not isinstance(
                runtime_status, dict
            ):
                raise BackendError(
                    ErrorCategory.INTERNAL_ERROR,
                    self.identity,
                    "native runtime returned malformed capability or status data",
                )
            with self._condition:
                self._runtime = runtime
                self._capabilities = dict(capabilities)
                self._runtime_error = None
                self._initialization_state = "initialized"
                self._runtime_initialization_ms = (
                    time.perf_counter() - started
                ) * 1000.0
                self._initializing = False
                self._condition.notify_all()
        except Exception as error:  # noqa: BLE001 - convert all boundary failures
            if runtime is not None:
                try:
                    runtime.close()
                except Exception:
                    pass
            wrapped = self._native_error(error, "native runtime initialization failed")
            with self._condition:
                self._runtime_error = wrapped
                self._initialization_state = "failed"
                self._runtime_initialization_ms = (
                    time.perf_counter() - started
                ) * 1000.0
                self._initializing = False
                self._condition.notify_all()
            raise wrapped from error

    def record_routing_time(self, elapsed_ms: float) -> None:
        with self._condition:
            self._routing_ms = max(0.0, float(elapsed_ms))

    def _checkpoint_assessment(self) -> tuple[str, Path | None, BackendError | None]:
        configured = self.config.get("native_model_path")
        if not isinstance(configured, str) or not configured.strip():
            return (
                "unconfigured",
                None,
                BackendError(
                    ErrorCategory.MODEL_CONFIGURATION_UNAVAILABLE,
                    self.identity,
                    "native_model_path is empty",
                ),
            )
        path = Path(configured).expanduser()
        if not path.is_absolute():
            return (
                "invalid_configuration",
                None,
                BackendError(
                    ErrorCategory.CONFIGURATION_INVALID,
                    self.identity,
                    "native_model_path must be an absolute local filesystem path",
                ),
            )
        if not path.exists() or not path.is_dir():
            return (
                "missing",
                path,
                BackendError(
                    ErrorCategory.MODEL_MISSING,
                    self.identity,
                    "configured native checkpoint directory does not exist",
                ),
            )
        config_path = path / "config.json"
        if not config_path.is_file():
            return (
                "configuration_unavailable",
                path,
                BackendError(
                    ErrorCategory.MODEL_CONFIGURATION_UNAVAILABLE,
                    self.identity,
                    "checkpoint has no config.json",
                ),
            )
        try:
            config = json.loads(config_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as error:
            return (
                "invalid",
                path,
                BackendError(
                    ErrorCategory.CHECKPOINT_INVALID,
                    self.identity,
                    f"checkpoint config cannot be parsed: {error}",
                ),
            )
        if not isinstance(config, dict) or config.get("model_type") != "qwen3":
            return (
                "invalid",
                path,
                BackendError(
                    ErrorCategory.CHECKPOINT_INVALID,
                    self.identity,
                    "checkpoint config is not a supported Qwen3 model config",
                ),
            )
        index_path = path / "model.safetensors.index.json"
        weights_path = path / "model.safetensors"
        if index_path.is_file():
            try:
                index = json.loads(index_path.read_text(encoding="utf-8"))
                weight_map = (
                    index.get("weight_map") if isinstance(index, dict) else None
                )
            except (OSError, UnicodeError, json.JSONDecodeError) as error:
                return (
                    "invalid",
                    path,
                    BackendError(
                        ErrorCategory.CHECKPOINT_INVALID,
                        self.identity,
                        f"checkpoint shard index cannot be parsed: {error}",
                    ),
                )
            if not isinstance(weight_map, dict) or not weight_map:
                return (
                    "invalid",
                    path,
                    BackendError(
                        ErrorCategory.CHECKPOINT_INVALID,
                        self.identity,
                        "checkpoint shard index has no nonempty weight_map",
                    ),
                )
            shard_values = list(weight_map.values())
            if any(
                not isinstance(name, str)
                or not name
                or Path(name).name != name
                or "/" in name
                or chr(92) in name
                or ":" in name
                or name in {".", ".."}
                for name in shard_values
            ):
                return (
                    "invalid",
                    path,
                    BackendError(
                        ErrorCategory.CHECKPOINT_INVALID,
                        self.identity,
                        "checkpoint shard index contains an unsafe shard filename",
                    ),
                )
            shard_names = set(shard_values)
            missing = [name for name in shard_names if not (path / name).is_file()]
            if missing:
                return (
                    "missing",
                    path,
                    BackendError(
                        ErrorCategory.MODEL_MISSING,
                        self.identity,
                        "one or more Safetensors shards referenced by the index are missing",
                    ),
                )
            if any((path / name).stat().st_size <= 0 for name in shard_names):
                return (
                    "invalid",
                    path,
                    BackendError(
                        ErrorCategory.CHECKPOINT_INVALID,
                        self.identity,
                        "one or more Safetensors shards are empty",
                    ),
                )
        elif not weights_path.is_file():
            return (
                "missing",
                path,
                BackendError(
                    ErrorCategory.MODEL_MISSING,
                    self.identity,
                    "checkpoint has no model.safetensors or Safetensors index",
                ),
            )
        elif weights_path.stat().st_size <= 0:
            return (
                "invalid",
                path,
                BackendError(
                    ErrorCategory.CHECKPOINT_INVALID,
                    self.identity,
                    "checkpoint Safetensors file is empty",
                ),
            )
        return "configured_unverified", path, None

    def _capability(self, name: str) -> bool:
        with self._condition:
            return bool(self._capabilities.get(name, False))

    def _text_generation_gate_error(self) -> BackendError | None:
        """Return a fail-closed error unless every production text gate is true."""
        if not self._capability("tokenizer_integration"):
            return BackendError(
                ErrorCategory.TOKENIZER_MISSING,
                self.identity,
                "the native library does not expose the pinned Qwen3 tokenizer API",
            )
        if not self._capability("text_generation_api"):
            return BackendError(
                ErrorCategory.INFERENCE_UNAVAILABLE,
                self.identity,
                "the native library does not expose text-generation streaming",
            )
        if not self._capability("official_qwen3_0_6b_checkpoint_validated"):
            return BackendError(
                ErrorCategory.MODEL_NOT_READY,
                self.identity,
                "the official Qwen3-0.6B checkpoint has not been independently validated",
            )
        if not self._capability("tokenizer_assets_provenance_verified"):
            return BackendError(
                ErrorCategory.TOKENIZER_MISSING,
                self.identity,
                "pinned tokenizer assets have not been independently verified against their upstream revision",
            )
        if not self._capability("text_generation"):
            return BackendError(
                ErrorCategory.INFERENCE_UNAVAILABLE,
                self.identity,
                "native text generation is not enabled for production",
            )
        return None

    def _ensure_tokenizer(self, runtime: Any) -> Any:
        configured = self.config.get("native_tokenizer_path")
        if not isinstance(configured, str) or not configured.strip():
            raise BackendError(
                ErrorCategory.TOKENIZER_MISSING,
                self.identity,
                "native_tokenizer_path is empty; configure the pinned local tokenizer asset directory",
            )
        path = Path(configured).expanduser()
        if not path.is_absolute() or not path.is_dir():
            raise BackendError(
                ErrorCategory.TOKENIZER_MISSING,
                self.identity,
                "native_tokenizer_path must name an existing absolute local asset directory",
            )
        normalized_path = os.fspath(path.resolve())

        with self._condition:
            while self._tokenizer_loading:
                self._condition.wait()
            if self._closed:
                raise BackendError(
                    ErrorCategory.SESSION_FAILURE,
                    self.identity,
                    "native backend has been shut down",
                )
            if self._tokenizer is not None and self._tokenizer_path == normalized_path:
                return self._tokenizer
            previous = self._tokenizer
            self._tokenizer = None
            self._tokenizer_path = None
            self._tokenizer_loading = True

        try:
            if previous is not None:
                previous.close()
            tokenizer = runtime.load_tokenizer(normalized_path)
        except Exception as error:  # noqa: BLE001 - translate tokenizer bridge errors
            wrapped = self._native_error(error, "native tokenizer load failed")
            if wrapped.category is ErrorCategory.INFERENCE_FAILURE:
                wrapped.category = ErrorCategory.TOKENIZER_MISSING
            with self._condition:
                self._checkpoint_error = wrapped
                self._tokenizer_loading = False
                self._condition.notify_all()
            raise wrapped from error

        with self._condition:
            self._tokenizer = tokenizer
            self._tokenizer_path = normalized_path
            self._checkpoint_error = None
            self._tokenizer_loading = False
            self._condition.notify_all()
            return tokenizer

    def prepare_text_generation(self) -> None:
        """Load no external runtime; require local assets and all trust gates first."""
        self.initialize()
        checkpoint_state, _, checkpoint_error = self._checkpoint_assessment()
        if checkpoint_error is not None:
            with self._condition:
                self._checkpoint_error = checkpoint_error
            raise checkpoint_error
        if checkpoint_state != "configured_unverified":
            raise BackendError(
                ErrorCategory.MODEL_NOT_READY,
                self.identity,
                "native checkpoint is not ready for application text generation",
            )

        gate_error = self._text_generation_gate_error()
        if gate_error is not None:
            raise gate_error

        with self._condition:
            runtime = self._runtime
        if runtime is None:
            raise BackendError(
                ErrorCategory.RUNTIME_LIBRARY_MISSING,
                self.identity,
                "native runtime was not initialized",
            )
        self._ensure_tokenizer(runtime)
        self._ensure_model_for_token_ids()
        status = self.status(selected=True)
        if not status.text_generation_ready:
            raise status._error or BackendError(
                ErrorCategory.MODEL_NOT_READY,
                self.identity,
                "native model and tokenizer did not pass the text-generation readiness check",
            )

    def _ensure_model_for_token_ids(self) -> Any:
        self.initialize()
        with self._condition:
            while self._model_loading:
                self._condition.wait()
            if self._closed:
                raise BackendError(
                    ErrorCategory.SESSION_FAILURE,
                    self.identity,
                    "native backend has been shut down",
                )
            if self._model is not None:
                return self._model
            runtime = self._runtime
            self._model_loading = True

        state, path, error = self._checkpoint_assessment()
        if error is not None:
            with self._condition:
                self._checkpoint_error = error
                self._model_loading = False
                self._condition.notify_all()
            raise error
        if state != "configured_unverified" or path is None or runtime is None:
            error = BackendError(
                ErrorCategory.MODEL_NOT_READY,
                self.identity,
                "native model is not configured for token-ID inference",
            )
            with self._condition:
                self._checkpoint_error = error
                self._model_loading = False
                self._condition.notify_all()
            raise error
        if not self._capability("token_id_forward"):
            error = BackendError(
                ErrorCategory.INFERENCE_UNAVAILABLE,
                self.identity,
                "native API does not advertise token-ID forward",
            )
            with self._condition:
                self._checkpoint_error = error
                self._model_loading = False
                self._condition.notify_all()
            raise error

        started = time.perf_counter()
        try:
            model = runtime.load_model(os.fspath(path))
        except Exception as error:  # noqa: BLE001 - convert native load statuses
            wrapped = self._native_error(error, "native checkpoint load failed")
            with self._condition:
                self._checkpoint_error = wrapped
                self._model_load_ms = (time.perf_counter() - started) * 1000.0
                self._model_loading = False
                self._condition.notify_all()
            raise wrapped from error
        with self._condition:
            if self._closed:
                self._model_loading = False
                self._condition.notify_all()
                model.close()
                raise BackendError(
                    ErrorCategory.SESSION_FAILURE,
                    self.identity,
                    "native backend was shut down during model initialization",
                )
            self._model = model
            self._model_generation += 1
            self._checkpoint_error = None
            self._model_load_ms = (time.perf_counter() - started) * 1000.0
            self._model_loading = False
            self._condition.notify_all()
            return model

    def _validate_conversation_id(self, conversation_id: str) -> None:
        if not isinstance(conversation_id, str) or not conversation_id.strip():
            raise BackendError(
                ErrorCategory.INVALID_INPUT,
                self.identity,
                "conversation_id must be a nonempty string",
            )
        if len(conversation_id) > self._MAX_CONVERSATION_ID_CHARS:
            raise BackendError(
                ErrorCategory.INVALID_INPUT,
                self.identity,
                "conversation_id exceeds the supported length",
            )

    def _conversation_session(self, conversation_id: str, model: Any) -> Any:
        self._validate_conversation_id(conversation_id)
        if not self._capability("independent_session_kv_cache"):
            raise BackendError(
                ErrorCategory.INFERENCE_UNAVAILABLE,
                self.identity,
                "native API does not advertise independent session KV caches",
            )
        with self._condition:
            if self._closed:
                raise BackendError(
                    ErrorCategory.SESSION_FAILURE,
                    self.identity,
                    "native backend has been shut down",
                )
            entry = self._sessions.get(conversation_id)
            if entry is not None and entry[0] == self._model_generation:
                return entry[1]
            if entry is not None:
                try:
                    entry[1].close()
                finally:
                    self._sessions.pop(conversation_id, None)
            started = time.perf_counter()
            try:
                session = model.create_session(batch_size=1)
            except Exception as error:  # noqa: BLE001 - convert session creation statuses
                raise self._native_error(
                    error, "native session creation failed"
                ) from error
            self._session_creation_ms = (time.perf_counter() - started) * 1000.0
            self._sessions[conversation_id] = (self._model_generation, session)
            return session

    def forward_token_ids(self, conversation_id: str, token_ids: Iterable[int]) -> Any:
        """Run token-ID forward for one isolated conversation; never accepts text."""
        self._validate_conversation_id(conversation_id)
        started = time.perf_counter()
        model = self._ensure_model_for_token_ids()
        session = self._conversation_session(conversation_id, model)
        try:
            result = session.forward(token_ids)
        except Exception as error:  # noqa: BLE001 - translate bridge status exceptions
            raise self._native_error(error, "native token-ID forward failed") from error
        finally:
            with self._condition:
                self._token_forward_ms = (time.perf_counter() - started) * 1000.0
        return result

    def generate_token_ids(
        self,
        prompt_token_ids: Iterable[int],
        max_new_tokens: int,
        eos_token_id: int | None = None,
    ) -> list[int]:
        """Use stateless greedy token-ID generation, with no text decoding."""
        started = time.perf_counter()
        model = self._ensure_model_for_token_ids()
        if not self._capability("greedy_generation"):
            raise BackendError(
                ErrorCategory.INFERENCE_UNAVAILABLE,
                self.identity,
                "native API does not advertise greedy token-ID generation",
            )
        try:
            result = model.generate_greedy(
                prompt_token_ids,
                max_new_tokens=max_new_tokens,
                eos_token_id=eos_token_id,
            )
        except Exception as error:  # noqa: BLE001 - translate bridge status exceptions
            raise self._native_error(
                error, "native greedy generation failed"
            ) from error
        finally:
            with self._condition:
                self._greedy_generation_ms = (time.perf_counter() - started) * 1000.0
        return result

    def _validate_request_id(self, request_id: str) -> None:
        if not isinstance(request_id, str) or not request_id.strip():
            raise BackendError(
                ErrorCategory.INVALID_INPUT,
                self.identity,
                "request_id must be a nonempty string",
            )
        if len(request_id) > self._MAX_CONVERSATION_ID_CHARS:
            raise BackendError(
                ErrorCategory.INVALID_INPUT,
                self.identity,
                "request_id exceeds the supported length",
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
        """Yield native token IDs incrementally; text decoding is not provided.

        ``request_id`` is unique among active requests. The iterator always
        closes its native generation on normal completion, cancellation, an
        exception, or consumer close. A conversation close cancels matching
        streams but does not affect any other request or session.
        """
        self._validate_request_id(request_id)
        conversation = request_id if conversation_id is None else conversation_id
        self._validate_conversation_id(conversation)
        generation: Any | None = None
        started = time.perf_counter()
        try:
            model = self._ensure_model_for_token_ids()
            if not self._capability("token_id_streaming") or not self._capability(
                "generation_cancellation"
            ):
                raise BackendError(
                    ErrorCategory.INFERENCE_UNAVAILABLE,
                    self.identity,
                    "native API does not advertise cancellable token-ID streaming",
                )
            try:
                generation = model.begin_generation(
                    prompt_token_ids, max_new_tokens, eos_token_id
                )
            except Exception as error:  # noqa: BLE001 - convert bridge capability/errors
                raise self._native_error(
                    error, "native incremental generation creation failed"
                ) from error
            with self._condition:
                if self._closed:
                    generation.close()
                    raise BackendError(
                        ErrorCategory.SESSION_FAILURE,
                        self.identity,
                        "native backend was shut down before generation began",
                    )
                if request_id in self._active_generations:
                    generation.close()
                    raise BackendError(
                        ErrorCategory.INVALID_INPUT,
                        self.identity,
                        "request_id is already active",
                    )
                self._active_generations[request_id] = (conversation, generation)
            while True:
                try:
                    token_id = next(generation)
                except StopIteration:
                    break
                if generation.state == "cancelled":
                    raise BackendError(
                        ErrorCategory.REQUEST_CANCELLED,
                        self.identity,
                        f"native token-generation request {request_id!r} was cancelled",
                    )
                yield int(token_id)
        except BackendError:
            raise
        except Exception as error:  # noqa: BLE001 - preserve typed cancellation/inference errors
            wrapped = self._native_error(error, "native token-ID streaming failed")
            if wrapped.category is ErrorCategory.REQUEST_CANCELLED:
                wrapped.diagnostic_message = (
                    f"request_id={request_id!r}: {wrapped.diagnostic_message}"
                )
            raise wrapped from error
        finally:
            if generation is not None:
                try:
                    generation.close()
                except Exception:
                    pass
                with self._condition:
                    entry = self._active_generations.get(request_id)
                    if entry is not None and entry[1] is generation:
                        self._active_generations.pop(request_id, None)
                    self._stream_generation_ms = (
                        time.perf_counter() - started
                    ) * 1000.0

    def cancel_request(self, request_id: str) -> bool:
        """Request cooperative cancellation for exactly one active stream."""
        self._validate_request_id(request_id)
        with self._condition:
            entry = self._active_generations.get(request_id)
            generation = entry[1] if entry is not None else None
        if generation is None:
            return False
        try:
            return bool(generation.cancel())
        except Exception as error:  # noqa: BLE001 - expose bridge cancellation errors
            raise self._native_error(
                error, "native generation cancellation failed"
            ) from error

    def reset_conversation(self, conversation_id: str) -> None:
        self._validate_conversation_id(conversation_id)
        with self._condition:
            entry = self._sessions.get(conversation_id)
            session = entry[1] if entry and entry[0] == self._model_generation else None
            generations = [
                (request_id, generation)
                for request_id, (owner, generation) in self._active_generations.items()
                if owner == conversation_id
            ]
        first_error: BackendError | None = None
        for request_id, generation in generations:
            try:
                generation.cancel()
            except Exception as error:  # noqa: BLE001 - still reset the session below
                if first_error is None:
                    first_error = self._native_error(
                        error, f"native request {request_id!r} cancellation failed"
                    )
        if session is not None:
            if not self._capability("session_reset"):
                if first_error is None:
                    first_error = BackendError(
                        ErrorCategory.INFERENCE_UNAVAILABLE,
                        self.identity,
                        "native API does not advertise session reset",
                    )
            else:
                try:
                    session.reset()
                except Exception as error:  # noqa: BLE001 - preserve session diagnostics
                    if first_error is None:
                        first_error = self._native_error(
                            error, "native session reset failed"
                        )
        if first_error is not None:
            raise first_error

    def session_length(self, conversation_id: str) -> int | None:
        with self._condition:
            entry = self._sessions.get(conversation_id)
            session = entry[1] if entry and entry[0] == self._model_generation else None
        if session is None:
            return None
        try:
            return int(session.sequence_length)
        except Exception as error:  # noqa: BLE001 - session can expire at the native boundary
            raise self._native_error(error, "native session status failed") from error

    def close_conversation(self, conversation_id: str) -> None:
        self._validate_conversation_id(conversation_id)
        with self._condition:
            entry = self._sessions.pop(conversation_id, None)
            generations = [
                (request_id, generation)
                for request_id, (owner, generation) in self._active_generations.items()
                if owner == conversation_id
            ]
        first_error: BackendError | None = None
        for request_id, generation in generations:
            try:
                generation.close()
            except Exception as error:  # noqa: BLE001 - continue releasing owned requests
                if first_error is None:
                    first_error = self._native_error(
                        error, f"native request {request_id!r} close failed"
                    )
            with self._condition:
                active = self._active_generations.get(request_id)
                if active is not None and active[1] is generation:
                    self._active_generations.pop(request_id, None)
        if entry is not None:
            try:
                entry[1].close()
            except Exception as error:  # noqa: BLE001 - explicit close failures are observable
                if first_error is None:
                    first_error = self._native_error(
                        error, "native session close failed"
                    )
        if first_error is not None:
            raise first_error

    def _status_error(
        self,
        state: str,
        checkpoint_error: BackendError | None,
        runtime_error: BackendError | None,
    ) -> BackendError | None:
        if runtime_error is not None:
            return runtime_error
        if checkpoint_error is not None:
            return checkpoint_error
        if state == "tokenizer_unavailable":
            return BackendError(
                ErrorCategory.TOKENIZER_MISSING,
                self.identity,
                "native library does not expose the pinned tokenizer API",
            )
        if state == "model_partially_initialized":
            return BackendError(
                ErrorCategory.MODEL_NOT_READY,
                self.identity,
                "native model is structurally loaded but not verified for production text generation",
            )
        if state == "inference_unavailable":
            return BackendError(
                ErrorCategory.INFERENCE_UNAVAILABLE,
                self.identity,
                "native inference capability is unavailable",
            )
        return None

    def status(self, *, selected: bool = False) -> BackendStatus:
        with self._condition:
            runtime = self._runtime
            model = self._model
            runtime_error = self._runtime_error
            checkpoint_error = self._checkpoint_error
            capabilities = dict(self._capabilities)
            initialization_state = self._initialization_state
            initializing = self._initializing
            runtime_diagnostics: dict[str, object] = {}
            if runtime is not None:
                try:
                    runtime_diagnostics = dict(runtime.status)
                except Exception as error:  # noqa: BLE001 - expose diagnostic failure safely
                    runtime_diagnostics = {
                        "diagnostics_available": False,
                        "error_category": self._native_error(
                            error, "native runtime diagnostics query failed"
                        ).category.value,
                    }
            timings = {
                "runtime_initialization_last": self._runtime_initialization_ms,
                "model_load_last": self._model_load_ms,
                "session_creation_last": self._session_creation_ms,
                "token_forward_last": self._token_forward_ms,
                "greedy_generation_last": self._greedy_generation_ms,
                "streaming_generation_last": self._stream_generation_ms,
                "request_routing_last": self._routing_ms,
            }
        if initializing:
            state = "initializing"
            checkpoint_state = "not_checked"
            checkpoint_error = None
        elif runtime_error is not None:
            state = (
                "runtime_library_missing"
                if runtime_error.category is ErrorCategory.RUNTIME_LIBRARY_MISSING
                else "abi_incompatible"
                if runtime_error.category is ErrorCategory.ABI_MISMATCH
                else "error"
            )
            checkpoint_state = "not_checked"
        elif runtime is None:
            state = "not_initialized"
            checkpoint_state = "not_checked"
        else:
            checkpoint_state, _, assessed_error = self._checkpoint_assessment()
            if checkpoint_error is None:
                checkpoint_error = assessed_error
            if checkpoint_error is not None:
                state = (
                    "checkpoint_missing"
                    if checkpoint_error.category is ErrorCategory.MODEL_MISSING
                    else "model_configuration_unavailable"
                    if checkpoint_error.category
                    is ErrorCategory.MODEL_CONFIGURATION_UNAVAILABLE
                    else "checkpoint_invalid"
                    if checkpoint_error.category
                    in {
                        ErrorCategory.CHECKPOINT_INVALID,
                        ErrorCategory.CONFIGURATION_INVALID,
                    }
                    else "error"
                )
            elif model is not None:
                state = "model_partially_initialized"
            elif checkpoint_state == "configured_unverified":
                state = "model_partially_initialized"
            else:
                state = "runtime_initialized"

        token_id_capability = bool(capabilities.get("token_id_forward", False))
        greedy_capability = bool(capabilities.get("greedy_generation", False))
        tokenizer_available = bool(capabilities.get("tokenizer_integration", False))
        tokenizer_api = bool(capabilities.get("tokenizer_integration", False))
        text_api = bool(capabilities.get("text_generation_api", False))
        text_capability = bool(capabilities.get("text_generation", False))
        tokenizer_ready = tokenizer_api and bool(
            runtime_diagnostics.get("tokenizer_ready", False)
        )
        tokenizer_provenance_verified = bool(
            capabilities.get("tokenizer_assets_provenance_verified", False)
        )
        official_validated = bool(
            capabilities.get("official_qwen3_0_6b_checkpoint_validated", False)
        )
        token_ready = model is not None and token_id_capability
        # Loaded/hash-checked assets are not provenance proof. Keep production text
        # readiness gated on independent tokenizer and official-checkpoint evidence.
        text_ready = (
            model is not None
            and tokenizer_ready
            and text_api
            and text_capability
            and tokenizer_provenance_verified
            and official_validated
        )
        model_ready = model is not None and official_validated
        if (
            runtime is not None
            and not runtime_error
            and checkpoint_error is None
            and not text_ready
        ):
            if not tokenizer_available and checkpoint_state == "configured_unverified":
                state = "tokenizer_unavailable"
            elif model is not None and not official_validated:
                state = "model_partially_initialized"
            elif not token_id_capability:
                state = "inference_unavailable"
        if text_ready:
            state = "ready"
        current_error = self._status_error(state, checkpoint_error, runtime_error)
        if runtime is None and not initializing and runtime_error is None:
            current_error = None
        model_identity = self.config.get("native_model_id", "Qwen/Qwen3-0.6B")
        normalized_capabilities = {
            "token_id_forward": token_id_capability,
            "logits": capabilities.get("logits_type") == "float32",
            "independent_session_kv_cache": bool(
                capabilities.get("independent_session_kv_cache", False)
            ),
            "session_operations_serialized": bool(
                capabilities.get("session_operations_serialized", False)
            ),
            "concurrent_independent_sessions": bool(
                capabilities.get("concurrent_independent_sessions", False)
            ),
            "session_reset": bool(capabilities.get("session_reset", False)),
            "greedy_generation": greedy_capability,
            "tokenizer_integration": tokenizer_available,
            "text_generation_api": text_api,
            "text_generation": text_capability,
            "tokenizer_assets_provenance_verified": tokenizer_provenance_verified,
            "sampling": bool(capabilities.get("sampling", False)),
            "streaming": bool(
                capabilities.get(
                    "token_id_streaming", capabilities.get("streaming", False)
                )
            ),
            "generation_cancellation": bool(
                capabilities.get("generation_cancellation", False)
            ),
            "generation_poll_operations_serialized": bool(
                capabilities.get("generation_poll_operations_serialized", False)
            ),
            "generation_cancel_thread_safe": bool(
                capabilities.get("generation_cancel_thread_safe", False)
            ),
            "official_checkpoint_validated": official_validated,
        }
        return BackendStatus(
            identity=self.identity,
            state=state,
            selected=selected,
            available=runtime is not None,
            initialized=runtime is not None and initialization_state == "initialized",
            model_identity=model_identity,
            model_state=(
                "structurally_loaded_unverified"
                if model is not None and not official_validated
                else "ready"
                if model_ready
                else checkpoint_state
            ),
            model_ready=model_ready,
            tokenizer_state=(
                "ready"
                if tokenizer_ready
                else "not_loaded"
                if tokenizer_available
                else "unavailable"
            ),
            tokenizer_ready=tokenizer_ready,
            inference_state=(
                "ready"
                if text_ready
                else "token_id_only_unverified"
                if token_ready
                else "unavailable"
            ),
            token_id_inference_ready=token_ready,
            text_generation_ready=text_ready,
            provider="native",
            error_category=current_error.category if current_error else None,
            capabilities=normalized_capabilities,
            timings_ms=timings,
            runtime_diagnostics=runtime_diagnostics,
            _error=current_error,
        )

    def generate_reply(
        self,
        messages: list[dict[str, str]],
        language: str,
        conversation_id: str | None = None,
    ) -> str:
        """Generate a chat reply with the verified native model and tokenizer only."""
        started = time.perf_counter()
        self.prepare_text_generation()
        if not isinstance(messages, list) or any(
            not isinstance(message, dict)
            or message.get("role") not in {"user", "assistant", "system"}
            or not isinstance(message.get("content"), str)
            for message in messages
        ):
            raise BackendError(
                ErrorCategory.INVALID_INPUT,
                self.identity,
                "messages must contain role/content text objects",
            )
        maximum = self.config.get("max_new_tokens", 220)
        if isinstance(maximum, bool) or not isinstance(maximum, int) or maximum <= 0:
            raise BackendError(
                ErrorCategory.CONFIGURATION_INVALID,
                self.identity,
                "max_new_tokens must be a positive integer",
            )
        language_key = (
            language if isinstance(language, str) and language in SYSTEM_PROMPTS else "ru"
        )
        prompt_messages: list[dict[str, str]] = [
            {"role": "system", "content": SYSTEM_PROMPTS[language_key]}
        ]
        prompt_messages.extend(
            {"role": message["role"], "content": message["content"]}
            for message in messages[-12:]
            if message["role"] != "system"
        )
        if not any(message["role"] == "user" for message in prompt_messages):
            raise BackendError(
                ErrorCategory.INVALID_INPUT,
                self.identity,
                "chat generation requires at least one user message",
            )

        conversation = conversation_id or f"chat-{uuid.uuid4().hex}"
        self._validate_conversation_id(conversation)
        request_id = f"chat-{uuid.uuid4().hex}"
        with self._condition:
            model = self._model
            tokenizer = self._tokenizer
        if model is None or tokenizer is None:
            raise BackendError(
                ErrorCategory.MODEL_NOT_READY,
                self.identity,
                "native model or tokenizer handle is unavailable after readiness validation",
            )

        generation: Any | None = None
        generation_options: dict[str, Any] = {}
        configured_stops = self.config.get("native_stop_sequences", [])
        if configured_stops:
            generation_options["stop_sequences"] = configured_stops
        sampling = self.config.get("native_sampling", {})
        if isinstance(sampling, dict) and sampling:
            generation_options["temperature"] = sampling.get("temperature", 0.0)
            generation_options["top_k"] = sampling.get("top_k", 0)
            generation_options["top_p"] = sampling.get("top_p", 1.0)
            if sampling.get("seed") is not None:
                generation_options["seed"] = sampling["seed"]
        try:
            try:
                generation = model.begin_chat_generation(
                    tokenizer,
                    prompt_messages,
                    maximum,
                    enable_thinking=False,
                    **generation_options,
                )
            except Exception as error:  # noqa: BLE001 - map native API boundary errors
                raise self._native_error(
                    error, "native chat-generation creation failed"
                ) from error

            with self._condition:
                if self._closed:
                    generation.close()
                    raise BackendError(
                        ErrorCategory.SESSION_FAILURE,
                        self.identity,
                        "native backend was shut down before chat generation began",
                    )
                if request_id in self._active_generations:
                    generation.close()
                    raise BackendError(
                        ErrorCategory.INVALID_INPUT,
                        self.identity,
                        "native request identifier is already active",
                    )
                self._active_generations[request_id] = (conversation, generation)

            chunks: list[str] = []
            total_chars = 0
            try:
                for chunk in generation:
                    if not isinstance(chunk, str):
                        raise BackendError(
                            ErrorCategory.INFERENCE_FAILURE,
                            self.identity,
                            "native text generation returned a non-text chunk",
                        )
                    total_chars += len(chunk)
                    if total_chars > self._MAX_REPLY_CHARS:
                        generation.cancel()
                        raise BackendError(
                            ErrorCategory.INFERENCE_FAILURE,
                            self.identity,
                            "native response exceeded the application text-size limit",
                        )
                    chunks.append(chunk)
            except BackendError:
                raise
            except Exception as error:  # noqa: BLE001 - expose typed cancellation/errors
                raise self._native_error(
                    error, "native chat-generation stream failed"
                ) from error

            state = getattr(generation, "state", "unknown")
            if state not in {"completed", "partial"}:
                if state == "cancelled":
                    raise BackendError(
                        ErrorCategory.REQUEST_CANCELLED,
                        self.identity,
                        f"native chat request {request_id!r} was cancelled",
                    )
                raise BackendError(
                    ErrorCategory.INFERENCE_FAILURE,
                    self.identity,
                    f"native chat generation ended in unexpected state {state!r}",
                )
            answer = "".join(chunks).strip()
            if not answer:
                raise BackendError(
                    ErrorCategory.INFERENCE_FAILURE,
                    self.identity,
                    "native model returned an empty chat response",
                )
            return answer
        finally:
            if generation is not None:
                try:
                    generation.close()
                except Exception:
                    pass
                with self._condition:
                    active = self._active_generations.get(request_id)
                    if active is not None and active[1] is generation:
                        self._active_generations.pop(request_id, None)
            with self._condition:
                self._stream_generation_ms = (
                    time.perf_counter() - started
                ) * 1000.0

    def close(self) -> None:
        with self._condition:
            if self._closed:
                return
            while self._initializing or self._model_loading or self._tokenizer_loading:
                self._condition.wait()
            self._closed = True
            generations = [entry[1] for entry in self._active_generations.values()]
            self._active_generations.clear()
            sessions = [entry[1] for entry in self._sessions.values()]
            self._sessions.clear()
            tokenizer = self._tokenizer
            self._tokenizer = None
            self._tokenizer_path = None
            model = self._model
            self._model = None
            runtime = self._runtime
            self._runtime = None
        first_error: BackendError | None = None
        for generation in generations:
            try:
                generation.close()
            except Exception as error:  # noqa: BLE001 - continue releasing owned handles
                if first_error is None:
                    first_error = self._native_error(
                        error, "native generation shutdown failed"
                    )
        for session in sessions:
            try:
                session.close()
            except Exception as error:  # noqa: BLE001 - continue releasing owned handles
                if first_error is None:
                    first_error = self._native_error(
                        error, "native session shutdown failed"
                    )
        if tokenizer is not None:
            try:
                tokenizer.close()
            except Exception as error:  # noqa: BLE001 - continue releasing owned handles
                if first_error is None:
                    first_error = self._native_error(
                        error, "native tokenizer shutdown failed"
                    )
        if model is not None:
            try:
                model.close()
            except Exception as error:  # noqa: BLE001 - continue releasing runtime handle
                if first_error is None:
                    first_error = self._native_error(
                        error, "native model shutdown failed"
                    )
        if runtime is not None:
            try:
                runtime.close()
            except Exception as error:  # noqa: BLE001 - close failures are diagnostic
                if first_error is None:
                    first_error = self._native_error(
                        error, "native runtime shutdown failed"
                    )
        if first_error is not None:
            raise first_error


__all__ = ["NativeBackendAdapter"]
