"""Legacy Ollama/Transformers implementation retained for migration tests only.

The application orchestrator does not select or construct this adapter. Production
inference uses :mod:`ai_backends.native_backend`; this module remains temporarily
available to preserve the public provider test suite during the migration.
"""
from __future__ import annotations

import ipaddress
import json
import threading
import time
import urllib.request
from collections.abc import Sequence
from urllib.parse import urlsplit

from agent_tools import AgentToolRegistry, WebToolError

from .contracts import BackendError, BackendStatus, ErrorCategory
from .prompts import SYSTEM_PROMPTS


class _NoOllamaRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Keep loopback chat requests from redirecting their payload elsewhere."""

    def redirect_request(self, *_args, **_kwargs):
        return None


_OLLAMA_TOOL_RULES = {
    "ru": (
        "Если нужны свежие сведения, используй только инструменты web_search/web_fetch, "
        "доступные в этой сессии. Если инструмент сообщил об ошибке, скажи, что проверить "
        "сведения не удалось; не угадывай."
    ),
    "en": (
        "When fresh information is needed, use only the web_search/web_fetch tools "
        "available in this session. If a tool reports an error, state that the information "
        "could not be checked; do not guess."
    ),
}
_TRANSFORMERS_TOOL_RULES = {
    "ru": (
        "Если свежие сведения не получены навыком приложения, скажи, что сейчас не можешь "
        "их подтвердить; не угадывай."
    ),
    "en": (
        "If fresh information was not provided by an application skill, say you cannot "
        "verify it right now; do not guess."
    ),
}


class PythonBackendAdapter:
    """Legacy adapter retained for direct regression tests, not app selection."""

    identity = "python"
    _MAX_TOOL_ROUNDS = 2
    _MAX_TOOL_CALLS = 3

    def __init__(
        self,
        config: dict,
        provider_preference: str = "auto",
        tool_registry: AgentToolRegistry | None = None,
    ) -> None:
        self.config = config
        self.provider_preference = provider_preference
        self._tool_registry = tool_registry if tool_registry is not None else AgentToolRegistry()
        self._ollama_opener = urllib.request.build_opener(
            urllib.request.ProxyHandler({}), _NoOllamaRedirectHandler()
        )
        self._condition = threading.Condition(threading.RLock())
        self._provider: str | None = None
        self._model = None
        self._tokenizer = None
        self._loading = False
        self._error: BackendError | None = None
        self._initialization_ms = 0.0
        self._request_ms = 0.0

    @property
    def provider(self) -> str | None:
        with self._condition:
            return self._provider

    @property
    def loaded(self) -> bool:
        return self.provider is not None

    @property
    def loading(self) -> bool:
        with self._condition:
            return self._loading

    @property
    def error(self) -> str | None:
        with self._condition:
            return self._error.diagnostic_message if self._error else None

    @property
    def ollama_url(self) -> str:
        value = self.config.get("ollama_url", "http://127.0.0.1:11434")
        return value.rstrip("/") if isinstance(value, str) else ""

    @staticmethod
    def _is_local_ollama_url(value: str) -> bool:
        if not isinstance(value, str) or not value:
            return False
        try:
            parsed = urlsplit(value)
            host = parsed.hostname
            port = parsed.port
        except ValueError:
            return False
        if (
            parsed.scheme not in {"http", "https"}
            or not host
            or parsed.username is not None
            or parsed.password is not None
            or parsed.path not in {"", "/"}
            or parsed.query
            or parsed.fragment
            or (port is not None and port == 0)
        ):
            return False
        host = host.rstrip(".").lower()
        if host == "localhost":
            return True
        try:
            return ipaddress.ip_address(host).is_loopback
        except ValueError:
            return False

    def _http_json(
        self, path: str, payload: dict | None = None, timeout: float = 5.0
    ) -> dict:
        base_url = self.ollama_url
        if not self._is_local_ollama_url(base_url):
            raise OSError("local-only mode refuses a non-loopback Ollama endpoint")
        url = base_url + path
        if payload is None:
            with self._ollama_opener.open(url, timeout=timeout) as response:
                return json.load(response)
        data = json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(
            url, data=data, headers={"Content-Type": "application/json"}
        )
        with self._ollama_opener.open(request, timeout=timeout) as response:
            return json.load(response)

    def _ollama_ready(self) -> tuple[bool, str | None]:
        """Return whether the configured local Ollama has the requested model."""
        if not self._is_local_ollama_url(self.ollama_url):
            return False, "Local-only mode requires an Ollama loopback URL"
        try:
            self._http_json("/api/version", timeout=2)
        except Exception:  # noqa: BLE001 - preserve the existing provider probe behavior
            return False, "Ollama не запущена"
        model = self.config.get("model", "qwen3:0.6b")
        try:
            tags = self._http_json("/api/tags", timeout=5)
        except Exception:  # noqa: BLE001 - preserve the existing provider probe behavior
            return False, "Ollama недоступна (нет /api/tags)"
        names = [item.get("name", "") for item in tags.get("models", [])]
        ready = any(
            name == model or name.rsplit(":", 1)[0] == model.rsplit(":", 1)[0]
            for name in names
        )
        if not ready:
            return False, f"Модель не скачана: ollama pull {model}"
        return True, None

    def initialize(self) -> None:
        waited_for_other_load = False
        with self._condition:
            if self._provider is not None:
                return
            if self._loading:
                waited_for_other_load = True
                while self._loading:
                    self._condition.wait()
                if self._provider is not None:
                    return
                if waited_for_other_load and self._error is not None:
                    raise self._error
            self._loading = True
            self._error = None

        started = time.perf_counter()
        try:
            provider_preference = self.provider_preference
            provider: str | None = None
            model = None
            tokenizer = None
            ollama_error: str | None = None
            if provider_preference in {"auto", "ollama"}:
                ready, ollama_error = self._ollama_ready()
                if ready:
                    provider = "ollama"
                elif provider_preference == "ollama":
                    category = (
                        ErrorCategory.MODEL_MISSING
                        if ollama_error and ollama_error.startswith("Модель не скачана")
                        else ErrorCategory.BACKEND_UNAVAILABLE
                    )
                    raise BackendError(
                        category,
                        self.identity,
                        ollama_error or "Ollama is unavailable",
                        public_message=(
                            "The configured Ollama model is not installed."
                            if category is ErrorCategory.MODEL_MISSING
                            else "Ollama is unavailable. Check that the local service is running."
                        ),
                    )
            if provider is None:
                import torch
                from transformers import AutoModelForCausalLM, AutoTokenizer

                name = self.config.get(
                    "hf_model", "HuggingFaceTB/SmolLM2-135M-Instruct"
                )
                tokenizer = AutoTokenizer.from_pretrained(
                    name, local_files_only=True
                )
                model = AutoModelForCausalLM.from_pretrained(
                    name, torch_dtype=torch.float32, local_files_only=True
                )
                model.eval()
                provider = "transformers"

            elapsed_ms = (time.perf_counter() - started) * 1000.0
            with self._condition:
                self._provider = provider
                self._model = model
                self._tokenizer = tokenizer
                self._initialization_ms = elapsed_ms
                self._loading = False
                self._error = None
                self._condition.notify_all()
        except BackendError as error:
            self._finish_failed_initialization(error, started)
            raise
        except Exception as error:
            wrapped = BackendError(
                ErrorCategory.BACKEND_UNAVAILABLE,
                self.identity,
                str(error) or type(error).__name__,
            )
            self._finish_failed_initialization(wrapped, started)
            raise wrapped from error

    def _finish_failed_initialization(
        self, error: BackendError, started: float
    ) -> None:
        with self._condition:
            self._initialization_ms = (time.perf_counter() - started) * 1000.0
            self._loading = False
            self._error = error
            self._condition.notify_all()

    def _system(self, language: str, *, tools_available: bool = False) -> str:
        language_key = language if language in {"ru", "en"} else "ru"
        prompt = SYSTEM_PROMPTS[language_key]
        rules = _OLLAMA_TOOL_RULES if tools_available else _TRANSFORMERS_TOOL_RULES
        return f"{prompt} {rules[language_key]}"

    def _ollama_tool_schemas(self) -> list[dict]:
        return [
            {
                "type": "function",
                "function": {
                    "name": schema["name"],
                    "description": schema["description"],
                    "parameters": schema["parameters"],
                },
            }
            for schema in self._tool_registry.schemas()
        ]

    def _invoke_ollama_tool(self, call: object) -> tuple[str, dict]:
        if not isinstance(call, dict):
            return "unknown_tool", {"error": "Invalid tool call."}
        function = call.get("function")
        if not isinstance(function, dict):
            return "unknown_tool", {"error": "Invalid tool call."}
        name = function.get("name")
        tool_name = name if isinstance(name, str) else "unknown_tool"
        arguments = function.get("arguments", {})
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments)
            except json.JSONDecodeError:
                return tool_name, {"error": "Tool arguments must be a JSON object."}
        if not isinstance(arguments, dict):
            return tool_name, {"error": "Tool arguments must be a JSON object."}
        try:
            result = self._tool_registry.invoke(tool_name, arguments)
        except WebToolError as error:
            return tool_name, {"error": str(error)[:500]}
        except Exception:  # noqa: BLE001 - never expose tool internals to the model or user
            return tool_name, {"error": "Tool execution failed safely."}
        return tool_name, {"result": result}

    def _reply_ollama(self, messages: list[dict], language: str) -> str:
        tools = self._ollama_tool_schemas()
        conversation = [
            {
                "role": "system",
                "content": self._system(language, tools_available=bool(tools)),
            },
            *messages,
        ]
        calls_used = 0
        last_content = ""
        for _round in range(self._MAX_TOOL_ROUNDS + 1):
            payload = {
                "model": self.config.get("model", "qwen3:0.6b"),
                "messages": conversation,
                "tools": tools,
                "stream": False,
                "think": False,
                "options": {
                    "temperature": float(self.config.get("temperature", 0.7)),
                    "top_p": float(self.config.get("top_p", 0.9)),
                    "repeat_penalty": float(self.config.get("repetition_penalty", 1.1)),
                    "num_predict": int(self.config.get("max_new_tokens", 220)),
                },
            }
            response = self._http_json("/api/chat", payload, timeout=300)
            message = response.get("message") if isinstance(response, dict) else None
            if not isinstance(message, dict):
                raise TypeError("Ollama returned an invalid chat response")
            content = message.get("content")
            last_content = content.strip() if isinstance(content, str) else ""
            tool_calls = message.get("tool_calls")
            if not isinstance(tool_calls, list) or not tool_calls:
                return last_content
            if _round >= self._MAX_TOOL_ROUNDS:
                return (
                    "Не удалось завершить вызов инструмента."
                    if language == "ru"
                    else "The tool request could not be completed."
                )

            conversation.append({
                "role": "assistant",
                "content": last_content,
                "tool_calls": tool_calls,
            })
            for call in tool_calls:
                if calls_used >= self._MAX_TOOL_CALLS:
                    function = call.get("function", {}) if isinstance(call, dict) else {}
                    name = function.get("name") if isinstance(function, dict) else None
                    tool_name = name if isinstance(name, str) else "unknown_tool"
                    tool_result = {"error": "Per-request tool-call limit reached."}
                else:
                    tool_name, tool_result = self._invoke_ollama_tool(call)
                    calls_used += 1
                serialized = json.dumps(tool_result, ensure_ascii=False)
                if len(serialized) > 20_000:
                    serialized = json.dumps(
                        {"error": "Tool result exceeded the response limit."}
                    )
                conversation.append({
                    "role": "tool",
                    "tool_name": tool_name,
                    "content": serialized,
                })

        if last_content:
            return last_content
        return (
            "Не удалось завершить вызов инструмента."
            if language == "ru" else "The tool request could not be completed."
        )

    def _render(self, messages: list[dict], language: str) -> str:
        with self._condition:
            tokenizer = self._tokenizer
        if tokenizer is None:
            raise BackendError(
                ErrorCategory.MODEL_NOT_READY,
                self.identity,
                "Transformers tokenizer is not initialized",
            )
        complete = [{"role": "system", "content": self._system(language)}] + list(
            messages
        )
        if getattr(tokenizer, "chat_template", None):
            return tokenizer.apply_chat_template(
                complete, tokenize=False, add_generation_prompt=True
            )
        parts = [f"<|{message['role']}|>\n{message['content']}" for message in complete]
        parts.append("<|assistant|>\n")
        return "\n".join(parts)

    def _reply_transformers(self, messages: list[dict], language: str) -> str:
        import torch

        prompt = self._render(messages, language)
        with self._condition:
            tokenizer = self._tokenizer
            model = self._model
        if tokenizer is None or model is None:
            raise BackendError(
                ErrorCategory.MODEL_NOT_READY,
                self.identity,
                "Transformers model or tokenizer is not initialized",
            )
        inputs = tokenizer(prompt, return_tensors="pt")
        with self._condition, torch.inference_mode():
            output = model.generate(
                **inputs,
                max_new_tokens=int(self.config.get("max_new_tokens", 220)),
                do_sample=True,
                temperature=float(self.config.get("temperature", 0.7)),
                top_p=float(self.config.get("top_p", 0.9)),
                repetition_penalty=float(self.config.get("repetition_penalty", 1.1)),
                pad_token_id=tokenizer.eos_token_id,
            )
        text = tokenizer.decode(
            output[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True
        )
        for marker in (
            "<|user|>",
            "<|assistant|>",
            "<|system|>",
            "\nUser:",
            "\nHuman:",
        ):
            index = text.find(marker)
            if index != -1:
                text = text[:index]
        return text.strip()

    def generate_reply(
        self,
        messages: Sequence[dict[str, str]],
        language: str,
        conversation_id: str | None = None,
    ) -> str:
        del conversation_id  # The legacy Python APIs remain stateless across calls.
        self.initialize()
        selected_messages = list(messages)[-12:]
        with self._condition:
            provider = self._provider
        started = time.perf_counter()
        try:
            if provider == "ollama":
                result = self._reply_ollama(selected_messages, language)
            elif provider == "transformers":
                result = self._reply_transformers(selected_messages, language)
            else:
                raise BackendError(
                    ErrorCategory.MODEL_NOT_READY,
                    self.identity,
                    "No Python provider is initialized",
                )
            return result
        except BackendError:
            raise
        except Exception as error:
            raise BackendError(
                ErrorCategory.INFERENCE_FAILURE,
                self.identity,
                str(error) or type(error).__name__,
            ) from error
        finally:
            with self._condition:
                self._request_ms = (time.perf_counter() - started) * 1000.0

    def status(self, *, selected: bool = False) -> BackendStatus:
        with self._condition:
            provider = self._provider
            loading = self._loading
            error = self._error
            initialization_ms = self._initialization_ms
            request_ms = self._request_ms
        model_identity = None
        if provider == "ollama":
            model_identity = self.config.get("model", "qwen3:0.6b")
        elif provider == "transformers":
            model_identity = self.config.get(
                "hf_model", "HuggingFaceTB/SmolLM2-135M-Instruct"
            )
        ready = provider is not None
        state = (
            "inference_ready"
            if ready
            else (
                "initializing" if loading else "error" if error else "not_initialized"
            )
        )
        current_error = error
        return BackendStatus(
            identity=self.identity,
            state=state,
            selected=selected,
            available=True,
            initialized=ready,
            model_identity=model_identity,
            model_state="ready" if ready else "not_loaded",
            model_ready=ready,
            tokenizer_state="ready" if ready else "not_loaded",
            tokenizer_ready=ready,
            inference_state="ready" if ready else "unavailable",
            token_id_inference_ready=False,
            text_generation_ready=ready,
            provider=provider,
            error_category=current_error.category if current_error else None,
            capabilities={
                "text_generation": ready,
                "token_id_forward": False,
                "streaming": False,
            },
            timings_ms={
                "initialization": initialization_ms,
                "request_total": request_ms,
            },
            _error=current_error,
        )

    def close_conversation(self, conversation_id: str) -> None:
        del conversation_id

    def close(self) -> None:
        with self._condition:
            while self._loading:
                self._condition.wait()
            self._provider = None
            self._model = None
            self._tokenizer = None
            self._error = None


__all__ = ["SYSTEM_PROMPTS", "PythonBackendAdapter"]
