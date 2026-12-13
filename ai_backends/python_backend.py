"""Legacy Ollama/Transformers implementation behind the shared backend contract."""

from __future__ import annotations

import json
import threading
import time
import urllib.request
from typing import Sequence

from .contracts import BackendError, BackendStatus, ErrorCategory


SYSTEM_PROMPTS = {
    "ru": (
        "Ты — Джарвис, персональный ассистент в стиле J.A.R.V.I.S. "
        "Отвечай ТОЛЬКО на русском языке, простыми короткими предложениями "
        "(1-2 предложения) строго по существу вопроса, с лёгкой иронией помощника. "
        "Общаешься голосом: без Markdown, без списков, без выдуманных фактов и чисел."
    ),
    "en": (
        "You are J.A.R.V.I.S., a personal assistant in the style of Tony Stark's AI. "
        "Answer ONLY in English, in simple short sentences (1-2 sentences), "
        "strictly to the point, with a hint of a loyal aide's wit. "
        "You speak aloud: no Markdown, no lists, no invented facts or numbers."
    ),
}


class PythonBackendAdapter:
    """Python backend preserving the existing Ollama/Transformers provider paths."""

    identity = "python"

    def __init__(self, config: dict, provider_preference: str = "auto") -> None:
        self.config = config
        self.provider_preference = provider_preference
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
        return self.config.get("ollama_url", "http://127.0.0.1:11434").rstrip("/")

    def _http_json(
        self, path: str, payload: dict | None = None, timeout: float = 5.0
    ) -> dict:
        url = self.ollama_url + path
        if payload is None:
            with urllib.request.urlopen(url, timeout=timeout) as response:
                return json.load(response)
        data = json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(
            url, data=data, headers={"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.load(response)

    def _ollama_ready(self) -> tuple[bool, str | None]:
        """Return whether Ollama has the configured model and a safe diagnostic."""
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
                tokenizer = AutoTokenizer.from_pretrained(name)
                model = AutoModelForCausalLM.from_pretrained(
                    name, torch_dtype=torch.float32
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
        except Exception as error:  # noqa: BLE001 - retain diagnostic while exposing a safe category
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

    def _system(self, language: str) -> str:
        return SYSTEM_PROMPTS.get(language, SYSTEM_PROMPTS["ru"])

    def _reply_ollama(self, messages: list[dict], language: str) -> str:
        payload = {
            "model": self.config.get("model", "qwen3:0.6b"),
            "messages": [{"role": "system", "content": self._system(language)}]
            + messages,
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
        return (response.get("message", {}).get("content") or "").strip()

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
        except Exception as error:  # noqa: BLE001 - don't leak provider internals to clients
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


__all__ = ["PythonBackendAdapter", "SYSTEM_PROMPTS"]
