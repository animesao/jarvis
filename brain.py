"""J.A.R.V.I.S. — ядро: локальная LLM.

Два бэкенда (см. config.json → "backend"):
  * "ollama"       — быстрый локальный инференс через Ollama (llama.cpp, Q4) — основной;
  * "transformers" — чистый PyTorch (запасной, без внешних сервисов);
  * "auto"         — сам выбирает: Ollama, если доступна, иначе transformers.

Используется и веб-сервером (webapp/server.py), и десктоп-приложением (desktop/).
"""
from __future__ import annotations

import json
import os
import sys
import threading
import urllib.error
import urllib.request

_HERE = os.path.dirname(os.path.abspath(__file__))
CONFIG_PATH = os.path.join(_HERE, "config.json")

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
    """Ленивая инициализация + генерация ответов (Ollama или transformers)."""

    def __init__(self, config: dict | None = None):
        self.config = config or load_config()
        self._lock = threading.Lock()
        self._backend: str | None = None      # "ollama" | "transformers"
        self._model = None                    # для transformers
        self._tokenizer = None
        self.loading = False
        self.error: str | None = None

    # ------------------------------------------------------------ Ollama API
    @property
    def ollama_url(self) -> str:
        return self.config.get("ollama_url", "http://127.0.0.1:11434").rstrip("/")

    def _http_json(self, path: str, payload: dict | None = None, timeout: float = 5.0) -> dict:
        url = self.ollama_url + path
        if payload is None:
            with urllib.request.urlopen(url, timeout=timeout) as r:
                return json.load(r)
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.load(r)

    def _ollama_ready(self) -> tuple[bool, str | None]:
        """(доступна ли Ollama с нужной моделью, текст ошибки)."""
        try:
            self._http_json("/api/version", timeout=2)
        except Exception:  # noqa: BLE001
            return False, "Ollama не запущена"
        model = self.config["model"]
        try:
            tags = self._http_json("/api/tags", timeout=5)
        except Exception:  # noqa: BLE001
            return False, "Ollama недоступна (нет /api/tags)"
        names = [m.get("name", "") for m in tags.get("models", [])]
        ok = any(n == model or n.rsplit(":", 1)[0] == model.rsplit(":", 1)[0] for n in names)
        if not ok:
            return False, f"Модель не скачана: ollama pull {model}"
        return True, None

    # ------------------------------------------------------------- загрузка
    @property
    def loaded(self) -> bool:
        return self._backend is not None

    @property
    def backend(self) -> str | None:
        return self._backend

    def load(self) -> None:
        """Определяет бэкенд; для transformers — грузит модель."""
        with self._lock:
            if self._backend is not None or self.loading:
                return
            self.loading = True
        try:
            want = self.config.get("backend", "auto")
            if want in ("auto", "ollama"):
                ready, why = self._ollama_ready()
                if ready:
                    with self._lock:
                        self._backend = "ollama"
                        self.loading = False
                        self.error = None
                    return
                if want == "ollama":
                    raise RuntimeError(why or "Ollama недоступна")
            # transformers
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer

            name = self.config.get("hf_model", "HuggingFaceTB/SmolLM2-135M-Instruct")
            tokenizer = AutoTokenizer.from_pretrained(name)
            model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.float32)
            model.eval()
            with self._lock:
                self._tokenizer = tokenizer
                self._model = model
                self._backend = "transformers"
                self.loading = False
                self.error = None
        except Exception as e:  # noqa: BLE001
            with self._lock:
                self.loading = False
                self.error = str(e)
            raise

    # ------------------------------------------------------------ генерация
    def _system(self, language: str) -> str:
        return SYSTEM_PROMPTS.get(language, SYSTEM_PROMPTS["ru"])

    def _reply_ollama(self, messages: list[dict], language: str) -> str:
        payload = {
            "model": self.config["model"],
            "messages": [{"role": "system", "content": self._system(language)}] + messages,
            "stream": False,
            "think": False,
            "options": {
                "temperature": float(self.config.get("temperature", 0.7)),
                "top_p": float(self.config.get("top_p", 0.9)),
                "repeat_penalty": float(self.config.get("repetition_penalty", 1.1)),
                "num_predict": int(self.config.get("max_new_tokens", 220)),
            },
        }
        resp = self._http_json("/api/chat", payload, timeout=300)
        return (resp.get("message", {}).get("content") or "").strip()

    def _reply_transformers(self, messages: list[dict], language: str) -> str:
        import torch

        prompt = self._render(messages, language)
        inputs = self._tokenizer(prompt, return_tensors="pt")
        with self._lock, torch.inference_mode():
            out = self._model.generate(
                **inputs,
                max_new_tokens=int(self.config.get("max_new_tokens", 220)),
                do_sample=True,
                temperature=float(self.config.get("temperature", 0.7)),
                top_p=float(self.config.get("top_p", 0.9)),
                repetition_penalty=float(self.config.get("repetition_penalty", 1.1)),
                pad_token_id=self._tokenizer.eos_token_id,
            )
        text = self._tokenizer.decode(
            out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True
        )
        for marker in ("<|user|>", "<|assistant|>", "<|system|>", "\nUser:", "\nHuman:"):
            idx = text.find(marker)
            if idx != -1:
                text = text[:idx]
        return text.strip()

    def _render(self, messages: list[dict], language: str) -> str:
        msgs = [{"role": "system", "content": self._system(language)}] + list(messages)
        tok = self._tokenizer
        if getattr(tok, "chat_template", None):
            return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        parts = [f"<|{m['role']}|>\n{m['content']}" for m in msgs]
        parts.append("<|assistant|>\n")
        return "\n".join(parts)

    def reply(self, messages: list[dict], language: str | None = None) -> str:
        """messages: [{'role': 'user'|'assistant', 'content': str}, ...]"""
        language = language or self.config.get("language", "ru")
        self.load()
        messages = messages[-12:]
        if self._backend == "ollama":
            return self._reply_ollama(messages, language)
        return self._reply_transformers(messages, language)


# Глобальный экземпляр для обоих фронтов
_brain: JarvisBrain | None = None
_brain_lock = threading.Lock()


def get_brain() -> JarvisBrain:
    global _brain
    with _brain_lock:
        if _brain is None:
            _brain = JarvisBrain()
        return _brain
