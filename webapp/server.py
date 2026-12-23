#!/usr/bin/env python3
"""J.A.R.V.I.S. — web UI over the shared local neural_runtime brain.

Run ``python3 webapp/server.py [port]`` and open the printed local address.
The app does not call Ollama, Transformers, or a cloud inference service.
"""
from __future__ import annotations

import ipaddress
import json
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
sys.path.insert(0, _ROOT)

from ai_backends.contracts import BackendError, ErrorCategory  # noqa: E402
from brain import get_brain  # noqa: E402

STATIC = os.path.join(_HERE, "static")
_STATIC_ASSETS = {
    "/static/app.css": ("app.css", "text/css; charset=utf-8"),
    "/static/app.js": ("app.js", "text/javascript; charset=utf-8"),
}
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8000


def _is_digit(value: object) -> bool:
    return isinstance(value, str) and value.isdigit()


def resolve_host(argv: list[str] | None = None, environ: dict[str, str] | None = None) -> str:
    """Resolve the bind host: ``server.py [port] [host]`` or ``JARVIS_WEB_HOST``.

    Defaults to loopback only. Binding to a non-loopback address (for example
    ``0.0.0.0``) exposes an unauthenticated local assistant to the network, so
    it must be requested explicitly.
    """
    argv = sys.argv if argv is None else argv
    environ = os.environ if environ is None else environ
    # The optional host is only the second positional argument when the
    # first one is a port (``server.py [port] [host]``); otherwise a test
    # runner's own flags must not be mistaken for a bind address.
    if len(argv) >= 3 and _is_digit(argv[1]) and argv[2].strip():
        host = argv[2].strip()
    elif environ.get("JARVIS_WEB_HOST", "").strip():
        host = environ["JARVIS_WEB_HOST"].strip()
    else:
        return DEFAULT_HOST
    if any(char.isspace() for char in host) or "/" in host or host.startswith("-"):
        raise ValueError(f"invalid web bind host: {host!r}")
    return host


def resolve_port(argv: list[str] | None = None, environ: dict[str, str] | None = None) -> int:
    """Resolve the bind port: ``server.py [port]`` or ``PORT`` (default 8000)."""
    argv = sys.argv if argv is None else argv
    environ = os.environ if environ is None else environ
    if len(argv) >= 2 and _is_digit(argv[1]):
        port = int(argv[1])
    elif _is_digit(environ.get("PORT", "")):
        port = int(environ["PORT"])
    else:
        return DEFAULT_PORT
    if not 1 <= port <= 65535:
        raise ValueError(f"invalid web port: {port}")
    return port


def is_loopback_host(host: str) -> bool:
    lowered = host.strip().lower().rstrip(".")
    if lowered in {"localhost"} or lowered.endswith(".localhost"):
        return True
    try:
        return ipaddress.ip_address(lowered).is_loopback
    except ValueError:
        return False


HOST = resolve_host()
PORT = resolve_port()

brain = get_brain()


def _preload() -> None:
    try:
        print(f"[brain] инициализация ядра (выбран: {brain.backend_identity})...", flush=True)
        brain.load()
        status = brain.status
        print(
            f"[brain] готов (selected={status.identity}, provider={status.provider}, "
            f"state={status.state})",
            flush=True,
        )
    except BackendError as error:
        print(
            f"[brain] не готов (selected={brain.backend_identity}, "
            f"category={error.category.value}, detail={error.diagnostic_message})",
            flush=True,
        )
    except Exception as error:  # noqa: BLE001 - keep startup failures visible in local logs
        print(f"[brain] инициализация завершилась ошибкой: {type(error).__name__}: {error}", flush=True)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):  # тихий лог
        pass

    # ------------------------------------------------------------- служебное
    def _send(self, code: int, body: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        # Local, unauthenticated UI: keep responses from being framed or
        # sniffed by other origins, and do not leak URLs via Referer.
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Referrer-Policy", "no-referrer")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, code: int, obj: dict) -> None:
        self._send(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"),
                   "application/json; charset=utf-8")

    # --------------------------------------------------------------- методы
    def do_GET(self) -> None:
        path = self.path.split("?", 1)[0]
        if path in ("/", "/index.html"):
            with open(os.path.join(STATIC, "index.html"), "rb") as f:
                self._send(200, f.read(), "text/html; charset=utf-8")
        elif path in _STATIC_ASSETS:
            filename, content_type = _STATIC_ASSETS[path]
            with open(os.path.join(STATIC, filename), "rb") as f:
                self._send(200, f.read(), content_type)
        elif path == "/api/health":
            snapshot = brain.status
            readiness = snapshot.as_dict(brain.config.get("language", "ru"))
            if snapshot.text_generation_ready:
                health_state = "ready"
            elif snapshot.state == "initializing":
                health_state = "loading"
            elif snapshot.state in {"runtime_library_missing", "abi_incompatible", "error"}:
                health_state = "unavailable"
            else:
                health_state = "not_ready"
            self._json(200, {
                "status": health_state,
                "backend": snapshot.provider,
                "backend_identity": snapshot.identity,
                "selected_backend": snapshot.identity,
                "provider": snapshot.provider,
                "model": snapshot.model_identity,
                "language": brain.config.get("language"),
                "error": readiness["error"],
                "error_category": readiness["error_category"],
                "backend_status": readiness,
            })
        else:
            self._send(404, b"not found", "text/plain; charset=utf-8")

    def do_POST(self) -> None:
        path = self.path.split("?", 1)[0]
        if path not in {"/api/chat", "/api/conversation/close"}:
            self._send(404, b"not found", "text/plain; charset=utf-8")
            return
        try:
            length = int(self.headers.get("Content-Length", 0))
            if length <= 0 or length > 1_048_576:
                raise ValueError("request body size is invalid")
            data = json.loads(self.rfile.read(length).decode("utf-8"))
            if not isinstance(data, dict):
                raise ValueError("request body must be a JSON object")
        except (UnicodeError, ValueError, json.JSONDecodeError):
            self._json(400, {"error": "Invalid request body.", "error_category": "invalid_input"})
            return

        if path == "/api/conversation/close":
            conversation_id = data.get("conversation_id")
            if (
                not isinstance(conversation_id, str)
                or not conversation_id.strip()
                or len(conversation_id) > 256
            ):
                self._json(400, {"error": "Invalid conversation identifier.",
                                 "error_category": "invalid_input"})
                return
            try:
                brain.close_conversation(conversation_id)
                self._json(200, {"closed": True})
            except BackendError as error:
                print(
                    f"[backend] session close failed category={error.category.value} "
                    f"detail={error.diagnostic_message}",
                    flush=True,
                )
                self._json(500, {
                    "closed": False,
                    "error": error.message_for(brain.config.get("language", "ru")),
                    "error_category": error.category.value,
                })
            return

        messages = data.get("messages")
        language = data.get("language") or brain.config.get("language", "ru")
        if (
            not isinstance(messages, list)
            or not messages
            or any(
                not isinstance(message, dict)
                or message.get("role") not in {"user", "assistant", "system"}
                or not isinstance(message.get("content"), str)
                for message in messages
            )
            or language not in {"ru", "en"}
        ):
            self._json(400, {"error": "Invalid chat messages or language.",
                             "error_category": "invalid_input"})
            return
        conversation_id = data.get("conversation_id")
        if conversation_id is None:
            conversation_id = f"web-{id(self):x}"
        if (
            not isinstance(conversation_id, str)
            or not conversation_id.strip()
            or len(conversation_id) > 256
        ):
            self._json(400, {"error": "Invalid conversation identifier.",
                             "error_category": "invalid_input"})
            return

        try:
            last = messages[-1]
            answer = None
            if last.get("role") == "user":
                from webapp.skills_shim import try_skill  # noqa: PLC0415

                answer = try_skill(last.get("content", ""), language)
            if answer:
                # Skills are a separate local executor, not the selected AI backend.
                self._json(200, {
                    "reply": answer,
                    "executor": "local_skill",
                    "selected_backend": brain.backend_identity,
                    "provider": None,
                    "conversation_id": conversation_id,
                })
                return
            reply = brain.reply(
                messages,
                language=language,
                conversation_id=conversation_id,
            )
            execution = getattr(brain, "last_request", {})
            if not isinstance(execution, dict):
                execution = {}
            executed_backend = execution.get("backend_identity") or brain.backend_identity
            provider = execution.get("provider") or "native"
            self._json(200, {
                "reply": reply,
                "executor": executed_backend,
                "selected_backend": executed_backend,
                "provider": provider,
                "conversation_id": conversation_id,
            })
        except BackendError as error:
            execution = getattr(brain, "last_request", {})
            if not isinstance(execution, dict):
                execution = {}
            provider = execution.get("provider") or "native"
            print(
                f"[backend] request failed backend={error.backend} provider={provider} "
                f"category={error.category.value} detail={error.diagnostic_message}",
                flush=True,
            )
            if error.category is ErrorCategory.INVALID_INPUT:
                http_status = 400
            elif error.category is ErrorCategory.CONTEXT_OVERFLOW:
                http_status = 413
            elif error.category in {
                ErrorCategory.RUNTIME_LIBRARY_MISSING,
                ErrorCategory.ABI_MISMATCH,
                ErrorCategory.MODEL_CONFIGURATION_UNAVAILABLE,
                ErrorCategory.MODEL_MISSING,
                ErrorCategory.CHECKPOINT_INVALID,
                ErrorCategory.MODEL_NOT_READY,
                ErrorCategory.TOKENIZER_MISSING,
                ErrorCategory.INFERENCE_UNAVAILABLE,
                ErrorCategory.BACKEND_UNAVAILABLE,
            }:
                http_status = 503
            else:
                http_status = 500
            self._json(http_status, {
                "error": error.message_for(language),
                "error_category": error.category.value,
                "backend_identity": error.backend,
                "selected_backend": error.backend,
                "provider": provider,
                "conversation_id": conversation_id,
            })
        except Exception as error:  # noqa: BLE001 - don't leak raw details to chat clients
            print(
                f"[web] request failed type={type(error).__name__} detail={error}",
                flush=True,
            )
            self._json(500, {
                "error": "The request could not be completed.",
                "error_category": ErrorCategory.INTERNAL_ERROR.value,
                "backend_identity": brain.backend_identity,
                "conversation_id": conversation_id,
            })


def main() -> None:
    host = resolve_host()
    port = resolve_port()
    if not is_loopback_host(host):
        print(
            f"[web] WARNING: binding to non-loopback host {host!r}: the UI has "
            "no authentication and will be reachable from the network. "
            "Use this only on a trusted network.",
            file=sys.stderr,
            flush=True,
        )
    threading.Thread(target=_preload, daemon=True).start()
    server = ThreadingHTTPServer((host, port), Handler)
    print(f"[web] J.A.R.V.I.S. онлайн: http://{host}:{port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.shutdown()
    finally:
        server.server_close()
        brain.close()


if __name__ == "__main__":
    main()
