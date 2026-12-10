#!/usr/bin/env python3
"""J.A.R.V.I.S. — локальный веб-чат поверх SmolLM2.

Запуск:  python3 webapp/server.py [порт]
Затем откройте http://localhost:8000
"""
from __future__ import annotations

import json
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
sys.path.insert(0, _ROOT)

from brain import get_brain  # noqa: E402

STATIC = os.path.join(_HERE, "static")
PORT = int(sys.argv[1]) if len(sys.argv) > 1 else int(os.environ.get("PORT", 8000))

brain = get_brain()


def _preload() -> None:
    try:
        print("[brain] инициализация ядра...", flush=True)
        brain.load()
        print(f"[brain] готово (бэкенд: {brain.backend})", flush=True)
    except Exception as e:  # noqa: BLE001
        print(f"[brain] ОШИБКА: {e}", flush=True)


threading.Thread(target=_preload, daemon=True).start()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):  # тихий лог
        pass

    # ------------------------------------------------------------- служебное
    def _send(self, code: int, body: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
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
        elif path == "/api/health":
            self._json(200, {
                "status": "ready" if brain.loaded else ("loading" if brain.loading else "error"),
                "backend": brain.backend,
                "model": brain.config.get("model") if brain.backend == "ollama"
                         else brain.config.get("hf_model"),
                "language": brain.config.get("language"),
                "error": brain.error,
            })
        else:
            self._send(404, b"not found", "text/plain; charset=utf-8")

    def do_POST(self) -> None:
        if self.path.split("?", 1)[0] != "/api/chat":
            self._send(404, b"not found", "text/plain; charset=utf-8")
            return
        try:
            length = int(self.headers.get("Content-Length", 0))
            data = json.loads(self.rfile.read(length).decode("utf-8"))
            messages = data["messages"]
            language = data.get("language") or brain.config.get("language", "ru")
            assert isinstance(messages, list) and messages
        except Exception:  # noqa: BLE001
            self._json(400, {"error": "bad request"})
            return

        try:
            # сначала локальные навыки (время, дата, погода, открыть сайт)
            last = messages[-1]
            answer = None
            if last.get("role") == "user":
                from skills_shim import try_skill  # noqa: PLC0415
                answer = try_skill(last.get("content", ""), language)
            reply = answer if answer else brain.reply(messages, language=language)
            self._json(200, {"reply": reply})
        except Exception as e:  # noqa: BLE001
            self._json(500, {"error": str(e)})


def main() -> None:
    server = ThreadingHTTPServer(("0.0.0.0", PORT), Handler)
    print(f"[web] J.A.R.V.I.S. онлайн: http://localhost:{PORT}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.shutdown()


if __name__ == "__main__":
    main()
