#!/usr/bin/env python3
"""J.A.R.V.I.S. — точка входа десктоп-приложения.

  python desktop/run.py            # трей + голосовое управление
  python desktop/run.py --text     # текстовый чат в терминале (без микрофона)
  python desktop/run.py --lang en  # сразу английский
"""
from __future__ import annotations

import argparse
import os
import sys
import threading

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)


def text_mode(cfg: dict, lang: str) -> None:
    """Терминальный диалог: навыки + LLM, без микрофона/динамиков."""
    from brain import get_brain
    from desktop import skills
    from desktop.stt import normalize  # noqa: F401

    brain = get_brain()
    print("J.A.R.V.I.S. (текстовый режим). Команды: время, дата, погода, "
          "открой <сайт>. «выход» — закрыть.\n")
    history: list[dict] = []
    while True:
        try:
            you = input("Вы: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not you:
            continue
        if you.lower() in ("выход", "exit", "quit", "стоп"):
            print("Джарвис: Всего доброго, сэр.")
            break
        answer = skills.try_skill(you, lang)
        if answer is None:
            history.append({"role": "user", "content": you})
            history = history[-12:]
            try:
                answer = brain.reply(history, language=lang)
                history.append({"role": "assistant", "content": answer})
            except Exception as e:  # noqa: BLE001
                answer = f"Ошибка ядра: {e}"
        print(f"Джарвис: {answer}\n")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="J.A.R.V.I.S. — локальный голосовой ассистент")
    ap.add_argument("--text", action="store_true", help="текстовый чат в терминале")
    ap.add_argument("--lang", choices=["ru", "en"], help="язык сессии")
    ap.add_argument("--no-tray", action="store_true",
                    help="голосовой режим без иконки в трее")
    ap.add_argument(
        "--self-test-json",
        metavar="ABSOLUTE_PATH",
        type=os.fspath,
        help="run safe, hardware-free diagnostics and atomically write JSON to an absolute path",
    )
    args = ap.parse_args(argv)

    # This branch must stay before config loading and every assistant/UI/network
    # startup path. Diagnostics inspect packaged resources only.
    if args.self_test_json is not None:
        from desktop.diagnostics import run_self_test

        try:
            return run_self_test(args.self_test_json)
        except Exception:  # noqa: BLE001 - keep failures safe and do not start the assistant
            print("Self-test report could not be written.", file=sys.stderr)
            return 2

    # Keep even the brain/backend modules out of the diagnostics startup path.
    from brain import get_brain, load_config, save_config

    cfg = load_config()
    lang = args.lang or cfg.get("language", "ru")
    cfg["language"] = lang

    if args.text:
        text_mode(cfg, lang)
        return 0

    from desktop.assistant import JarvisAssistant

    def log(msg: str) -> None:
        # PyInstaller's windowed bundle has no console stream.
        if sys.stdout is not None:
            print(f"[jarvis] {msg}", flush=True)

    assistant = JarvisAssistant(cfg, log=log)

    # Проверка обновлений работает в фоне и не задерживает запуск ассистента.
    from desktop.update_checker import start_startup_update_check

    start_startup_update_check(lang, log)

    # прогрев ядра в фоне, чтобы первая команда не ждала
    def warm() -> None:
        try:
            get_brain().load()
            log(f"🧠 Ядро готово (бэкенд: {get_brain().backend})")
        except Exception as e:  # noqa: BLE001
            log(f"⚠ Ядро не готово: {e}")

    threading.Thread(target=warm, daemon=True).start()

    if args.no_tray:
        assistant.start()
        log("Режим без трея. Ctrl+C — выход.")
        try:
            threading.Event().wait()
        except KeyboardInterrupt:
            assistant.stop()
        return 0

    try:
        from desktop.tray import run_tray
    except Exception as e:  # noqa: BLE001
        log(f"⚠ Трей недоступен ({e}). Запустите с --no-tray или --text.")
        return 1

    assistant.start()  # автозапуск прослушивания при старте

    def on_quit() -> None:
        save_config(cfg)
        os._exit(0)

    run_tray(assistant, cfg, on_quit)
    return 0


if __name__ == "__main__":
    sys.exit(main())
