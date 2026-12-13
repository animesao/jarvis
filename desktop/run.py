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
import uuid

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)


def text_mode(cfg: dict, lang: str) -> None:
    """Терминальный диалог: навыки + LLM, без микрофона/динамиков."""
    from ai_backends.contracts import BackendError
    from brain import get_brain
    from desktop import skills
    from desktop.stt import normalize  # noqa: F401

    try:
        brain = get_brain()
    except BackendError as error:
        print(f"Ошибка конфигурации бэкенда [{error.category.value}]: "
              f"{error.diagnostic_message}")
        return
    print("J.A.R.V.I.S. (текстовый режим). Команды: время, дата, погода, "
          "открой <сайт>. «выход» — закрыть.\n")
    history: list[dict] = []
    conversation_id = f"text-{uuid.uuid4().hex}"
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
            request_history = history + [{"role": "user", "content": you}]
            try:
                answer = brain.reply(
                    request_history[-12:],
                    language=lang,
                    conversation_id=conversation_id,
                )
                history = (request_history + [{"role": "assistant", "content": answer}])[-12:]
            except BackendError as error:
                execution = getattr(brain, "last_request", {})
                if not isinstance(execution, dict):
                    execution = {}
                provider = execution.get("provider") or (
                    getattr(brain, "backend", None)
                    if error.backend == "python"
                    else "native"
                )
                print(
                    f"[backend] request failed backend={error.backend} provider={provider} "
                    f"category={error.category.value} detail={error.diagnostic_message}"
                )
                if error.backend == "python":
                    answer = f"Ошибка ядра: {error.diagnostic_message}"
                else:
                    answer = error.message_for(lang)
            except Exception as error:  # noqa: BLE001 - keep unexpected failures visible
                answer = f"Ошибка ядра: {error}"
        print(f"Джарвис: {answer}\n")
    try:
        brain.close_conversation(conversation_id)
    except BackendError as error:
        print(f"Ошибка закрытия сессии [{error.category.value}]: "
              f"{error.diagnostic_message}")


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
    from ai_backends.contracts import BackendError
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

    try:
        app_brain = get_brain()
        assistant = JarvisAssistant(cfg, log=log, brain=app_brain)
    except BackendError as error:
        log(f"❌ Backend configuration failed [{error.category.value}]: "
            f"{error.diagnostic_message}")
        return 2

    log(f"🧠 Выбранный бэкенд: {app_brain.backend_identity}")

    # Проверка обновлений работает в фоне и не задерживает запуск ассистента.
    from desktop.update_checker import start_startup_update_check

    start_startup_update_check(lang, log)

    # прогрев ядра в фоне, чтобы первая команда не ждала
    def warm() -> None:
        try:
            app_brain.load()
            status = app_brain.status
            log(
                f"🧠 Backend ready (selected={status.identity}, provider={status.provider}, "
                f"state={status.state})"
            )
        except BackendError as error:
            log(
                f"⚠ Backend not ready (selected={app_brain.backend_identity}, "
                f"category={error.category.value}): {error.diagnostic_message}"
            )
        except Exception as error:  # noqa: BLE001 - retain startup diagnostic
            log(f"⚠ Ядро не готово: {type(error).__name__}: {error}")

    threading.Thread(target=warm, daemon=True).start()

    if args.no_tray:
        assistant.start()
        log("Режим без трея. Ctrl+C — выход.")
        try:
            threading.Event().wait()
        except KeyboardInterrupt:
            pass
        finally:
            assistant.stop()
            app_brain.close()
        return 0

    try:
        from desktop.tray import run_tray
    except Exception as e:  # noqa: BLE001
        log(f"⚠ Трей недоступен ({e}). Запустите с --no-tray или --text.")
        return 1

    assistant.start()  # автозапуск прослушивания при старте

    def on_quit() -> None:
        save_config(cfg)
        try:
            app_brain.close()
        except BackendError as error:
            log(f"⚠ Backend shutdown category={error.category.value}: "
                f"{error.diagnostic_message}")
        os._exit(0)

    run_tray(assistant, cfg, on_quit)
    return 0


if __name__ == "__main__":
    sys.exit(main())
