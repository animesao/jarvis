"""Иконка в трее (pystray): прослушивание, язык, выход."""
from __future__ import annotations

import threading

from PIL import Image, ImageDraw


def _make_image(active: bool) -> Image.Image:
    """Иконка «реактора»: кольцо + ядро (зелёная — слушает, серая — выкл)."""
    size = 64
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    on = (34, 211, 238, 255) if active else (90, 110, 120, 255)
    dim = (14, 116, 144, 255) if active else (60, 75, 82, 255)
    d.ellipse((4, 4, 60, 60), outline=on, width=4)
    d.ellipse((14, 14, 50, 50), outline=dim, width=2)
    d.ellipse((24, 24, 40, 40), fill=on)
    return img


def run_tray(assistant, config: dict, on_quit) -> None:
    """Блокирующий запуск трея. Вызывается в главном потоке."""
    import pystray
    from pystray import Menu, MenuItem

    icon = pystray.Icon("jarvis", _make_image(assistant.listening), "J.A.R.V.I.S.")

    def set_icon() -> None:
        icon.icon = _make_image(assistant.listening)
        icon.title = ("J.A.R.V.I.S. — слушаю" if assistant.listening
                      else "J.A.R.V.I.S. — выключен")

    def toggle_listen(item) -> None:
        if assistant.listening:
            assistant.stop()
        else:
            assistant.start()
        set_icon()

    def set_lang(lang: str):
        def _f(item) -> None:
            assistant.set_language(lang)
            icon.update_menu()

        return _f

    def do_quit(item) -> None:
        assistant.stop()
        icon.stop()
        on_quit()

    menu = Menu(
        MenuItem(
            lambda item: "⏸ Выключить прослушивание" if assistant.listening
            else "🎧 Включить прослушивание",
            toggle_listen,
            checked=lambda item: assistant.listening,
        ),
        MenuItem(lambda item: assistant.backend_label, lambda item: None, enabled=False),
        Menu.SEPARATOR,
        MenuItem("Русский", set_lang("ru"),
                 checked=lambda item: assistant.lang == "ru"),
        MenuItem("English", set_lang("en"),
                 checked=lambda item: assistant.lang == "en"),
        Menu.SEPARATOR,
        MenuItem(
            lambda item: "🟢 Слушаю команды" if assistant.active
            else ("🟡 Жду слова «Джарвис»" if assistant.listening else "⚪ Выключен"),
            lambda item: None,
            enabled=False,
        ),
        MenuItem("Выход", do_quit),
    )
    icon.menu = menu
    icon.run()
