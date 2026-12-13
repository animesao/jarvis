"""Full-screen, centered update notice for the desktop application."""
from __future__ import annotations

import tkinter as tk
import webbrowser

from desktop.update_checker import AvailableUpdate

_BACKGROUND = "#07111d"
_PANEL = "#101e2d"
_TEXT = "#edf7ff"
_MUTED = "#9db0c3"
_ACCENT = "#22d3ee"


def show_update_notice(update: AvailableUpdate, language: str = "ru") -> None:
    """Display a dismissible full-screen notice without installing anything."""
    russian = language == "ru"
    root = tk.Tk()
    root.title("J.A.R.V.I.S. — обновление" if russian else "J.A.R.V.I.S. — update available")
    root.configure(bg=_BACKGROUND)
    root.attributes("-fullscreen", True)
    root.attributes("-topmost", True)
    root.bind("<Escape>", lambda _event: root.destroy())
    root.protocol("WM_DELETE_WINDOW", root.destroy)

    screen_width = root.winfo_screenwidth()
    screen_height = root.winfo_screenheight()
    root.geometry(f"{screen_width}x{screen_height}+0+0")

    card = tk.Frame(root, bg=_PANEL, padx=56, pady=48, highlightthickness=1,
                    highlightbackground="#244054")
    card.place(relx=0.5, rely=0.5, anchor="center")

    tk.Label(
        card,
        text="J.A.R.V.I.S.  /  UPDATE" if not russian else "J.A.R.V.I.S.  /  ОБНОВЛЕНИЕ",
        bg=_PANEL,
        fg=_ACCENT,
        font=("Segoe UI", 12, "bold"),
    ).pack(pady=(0, 20))
    tk.Label(
        card,
        text=("A new version is ready" if not russian else "Доступна новая версия"),
        bg=_PANEL,
        fg=_TEXT,
        font=("Segoe UI", 30, "bold"),
        wraplength=min(760, max(420, screen_width - 120)),
        justify="center",
    ).pack(pady=(0, 12))
    tk.Label(
        card,
        text=f"J.A.R.V.I.S. {update.version}",
        bg=_PANEL,
        fg=_ACCENT,
        font=("Segoe UI", 20, "bold"),
    ).pack(pady=(0, 14))
    tk.Label(
        card,
        text=("Open the release page to review changes and download the installer."
              if not russian else
              "Откройте страницу релиза, чтобы посмотреть изменения и скачать установщик."),
        bg=_PANEL,
        fg=_MUTED,
        font=("Segoe UI", 13),
        wraplength=min(620, max(380, screen_width - 180)),
        justify="center",
    ).pack(pady=(0, 32))

    buttons = tk.Frame(card, bg=_PANEL)
    buttons.pack()

    def open_release() -> None:
        webbrowser.open(update.url, new=2)
        root.destroy()

    tk.Button(
        buttons,
        text=("Open release page" if not russian else "Скачать обновление"),
        command=open_release,
        bg=_ACCENT,
        fg="#04111a",
        activebackground="#67e8f9",
        activeforeground="#04111a",
        font=("Segoe UI", 12, "bold"),
        padx=24,
        pady=12,
        relief="flat",
        cursor="hand2",
        bd=0,
    ).pack(side="left", padx=8)
    tk.Button(
        buttons,
        text=("Later  ·  Esc" if not russian else "Позже  ·  Esc"),
        command=root.destroy,
        bg="#203348",
        fg=_TEXT,
        activebackground="#2a455f",
        activeforeground=_TEXT,
        font=("Segoe UI", 12),
        padx=24,
        pady=12,
        relief="flat",
        cursor="hand2",
        bd=0,
    ).pack(side="left", padx=8)

    root.after(150, root.focus_force)
    root.mainloop()
