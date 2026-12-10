"""Быстрые локальные навыки: время, дата, погода, открыть сайт.

Проверяются ДО отправки в LLM — мгновенно и без галлюцинаций.
"""
from __future__ import annotations

import datetime
import re
import urllib.request
import webbrowser

from .stt import normalize

_WEEKDAYS_RU = [
    "понедельник", "вторник", "среда", "четверг",
    "пятница", "суббота", "воскресенье",
]

_SITES = {
    "youtube": "https://youtube.com", "ютуб": "https://youtube.com",
    "ютьюб": "https://youtube.com", "google": "https://google.com",
    "гугл": "https://google.com", "вк": "https://vk.com", "вконтакте": "https://vk.com",
    "vk": "https://vk.com", "github": "https://github.com", "гитхаб": "https://github.com",
    "yandex": "https://ya.ru", "яндекс": "https://ya.ru", "почта": "https://mail.ru",
    "gmail": "https://mail.google.com", "gmailcom": "https://mail.google.com",
    "chatgpt": "https://chat.openai.com", "wikipedia": "https://ru.wikipedia.org",
    "википедия": "https://ru.wikipedia.org", "ozon": "https://ozon.ru", "озон": "https://ozon.ru",
    "wildberries": "https://wildberries.ru", "вайлдберриз": "https://wildberries.ru",
    "hh": "https://hh.ru", "хабр": "https://habr.com", "habr": "https://habr.com",
}


def _weather() -> str | None:
    try:
        req = urllib.request.Request(
            "https://wttr.in/?format=j1", headers={"User-Agent": "curl/8"}
        )
        with urllib.request.urlopen(req, timeout=6) as r:
            import json

            data = json.load(r)
        cur = data["current_condition"][0]
        area = data["nearest_area"][0]["areaName"][0]["value"]
        temp = cur["temp_C"]
        feel = cur["FeelsLikeC"]
        desc = cur["weatherDesc"][0]["value"]
        wind = cur["windspeedKmph"]
        return (
            f"Погода в {area}: {temp}°C, ощущается как {feel}°C, {desc}, ветер {wind} км/ч."
        )
    except Exception:  # noqa: BLE001
        return None


def try_skill(text: str, lang: str = "ru") -> str | None:
    """Возвращает ответ, если запрос — навык, иначе None (ушли в LLM)."""
    t = normalize(text)
    if not t:
        return None
    now = datetime.datetime.now()

    # ------------------------------------------------------------- время/дата
    if re.search(r"(который час|сколько времени|текущее время|поторый час|what time|current time)", t):
        return f"Сейчас {now.strftime('%H:%M')}."
    if re.search(r"(какое сегодня число|какая сегодня дата|который сегодня день|what.s the date)", t):
        return f"Сегодня {now.strftime('%d.%m.%Y')}."
    if re.search(r"(какой день недели|what day)", t):
        if lang == "ru":
            return f"Сегодня {_WEEKDAYS_RU[now.weekday()]}."
        return f"It's {now.strftime('%A')}."

    # --------------------------------------------------------------- погода
    if re.search(r"(погод|weather|температур|дожд|снег|forecast)", t):
        w = _weather()
        if w:
            return w
        return "Не смог получить прогноз — проверьте интернет."

    # ------------------------------------------------------ открыть сайт/прогу
    m = re.search(r"^(открой|откройте|запусти|запусти|go to|open)\s+(.+)$", t)
    if m:
        target = m.group(2).strip()
        # убираем служебные слова вроде "сайт", "мне"
        target = re.sub(r"^(сайт|страницу|мне|пожалуйста|please|the|site)\s+", "", target)
        url = _SITES.get(target)
        if not url:
            if "." in target and " " not in target:
                url = "https://" + target
            elif target.replace(" ", "") in _SITES:
                url = _SITES[target.replace(" ", "")]
        if url:
            try:
                webbrowser.open(url)
                return f"Открываю {url.replace('https://', '').replace('http://', '')}."
            except Exception:  # noqa: BLE001
                return "Не удалось открыть браузер."
        return None  # неизвестная цель — пусть попробует LLM

    return None
