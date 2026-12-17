"""Быстрые навыки Jarvis: локальные действия и read-only веб-поиск."""
from __future__ import annotations

import datetime
import re
import urllib.request
import webbrowser

from agent_tools import AgentToolRegistry, WebToolError
from .stt import normalize

_WEB_TOOLS = AgentToolRegistry()
_SEARCH_COMMAND = re.compile(
    r"^\s*(?:поищи(?:те)?|найди(?:те)?|загугли(?:те)?|"
    r"search(?:\s+(?:(?:the\s+)?web))?(?:\s+for)?|look\s+up)"
    r"(?:\s+(.+?))?\s*$",
    re.IGNORECASE,
)
_FETCH_COMMAND = re.compile(
    r"^\s*(?:прочитай|прочти|изучи|read(?:\s+this)?|fetch)"
    r"(?:\s+(?:страницу|page))?\s+(https?://\S+)\s*$",
    re.IGNORECASE,
)

_WEEKDAYS_RU = [
    "понедельник", "вторник", "среда", "четверг",
    "пятница", "суббота", "воскресенье",
]

# Opening a browser is a side effect; only these explicit aliases may open URLs.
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


def _weather(lang: str = "ru") -> str | None:
    try:
        req = urllib.request.Request(
            "https://wttr.in/?format=j1", headers={"User-Agent": "curl/8"}
        )
        with urllib.request.urlopen(req, timeout=6) as response:
            import json

            data = json.load(response)
        current = data["current_condition"][0]
        area = data["nearest_area"][0]["areaName"][0]["value"]
        temperature = current["temp_C"]
        feels_like = current["FeelsLikeC"]
        description = current["weatherDesc"][0]["value"]
        wind_speed = current["windspeedKmph"]
        if lang == "ru":
            return (
                f"Погода в {area}: {temperature}°C, ощущается как "
                f"{feels_like}°C, {description}, ветер {wind_speed} км/ч."
            )
        return (
            f"Weather in {area}: {temperature}°C, feels like {feels_like}°C, "
            f"{description}, wind {wind_speed} km/h."
        )
    except Exception:  # noqa: BLE001
        return None


def _try_web_skill(text: str, lang: str, tools: AgentToolRegistry) -> str | None:
    search = _SEARCH_COMMAND.match(text)
    if search:
        query = re.sub(
            r"^(?:в интернете|в сети|онлайн)\s+", "", search.group(1) or "",
            flags=re.IGNORECASE,
        ).strip()
        if not query:
            return (
                "Укажите, что именно искать в интернете."
                if lang == "ru" else "Please specify a web search query."
            )
        try:
            payload = tools.invoke("web_search", {"query": query, "limit": 3})
        except WebToolError as error:
            return (
                f"Поиск не выполнен: {error}"
                if lang == "ru" else "Search failed. Check your connection and try again."
            )
        results = payload["results"]
        if not results:
            return "Ничего не найдено." if lang == "ru" else "No results found."
        lines = ["Результаты поиска:" if lang == "ru" else "Search results:"]
        for index, result in enumerate(results, 1):
            lines.append(f"{index}. {result['title']}")
            if result["snippet"]:
                lines.append(result["snippet"])
            lines.append(result["url"])
        return "\n".join(lines)

    fetch = _FETCH_COMMAND.match(text)
    if fetch:
        url = fetch.group(1).rstrip(".,;!?)]}")
        try:
            page = tools.invoke("web_fetch", {"url": url})
        except WebToolError as error:
            return (
                f"Не удалось прочитать страницу: {error}"
                if lang == "ru" else "Could not read page. Only public HTTPS pages are supported."
            )
        title = page["title"] or page["url"]
        preview = page["text"][:1200]
        label = (
            "Извлечённый текст (без AI-пересказа)"
            if lang == "ru" else "Extracted text (not an AI summary)"
        )
        suffix = (
            (" [текст ограничен]" if lang == "ru" else " [text truncated]")
            if page["truncated"] else ""
        )
        source = f"Источник: {page['url']}" if lang == "ru" else f"Source: {page['url']}"
        return "\n".join((title, f"{label}{suffix}: {preview}", source))
    return None


def try_skill(text: str, lang: str = "ru", *, tools: AgentToolRegistry | None = None) -> str | None:
    """Return a deterministic skill response, else None so the brain handles it."""
    if not isinstance(text, str) or not text.strip():
        return None
    text = text.strip()
    web_tools = tools if tools is not None else _WEB_TOOLS
    web_answer = _try_web_skill(text, lang, web_tools)
    if web_answer is not None:
        return web_answer

    normalized = normalize(text)
    if not normalized:
        return None
    now = datetime.datetime.now()

    if re.search(
        r"(который час|сколько времени|текущее время|поторый час|what time|current time)",
        normalized,
    ):
        if lang == "ru":
            return f"Сейчас {now.strftime('%H:%M')}."
        return f"It's {now.strftime('%H:%M')}."
    if re.search(
        r"(какое сегодня число|какая сегодня дата|который сегодня день|what.s the date)",
        normalized,
    ):
        if lang == "ru":
            return f"Сегодня {now.strftime('%d.%m.%Y')}."
        return f"Today is {now.strftime('%Y-%m-%d')}."
    if re.search(r"(какой день недели|what day)", normalized):
        if lang == "ru":
            return f"Сегодня {_WEEKDAYS_RU[now.weekday()]}."
        return f"It's {now.strftime('%A')}."

    if re.search(r"(погод|weather|температур|дожд|снег|forecast)", normalized):
        weather = _weather(lang)
        if weather:
            return weather
        if lang == "ru":
            return "Не смог получить прогноз — проверьте интернет."
        return "I couldn't get the forecast — check your internet connection."

    match = re.search(r"^(открой|откройте|запусти|go to|open)\s+(.+)$", normalized)
    if match:
        target = match.group(2).strip()
        target = re.sub(r"^(сайт|страницу|мне|пожалуйста|please|the|site)\s+", "", target)
        url = _SITES.get(target) or _SITES.get(target.replace(" ", ""))
        if url:
            try:
                webbrowser.open(url)
                site = url.removeprefix("https://").removeprefix("http://")
                return f"Открываю {site}." if lang == "ru" else f"Opening {site}."
            except Exception:  # noqa: BLE001
                return "Не удалось открыть браузер." if lang == "ru" else "Could not open the browser."
        return None

    return None
