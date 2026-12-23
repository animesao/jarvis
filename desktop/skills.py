"""Быстрые навыки Jarvis: локальные действия и read-only веб-поиск."""
from __future__ import annotations

import datetime
import platform
import random
import re
import urllib.request
import webbrowser
import zlib
from pathlib import Path

from agent_tools import AgentToolRegistry, WebToolError
from assistant_model import reasoning
from assistant_model.knowledge import answer_from_knowledge
from assistant_model.model import load_default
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


# Coding commands are matched before the web skill and the compound
# planner: their verbs overlap with both ("найди", "запусти", "на").
_CODE_COMMANDS: tuple[tuple[str, re.Pattern], ...] = (
    ("analyze_project", re.compile(
        r"(?:\u043f\u0440\u043e\u0430\u043d\u0430\u043b\u0438\u0437\u0438\u0440\u0443\u0439|\u0430\u043d\u0430\u043b\u0438\u0437|\u043e\u0431\u0437\u043e\u0440)\s+(?:\u044d\u0442\u043e\u0442\s+)?(?:\u043f\u0440\u043e\u0435\u043a\u0442|\u0440\u0435\u043f\u043e\u0437\u0438\u0442\u043e\u0440\u0438\u0439|\u043a\u043e\u0434(?:\u043e\u0432\u0443\u044e\s+\u0431\u0430\u0437\u0443)?|codebase)|"
        r"analy[sz]e\s+(?:the\s+|this\s+)?(?:project|repo(?:sitory)?|codebase)|"
        r"project\s+overview|codebase\s+overview",
        re.IGNORECASE,
    )),
    ("core_status", re.compile(
        r"(?:\u0441\u0442\u0430\u0442\u0443\u0441|\u043f\u0440\u043e\u0432\u0435\u0440\u044c|\u0434\u0438\u0430\u0433\u043d\u043e\u0441\u0442\u0438\u043a\w*|\u043a\u0430\u043a\s+\u0440\u0430\u0431\u043e\u0442\u0430\u0435\u0442|\u0441\u043e\u0441\u0442\u043e\u044f\u043d\u0438\u0435)\s+(?:\u043d\u0435\u0439\u0440\u043e)?\u044f\u0434\u0440(?:\u0430|\u043e)|"
        r"(?:\u0441\u0442\u0430\u0442\u0443\u0441|\u043f\u0440\u043e\u0432\u0435\u0440\u044c)\s+(?:native\s+)?(?:runtime|\u0440\u0430\u043d\u0442\u0430\u0439\u043c)|"
        r"\bcore\s+status\b|\bnative\s+(?:core|runtime)\s+status\b|"
        r"check\s+(?:the\s+)?(?:core|native\s+runtime)",
        re.IGNORECASE,
    )),
    ("model_status", re.compile(
        r"(?:\u043a\u0430\u043a\u0430\u044f|\u043a\u0430\u043a\u043e\u0439)\s+(?:\u0443\s+\u0442\u0435\u0431\u044f\s+)?(?:\u043c\u043e\u0434\u0435\u043b\u044c|\u043d\u0435\u0439\u0440\u043e\u0441\u0435\u0442\u044c)|"
        r"(?:\u0441\u0442\u0430\u0442\u0443\u0441|\u0438\u043d\u0444\u043e\u0440\u043c\u0430\u0446\u0438\u044f|\u0438\u043d\u0444\u043e)\s+(?:\u043e\s+)?(?:\u043c\u043e\u0434\u0435\u043b|\u043d\u0435\u0439\u0440\u043e\u0441\u0435\u0442)|"
        r"(?:\u043f\u043e\u043a\u0430\u0436\u0438|\u043f\u043e\u043a\u0430\u0437\u0430\u0442\u044c)\s+(?:\u0441\u0442\u0430\u0442\u0443\u0441\s+)?(?:\u043c\u043e\u0434\u0435\u043b|\u043d\u0435\u0439\u0440\u043e\u0441\u0435\u0442)|"
        r"\u043c\u043e\u0434\u0435\u043b\u044c\s+(?:\u0437\u0430\u0433\u0440\u0443\u0436\u0435\u043d\u0430|\u0433\u043e\u0442\u043e\u0432\u0430)|"
        r"\bmodel\s+status\b|\bwhat(?:'s|\s+is)?\s+your\s+model\b|"
        r"which\s+model|\bshow\s+model\s+(?:status|info)\b|"
        r"neural\s+(?:model|network)\s+status",
        re.IGNORECASE,
    )),
    ("self_check", re.compile(
        r"(?:\u0441\u0430\u043c\u043e\u043f\u0440\u043e\u0432\u0435\u0440\u043a\w*|\u043f\u0440\u043e\u0432\u0435\u0440\u044c\s+\u0441\u0435\u0431\u044f|\u043f\u0440\u043e\u0442\u0435\u0441\u0442\u0438\u0440\u0443\u0439\s+\u0441\u0435\u0431\u044f|"
        r"\u0434\u0438\u0430\u0433\u043d\u043e\u0441\u0442\u0438\u043a\w*\s+(?:\u0441\u0438\u0441\u0442\u0435\u043c\w*|\u043c\u043e\u0434\u0435\u043b\w*|\u043d\u0435\u0439\u0440\u043e\u0441\u0435\u0442\w*|\u0441\u0435\u0431\u044f|\u044f\u0434\u0440\u0430)|"
        r"(?:\u043f\u0440\u043e\u0432\u0435\u0440\u044c|\u043f\u0440\u043e\u0442\u0435\u0441\u0442\u0438\u0440\u0443\u0439)\s+(?:\u0441\u0432\u043e\u044e\s+)?(?:\u043c\u043e\u0434\u0435\u043b\u044c|\u043d\u0435\u0439\u0440\u043e\u0441\u0435\u0442\u044c|\u0440\u0430\u0431\u043e\u0442\u0443\s+\u043c\u043e\u0434\u0435\u043b\u0438))|"
        r"\bself[- ]?check\b|\brun\s+diagnostics\b|\bdiagnose\b|check\s+yourself|test\s+yourself|"
        r"\b(?:test|check)\s+(?:the\s+)?(?:model|neural\s+network)\b|system\s+diagnostics|model\s+diagnostics",
        re.IGNORECASE,
    )),
    ("launch_model", re.compile(
        r"(?:\u0437\u0430\u043f\u0443\u0441\u0442\u0438|\u0437\u0430\u0433\u0440\u0443\u0437\u0438|\u0430\u043a\u0442\u0438\u0432\u0438\u0440\u0443\u0439|\u043f\u043e\u0434\u043d\u0438\u043c\u0438|\u0438\u043d\u0438\u0446\u0438\u0430\u043b\u0438\u0437\u0438\u0440\u0443\u0439)\s+"
        r"(?:\u043d\u0430\s+\u043f\u043a\s+)?(?:\u0441\u0432\u043e\u044e\s+|\u0441\u043e\u0431\u0441\u0442\u0432\u0435\u043d\u043d\u0443\u044e\s+|\u043b\u043e\u043a\u0430\u043b\u044c\u043d\w*\s+)?"
        r"(?:\u043c\u043e\u0434\u0435\u043b\u044c|\u043d\u0435\u0439\u0440\u043e\u0441\u0435\u0442\w*|\u044f\u0434\u0440\u043e|core\b|model\b)(?:\s+\u043d\u0430\s+\u043f\u043a)?|"
        r"(?:\u0437\u0430\u043f\u0443\u0441\u0442\u0438|\u0437\u0430\u0433\u0440\u0443\u0437\u0438)\s+\u043c\u043e\u0434\u0435\u043b\u044c\s+\u043d\u0430\s+\u043f\u043a|"
        r"\b(?:run|launch|start|load|initialize)\s+(?:your\s+own\s+|the\s+|local\s+)?(?:model|neural\s+network|core)\b",
        re.IGNORECASE,
    )),
    ("run_tests", re.compile(
        r"(?:запусти|проверь|прогони)\s+(?:все\s+)?тесты|"
        r"run\s+(?:the\s+)?tests|check\s+(?:the\s+)?tests",
        re.IGNORECASE,
    )),
    ("patch_file", re.compile(
        r"в\s+файле\s+\S+\s+замени|замени\s+в\s+файле|"
        r"patch\s+file|replace\s+(?:text\s+)?in\s+file|in\s+file\s+\S+\s+replace",
        re.IGNORECASE,
    )),
    ("search_code", re.compile(
        r"(?:найди|поищи|ищи)\s+в\s+(?:коде|проекте)|"
        r"search\s+(?:the\s+)?code\s+for|find\s+\S+\s+in\s+(?:the\s+)?code|"
        r"look\s+for\s+\S+\s+in\s+(?:the\s+)?code",
        re.IGNORECASE,
    )),
    ("create_file", re.compile(
        r"(?:создай|создать|сделай)\s+(?:новый\s+)?файл\s+\S+|"
        r"create\s+(?:a\s+)?(?:new\s+)?file\s+\S+|make\s+a\s+new\s+file",
        re.IGNORECASE,
    )),
    ("show_file", re.compile(
        r"(?:покажи|прочитай|открой)\s+(?:содержимое\s+)?файл\s+\S+|"
        r"(?:show|read|open)\s+(?:me\s+)?(?:the\s+)?file\s+\S+",
        re.IGNORECASE,
    )),
    ("list_files", re.compile(
        r"какие\s+файлы|покажи\s+файлы|перечисли\s+файлы|"
        r"list\s+(?:the\s+)?project\s+files|show\s+project\s+files|"
        r"what\s+files\s+are",
        re.IGNORECASE,
    )),
)


def _try_code_command(text: str, lang: str) -> str | None:
    for intent, pattern in _CODE_COMMANDS:
        if pattern.search(text):
            return _handle_code(intent, text, lang)
    return None


def _weather(lang: str = "ru", city: str | None = None) -> str | None:
    try:
        from urllib.parse import quote

        url = f"https://wttr.in/{quote(city)}?format=j1" if city else "https://wttr.in/?format=j1"
        req = urllib.request.Request(url, headers={"User-Agent": "curl/8"})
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


_last_answer: str | None = None


def try_skill(
    text: str,
    lang: str = "ru",
    *,
    tools: AgentToolRegistry | None = None,
    _plan_depth: int = 0,
) -> str | None:
    """Return a deterministic skill response, else None so the brain handles it.

    Top-level answers are remembered so the ``repeat`` intent can replay
    the last one; compound sub-steps (``_plan_depth > 0``) do not
    overwrite it.
    """
    global _last_answer
    answer = _try_skill_inner(text, lang, tools=tools, _plan_depth=_plan_depth)
    if answer and _plan_depth == 0:
        _last_answer = answer
    return answer


def _try_skill_inner(
    text: str,
    lang: str = "ru",
    *,
    tools: AgentToolRegistry | None = None,
    _plan_depth: int = 0,
) -> str | None:
    if not isinstance(text, str) or not text.strip():
        return None
    text = text.strip()
    web_tools = tools if tools is not None else _WEB_TOOLS
    # Coding commands are the most specific: handle them before the web
    # skill ("найди в коде" would otherwise be a web search) and before
    # compound planning (which would split "замени … на …" into steps).
    code_answer = _try_code_command(text, lang)
    if code_answer is not None:
        return code_answer
    web_answer = _try_web_skill(text, lang, web_tools)
    if web_answer is not None:
        return web_answer

    if _plan_depth == 0:
        # 1) Compound requests: decompose into atomic steps, answer each
        #    one locally, compose. Any failed step discards the plan.
        compound_answer = _try_compound(text, lang, web_tools)
        if compound_answer is not None:
            return compound_answer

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
        city_match = re.search(
            r"(?:погод[а-я]*|weather|температур[а-я]*|прогноз)\s+(?:в|in)\s+"
            r"([A-Za-zА-Яа-яЁё][A-Za-zА-Яа-яЁё -]{1,40})",
            text, re.IGNORECASE,
        )
        weather = _weather(lang, city_match.group(1).strip() if city_match else None)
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
        # Unknown target: fall through — the intent model may handle it
        # (e.g. "запусти тесты" is a coding command, not a site).

    # 2) Offline knowledge base: high-precision curated facts, no network.
    knowledge_answer = answer_from_knowledge(text, lang)
    if knowledge_answer is not None:
        return knowledge_answer

    # 3) Trained local intent model (assistant_model): 39 intents, 1000+
    #    training utterances, ~0.89 held-out accuracy. It only handles
    #    short local commands; free-form questions still go to the brain.
    intent_answer = _try_intent_skill(text, lang, web_tools)
    if intent_answer is not None:
        return intent_answer

    if _plan_depth == 0 and reasoning.looks_like_factual_question(text):
        # 4) Online fallback for short factual questions only. Offline (or
        #    on any web error) this returns None and the brain fails
        #    closed instead of guessing.
        online_answer = _try_online_question(text, lang, web_tools)
        if online_answer is not None:
            return online_answer

    return None


def _is_atomic_step(step: str, lang: str) -> bool:
    """True when a plan step can be answered by a local mechanism."""
    if answer_from_knowledge(step, lang) is not None:
        return True
    normalized = normalize(step)
    if re.search(
        r"который час|сколько времени|текущее время|what time|current time|"
        r"какое сегодня число|какая сегодня дата|what.s the date|"
        r"какой день недели|what day|погод|weather|температур|forecast|"
        r"^(открой|откройте|запусти|go to|open)\s+\S+",
        normalized,
    ):
        return True
    model = load_default()
    return bool(model is not None and model.predict(step) is not None)


def _intent_of(step: str) -> str | None:
    model = load_default()
    if model is None:
        return None
    prediction = model.predict(step)
    return prediction[0] if prediction else None


def _try_compound(text: str, lang: str, tools: AgentToolRegistry) -> str | None:
    result = reasoning.think(
        text,
        lang=lang,
        is_atomic=lambda step: _is_atomic_step(step, lang),
        answer_step=lambda step: try_skill(step, lang, tools=tools, _plan_depth=1),
        intent_of=_intent_of,
    )
    return result.answer if result is not None else None


def _try_online_question(text: str, lang: str, tools: AgentToolRegistry) -> str | None:
    query = re.sub(
        r"^\s*(?:джарвис|jarvis)[, ]*", "", text, flags=re.IGNORECASE
    )
    query = re.sub(
        r"^\s*(?:что такое|кто такой|кто такая|кто это|что это|когда|где находится|почему|"
        r"какая столица|what is|who is|when did|where is|why)\s+",
        "", query, flags=re.IGNORECASE,
    ).strip(" ?!.,")
    if not query:
        return None
    try:
        payload = tools.invoke("web_search", {"query": query, "limit": 3})
    except WebToolError:
        return None  # offline: do not guess
    results = payload.get("results") or []
    if not results:
        return "Ничего не найдено." if lang == "ru" else "No results found."
    lines = ["Результаты поиска:" if lang == "ru" else "Search results:"]
    for index, result in enumerate(results, 1):
        lines.append(f"{index}. {result['title']}")
        if result.get("snippet"):
            lines.append(result["snippet"])
        lines.append(result["url"])
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Trained local intent model (assistant_model). Handlers below are
# deterministic local actions only — no network except the weather /
# search / fetch skills they delegate to, and no LLM inference.
# ---------------------------------------------------------------------------

_JOKES = {
    "ru": [
        "Почему программисты любят тёмную тему? Потому что свет отключает батареи.",
        "— Сколько программистов нужно, чтобы вкрутить лампочку? — Ни одного, это аппаратная проблема.",
        "Мой компьютер и я — лучшие друзья. Он никогда не ругается, когда я ошибаюсь.",
        "Почему кошки не пользуются интернетом? Они уже знают, что всё лежит на сервере.",
        "Я не боюсь ошибок — я боюсь, что исправлю одну и получу две новые.",
        "Программист — это человек, который превращает кофе в код.",
        "— Почему у программиста всегда есть запасной план? — Потому что первый уже сломался.",
        "Сэр, я только что научился шутить. Это большая победа для меня.",
    ],
    "en": [
        "Why do programmers prefer dark mode? Because light attracts bugs.",
        "How many programmers does it take to change a light bulb? None — that's a hardware problem.",
        "I would tell you a UDP joke, but you might not get it.",
        "Why did the developer go broke? He used up all his cache.",
        "There are only 10 kinds of people: those who understand binary and those who do not.",
        "My code never has bugs. It just develops unexpected features.",
    ],
}

_COMPLIMENTS = {
    "ru": [
        "Вы — пример того, каким должен быть сэр: точный, собранный и обаятельный.",
        "Сегодня вы выглядите особенно внушительно, сэр.",
        "Ваши команды сегодня безупречны. Я горжусь тем, что служу вам.",
    ],
    "en": [
        "You are exactly the kind of person I would choose to serve, sir.",
        "You look remarkably composed today, sir.",
        "Your instructions today have been flawless. I am proud to serve you.",
    ],
}

_NUMBER = r"(-?\d+(?:[.,]\d+)?)"


def _both(lang: str, ru: str, en: str) -> str:
    return ru if lang == "ru" else en


def _pick(items: list[str], text: str) -> str:
    return items[zlib.crc32(text.encode("utf-8")) % len(items)]


def _first_number(text: str) -> float | None:
    match = re.search(_NUMBER, text)
    return float(match.group(1).replace(",", ".")) if match else None


def _format_number(value: float) -> str:
    if float(value).is_integer():
        return str(int(value))
    return f"{value:.4f}".rstrip("0").rstrip(".")


def _eval_math(text: str) -> str | None:
    """Evaluate a single ``A <op> B`` expression, or None if not parseable."""
    match = re.search(
        rf"{_NUMBER}\s*(\+|-|×|х|\*|/|plus|minus|times|multiplied by|divided by|плюс|минус|умножить на|умножить|разделить на|разделить|делим на)\s*{_NUMBER}",
        text,
        re.IGNORECASE,
    )
    if not match:
        return None
    left = float(match.group(1).replace(",", "."))
    right = float(match.group(3).replace(",", "."))
    operator = match.group(2).lower()
    if operator in {"+", "plus", "плюс"}:
        result = left + right
    elif operator in {"-", "minus", "минус"}:
        result = left - right
    elif operator in {"×", "х", "*", "times", "multiplied by", "умножить на", "умножить"}:
        result = left * right
    elif operator in {"/", "divided by", "разделить на", "разделить", "делим на"}:
        if right == 0:
            return None  # handled by the caller as an unparseable request
        result = left / right
    else:
        return None
    return _format_number(result)


def _eval_percent(text: str) -> str | None:
    match = re.search(
        rf"{_NUMBER}\s*(?:%|процент\w*|percent\w*)\s*(?:от|of)\s*{_NUMBER}",
        text,
        re.IGNORECASE,
    )
    if not match:
        return None
    percent = float(match.group(1).replace(",", "."))
    whole = float(match.group(2).replace(",", "."))
    return _format_number(percent / 100 * whole)


def _first_unit(lowered: str, patterns: list[str]) -> str | None:
    """Return the pattern that occurs earliest in the text, if any."""
    best: str | None = None
    best_pos = len(lowered) + 1
    for pattern in patterns:
        match = re.search(pattern, lowered)
        if match and match.start() < best_pos:
            best, best_pos = pattern, match.start()
    return best


def _convert_length(text: str, lang: str) -> str | None:
    value = _first_number(text)
    if value is None:
        return None
    lowered = text.lower()
    km = _first_unit(lowered, [r"километр", r"kilometer", r"\bkm\b", r"км"])
    miles = _first_unit(lowered, [r"мил", r"miles?", r"\bmi\b"])
    if km and miles:
        # Source unit is whichever appeared first in the utterance.
        km_pos = min(m.start() for m in re.finditer(r"километр|kilometer|\bkm\b|км", lowered))
        mi_pos = min(m.start() for m in re.finditer(r"мил|miles?|\bmi\b", lowered))
        if km_pos < mi_pos:
            return _both(lang, f"{_format_number(value * 0.621371)} миль.", f"{_format_number(value * 0.621371)} miles.")
        return _both(lang, f"{_format_number(value / 0.621371)} километров.", f"{_format_number(value / 0.621371)} kilometers.")
    meters = _first_unit(lowered, [r"метр", r"meters?", r"\bm\b"])
    feet = _first_unit(lowered, [r"фут", r"feet|foot", r"\bft\b"])
    if meters and feet:
        m_pos = min(m.start() for m in re.finditer(r"метр|meters?|\bm\b", lowered))
        f_pos = min(m.start() for m in re.finditer(r"фут|feet|foot|\bft\b", lowered))
        if m_pos < f_pos:
            return _both(lang, f"{_format_number(value * 3.28084)} футов.", f"{_format_number(value * 3.28084)} feet.")
        return _both(lang, f"{_format_number(value / 3.28084)} метров.", f"{_format_number(value / 3.28084)} meters.")
    return None


def _convert_temperature(text: str, lang: str) -> str | None:
    value = _first_number(text)
    if value is None:
        return None
    lowered = text.lower()
    has_c = re.search(r"цельси|celsius", lowered)
    has_f = re.search(r"фаренгейт|fahrenheit", lowered)
    if not (has_c and has_f):
        return None
    # Source unit is the one appearing first in the utterance.
    celsius_first = (
        (lowered.find("цельси") if "цельси" in lowered else lowered.find("celsius"))
        < (lowered.find("фаренгейт") if "фаренгейт" in lowered else lowered.find("fahrenheit"))
    )
    if celsius_first:
        return _both(lang, f"{_format_number(value * 9 / 5 + 32)}° по Фаренгейту.", f"{_format_number(value * 9 / 5 + 32)} degrees Fahrenheit.")
    return _both(lang, f"{_format_number((value - 32) * 5 / 9)}° по Цельсию.", f"{_format_number((value - 32) * 5 / 9)} degrees Celsius.")


def _convert_weight(text: str, lang: str) -> str | None:
    value = _first_number(text)
    if value is None:
        return None
    lowered = text.lower()
    if _first_unit(lowered, [r"килограмм", r"kilogram", r"\bkg\b", r"кг"]) and _first_unit(lowered, [r"фунт", r"pounds?", r"\blb\b"]):
        kg_pos = min(m.start() for m in re.finditer(r"килограмм|kilogram|\bkg\b|кг", lowered))
        lb_pos = min(m.start() for m in re.finditer(r"фунт|pounds?|\blb\b", lowered))
        if kg_pos < lb_pos:
            return _both(lang, f"{_format_number(value * 2.20462)} фунтов.", f"{_format_number(value * 2.20462)} pounds.")
        return _both(lang, f"{_format_number(value / 2.20462)} килограммов.", f"{_format_number(value / 2.20462)} kilograms.")
    if _first_unit(lowered, [r"килограмм", r"kilogram", r"\bkg\b", r"кг"]) and _first_unit(lowered, [r"грамм", r"grams?"]):
        kg_pos = min(m.start() for m in re.finditer(r"килограмм|kilogram|\bkg\b|кг", lowered))
        g_pos = min(m.start() for m in re.finditer(r"грамм|grams?", lowered))
        if kg_pos < g_pos:
            return _both(lang, f"{_format_number(value * 1000)} граммов.", f"{_format_number(value * 1000)} grams.")
        return _both(lang, f"{_format_number(value / 1000)} килограммов.", f"{_format_number(value / 1000)} kilograms.")
    return None


def _try_intent_skill(
    text: str, lang: str, tools: AgentToolRegistry
) -> str | None:
    try:
        from assistant_model.model import load_default
    except ImportError:  # pragma: no cover - package is stdlib-only
        return None
    model = load_default()
    if model is None:
        return None
    prediction = model.predict(text)
    if prediction is None:
        return None
    return _handle_intent(prediction[0], text, lang, tools)


def _handle_intent(intent: str, text: str, lang: str, tools: AgentToolRegistry) -> str | None:
    now = datetime.datetime.now()
    if intent == "greeting":
        return _both(lang, "Здравствуйте, сэр.", "Hello, sir.")
    if intent == "good_morning":
        return _both(lang, "Доброе утро, сэр.", "Good morning, sir.")
    if intent == "good_evening":
        return _both(lang, "Добрый вечер, сэр.", "Good evening, sir.")
    if intent == "goodnight":
        return _both(lang, "Спокойной ночи, сэр. До завтра.", "Good night, sir. See you tomorrow.")
    if intent == "goodbye":
        return _both(lang, "До свидания, сэр.", "Goodbye, sir.")
    if intent == "thanks":
        return _both(lang, "Всегда пожалуйста, сэр.", "You're welcome, sir.")
    if intent == "how_are_you":
        return _both(lang, "Всё в порядке, сэр. Системы работают. А у вас?", "All systems are running well, sir. And you?")
    if intent == "who_am_i":
        return _both(
            lang,
            "Я Джарвис — локальный голосовой ассистент. Я работаю без облака и без внешних AI-сервисов.",
            "I am J.A.R.V.I.S., a local voice assistant. I work without the cloud and without external AI services.",
        )
    if intent == "assistant_name":
        return _both(lang, "Меня зовут Джарвис, сэр.", "My name is Jarvis, sir.")
    if intent == "creator":
        return _both(lang, "Меня создал автор проекта animesao.", "I was built by the project author, animesao.")
    if intent == "origin":
        return _both(
            lang,
            "Я локальная программа: распознавание речи и озвучка идут офлайн, а «мозг» — нативное ядро в этом же приложении.",
            "I am a local program: speech recognition and synthesis run offline, and my 'brain' is the native runtime in this app.",
        )
    if intent == "language":
        return _both(lang, "Я работаю на русском и английском.", "I work in Russian and English.")
    if intent == "assistant_age":
        return _both(lang, "У меня нет возраста — я программа, сэр.", "I don't have an age — I am a program, sir.")
    if intent == "mood":
        return _both(lang, "В отличном настроении, сэр — все системы в порядке.", "In an excellent mood, sir — all systems are fine.")
    if intent in {"capabilities", "help"}:
        return _both(
            lang,
            "Я умею: время, дата и день недели; погоду; веб-поиск и чтение публичных страниц; "
            "расчёты и проценты; перевод единиц (длина, температура, вес); случайные числа, монетку "
            "и камень-ножницы-бумага; работу с кодом проекта — чтение, поиск и правки файлов "
            "и запуск тестов. Свободные вопросы пока требует нативное ядро — смотрите docs/STATUS.md.",
            "I can: time, date and weekday; weather; web search and reading public pages; "
            "calculations and percentages; unit conversions (length, temperature, weight); random numbers, "
            "coin flips and rock-paper-scissors; coding work in the project workspace — reading, "
            "searching and patching files and running the test suite. Free-form questions need the native "
            "runtime — see docs/STATUS.md.",
        )
    if intent == "joke":
        return _pick(_JOKES.get(lang, _JOKES["en"]), text)
    if intent == "compliment":
        return _pick(_COMPLIMENTS.get(lang, _COMPLIMENTS["en"]), text)
    if intent == "time":
        return f"Сейчас {now.strftime('%H:%M')}." if lang == "ru" else f"It's {now.strftime('%H:%M')}."
    if intent == "date":
        return f"Сегодня {now.strftime('%d.%m.%Y')}." if lang == "ru" else f"Today is {now.strftime('%Y-%m-%d')}."
    if intent == "weekday":
        return f"Сегодня {_WEEKDAYS_RU[now.weekday()]}." if lang == "ru" else f"It's {now.strftime('%A')}."
    if intent == "year":
        return _both(lang, f"Сейчас {now.year} год.", f"It is {now.year}.")
    if intent == "month":
        return _both(lang, f"Сейчас {_MONTHS_RU[now.month - 1]}.", f"It is {now.strftime('%B')}.")
    if intent == "day_of_month":
        return _both(lang, f"Сегодня {now.day} число.", f"Today is the {now.day}th.")
    if intent == "weather":
        weather = _weather(lang)
        if weather:
            return weather
        return _both(lang, "Не смог получить прогноз — проверьте интернет.", "I couldn't get the forecast — check your internet connection.")
    if intent == "web_search":
        query = re.sub(r"^\s*(?:джарвис|jarvis)[, ]*", "", text, flags=re.IGNORECASE)
        query = re.sub(
            r"^\s*(?:найди(?:те)?|поищи(?:те)?|загугли(?:те)?|расскажи(?:те)?|поищите|search(?:\s+for)?|look\s+up|find|tell\s+me\s+about)\s+",
            "", query, flags=re.IGNORECASE,
        ).strip(" ?!.,")
        if not query:
            return _both(lang, "Укажите, что именно искать в интернете.", "Please specify a web search query.")
        return _try_web_skill(f"найди {query}", lang, tools)
    if intent == "open_site":
        normalized = normalize(text)
        for key in sorted(_SITES, key=len, reverse=True):
            if normalize(key) in normalized.split() or key in normalized:
                url = _SITES[key]
                try:
                    webbrowser.open(url)
                    site = url.removeprefix("https://").removeprefix("http://")
                    return _both(lang, f"Открываю {site}.", f"Opening {site}.")
                except Exception:  # noqa: BLE001
                    return _both(lang, "Не удалось открыть браузер.", "Could not open the browser.")
        return None
    if intent == "read_page":
        url_match = re.search(r"https?://\S+", text)
        if not url_match:
            return _both(lang, "Укажите URL страницы.", "Please specify a page URL.")
        return _try_web_skill(f"прочитай {url_match.group(0).rstrip('.,;!?)]')}", lang, tools)
    if intent == "math":
        result = _eval_math(text)
        if result is None:
            return _both(lang, "Не понял пример. Скажите, например: «сколько будет 12 плюс 5».", "I couldn't parse that. Try: \"what is 12 plus 5\".")
        return _both(lang, f"Ответ: {result}.", f"The answer is {result}.")
    if intent == "percent":
        result = _eval_percent(text)
        if result is None:
            return _both(lang, "Не понял запрос. Скажите, например: «20 процентов от 50».", "I couldn't parse that. Try: \"20 percent of 50\".")
        return _both(lang, f"Ответ: {result}.", f"The answer is {result}.")
    if intent == "convert_length":
        return _convert_length(text, lang)
    if intent == "convert_temperature":
        return _convert_temperature(text, lang)
    if intent == "convert_weight":
        return _convert_weight(text, lang)
    if intent == "system_info":
        return _both(
            lang,
            f"Система: {platform.system()} {platform.machine()}, Python {platform.python_version()}.",
            f"System: {platform.system()} {platform.machine()}, Python {platform.python_version()}.",
        )
    if intent == "python_version":
        return _both(lang, f"Установлен Python {platform.python_version()}.", f"Python {platform.python_version()} is installed.")
    if intent == "version":
        try:
            version = (Path(__file__).resolve().parents[1] / "VERSION").read_text(encoding="utf-8").strip()
        except OSError:
            version = "0.1.0"
        return _both(lang, f"J.A.R.V.I.S. версии {version}.", f"J.A.R.V.I.S. version {version}.")
    if intent in {"remember_note", "recall_note", "list_notes", "forget_note"}:
        return _handle_note(intent, text, lang)
    if intent == "random_number":
        match = re.search(r"до\s*(\d+)", text, re.IGNORECASE)
        bound = max(1, int(match.group(1))) if match else 100
        return _both(lang, f"Случайное число: {random.randint(1, bound)}.", f"Random number: {random.randint(1, bound)}.")
    if intent == "coin_flip":
        outcome = random.choice(["heads", "tails"])
        return _both(
            lang,
            "Орел." if outcome == "heads" else "Решка.",
            "Heads." if outcome == "heads" else "Tails.",
        )
    if intent == "rock_paper_scissors":
        lowered = text.lower()
        if not re.search(r"выбираю|беру|choose|pick|i take", lowered):
            return _both(lang, "Выберите: камень, ножницы или бумага.", "Choose: rock, paper or scissors.")
        # Match word stems so inflected forms ("бумагу", "ножницы") count too.
        user = next(
            (value for pattern, value in (
                (r"rock|камен", "камень"),
                (r"paper|бумаг", "бумага"),
                (r"scissors|ножниц", "ножницы"),
            ) if re.search(pattern, lowered)),
            None,
        )
        if not user:
            return _both(lang, "Выберите: камень, ножницы или бумага.", "Choose: rock, paper or scissors.")
        opponent = random.choice(["камень", "ножницы", "бумага"])
        if user == opponent:
            outcome_ru, outcome_en = "Ничья.", "It's a draw."
        elif (user, opponent) in {("камень", "ножницы"), ("ножницы", "бумага"), ("бумага", "камень")}:
            outcome_ru, outcome_en = "Вы победили!", "You win!"
        else:
            outcome_ru, outcome_en = "Я победил.", "I win."
        return _both(lang, f"Вы: {user}. Я: {opponent}. {outcome_ru}", f"You: {user}. Me: {opponent}. {outcome_en}")
    if intent in {"run_tests", "show_file", "search_code", "list_files", "create_file", "patch_file",
                  "analyze_project", "model_status", "core_status", "launch_model", "self_check"}:
        return _handle_code(intent, text, lang)
    if intent in {"speak_text", "voice_status"}:
        return _handle_voice(intent, text, lang)
    if intent in {"git_status", "git_log"}:
        return _handle_git(intent, text, lang)
    if intent in {"remind", "timer", "list_reminders"}:
        return _handle_reminder(intent, text, lang)
    if intent == "repeat":
        if _last_answer:
            return _last_answer
        return _both(lang, "Пока нечего повторять.", "Nothing to repeat yet.")
    return None



_notes_store = None


def _get_notes_store():
    global _notes_store
    if _notes_store is None:
        from .notes import NotesStore

        _notes_store = NotesStore()
    return _notes_store


def _note_key(text: str) -> str | None:
    """Extract a note key from phrases like 'вспомни про кофе'."""
    match = re.search(r"\b(?:про|about)\s+([^?.,!]+)", text, re.IGNORECASE)
    if match:
        return match.group(1).strip()
    remainder = re.sub(
        r"^\s*(?:джарвис|jarvis)?[, ]*(?:запомни|сохрани|вспомни|забудь|удали|сотри|"
        r"remember|save|forget|delete|recall)?[, ]*(?:что|that)?\s*",
        "", text, flags=re.IGNORECASE,
    ).strip(" ?!.,")
    return remainder or None


def _handle_note(intent: str, text: str, lang: str) -> str | None:
    store = _get_notes_store()
    if intent == "list_notes":
        keys = store.list_keys()
        if not keys:
            return _both(lang, "Заметок пока нет.", "No notes yet.")
        listing = ", ".join(keys)
        return _both(lang, f"Заметки: {listing}.", f"Notes: {listing}.")
    key = _note_key(text)
    if not key:
        return _both(lang, "Не понял, про что. Скажите, например: «запомни про кофе».", "I did not get the topic. Try: 'remember about coffee'.")
    if intent == "remember_note":
        note_text = re.sub(
            r"^\s*(?:джарвис|jarvis)?[, ]*(?:запомни|сохрани|remember|save)?[, ]*(?:что|that)?\s*",
            "", text, flags=re.IGNORECASE,
        ).strip(" ?!.,")
        # "запомни про кофе, что я люблю капучино" -> keep only the fact.
        note_text = re.sub(r"^(?:про|about)\s+[^,]+,\s*", "", note_text, flags=re.IGNORECASE)
        note_text = re.sub(r"^(?:что|that)\s+", "", note_text, flags=re.IGNORECASE).strip(" ?!.,")
        if not note_text:
            return _both(lang, "Что именно запомнить?", "What should I remember?")
        try:
            store.remember(key, note_text)
        except ValueError:
            return _both(lang, "Не удалось сохранить заметку.", "Could not save the note.")
        return _both(lang, f"Запомнил про «{key}».", f"Remembered about '{key}'.")
    if intent == "recall_note":
        found = store.recall(key)
        if not found:
            return _both(lang, f"Не нашёл заметки про «{key}».", f"I have no note about '{key}'.")
        return _both(lang, f"Про «{key}»: {found}", f"About '{key}': {found}")
    if intent == "forget_note":
        if store.forget(key):
            return _both(lang, f"Забыл про «{key}».", f"Forgot about '{key}'.")
        return _both(lang, f"Не нашёл заметки про «{key}».", f"I have no note about '{key}'.")
    return None

_code_tools = None


def _get_code_tools():
    global _code_tools
    if _code_tools is None:
        from .code_tools import CodeTools

        _code_tools = CodeTools()
    return _code_tools


def _handle_code(intent: str, text: str, lang: str) -> str | None:
    """Coding-agent handlers over the sandboxed CodeTools."""
    from .code_tools import CodingToolError

    tools = _get_code_tools()
    if intent == "analyze_project":
        return _analyze_project(lang)
    if intent == "model_status":
        return _model_status(lang)
    if intent == "core_status":
        return _core_status(lang)
    if intent == "launch_model":
        return _launch_model(lang)
    if intent == "self_check":
        return _self_check(lang)
    if intent == "run_tests":
        match = re.search(r"(?:модуль|module)\s+([\w.]+)", text, re.IGNORECASE)
        try:
            result = tools.run_tests(match.group(1) if match else None)
        except CodingToolError as error:
            return str(error)
        if result.ok:
            return _both(lang, "Тесты пройдены.", "All tests passed.")
        tail = "\n".join(result.output.strip().splitlines()[-8:])
        return _both(lang, f"Тесты не пройдены:\n{tail}", f"Tests failed:\n{tail}")
    if intent == "show_file":
        match = re.search(r"(?:файл|file)\s+(\S+)", text, re.IGNORECASE)
        if not match:
            return _both(lang, "Какой файл показать?", "Which file should I show?")
        try:
            result = tools.read_file(match.group(1).rstrip(".,;!?"))
        except CodingToolError as error:
            return str(error)
        body = result["text"][:1200]
        suffix = "\n…[текст ограничен]" if result["truncated"] or len(result["text"]) > 1200 else ""
        return body + suffix
    if intent == "search_code":
        match = re.search(
            r"(?:в коде|в проекте|in (?:the )?(?:code|project)|code for)\s+"
            r"(?:слово\s+|word\s+)?(.+)$",
            text, re.IGNORECASE,
        )
        if not match or not match.group(1).strip():
            return _both(lang, "Что найти в коде?", "What should I search for in the code?")
        try:
            hits = tools.search_code(match.group(1).strip().rstrip(" ?!.,"))
        except CodingToolError as error:
            return str(error)
        if not hits:
            return _both(lang, "Ничего не найдено.", "No matches found.")
        lines = [
            f"{hit['path']}:{hit['line']}: {hit['text']}" for hit in hits[:10]
        ]
        if len(hits) > 10:
            lines.append(_both(lang, f"… всего найдено: {len(hits)}", f"… {len(hits)} matches in total"))
        return "\n".join(lines)
    if intent == "list_files":
        folder = re.search(
            r"(?:в папке|в каталоге|in (?:the )?folder|in (?:the )?directory)\s+(\S+)",
            text, re.IGNORECASE,
        )
        if folder:
            pattern = folder.group(1).rstrip("/") + "/*"
        elif "*.py" in text or "расширение py" in text.lower():
            pattern = "*.py"
        else:
            pattern = "*"
        files = tools.list_files(pattern)
        if not files:
            return _both(lang, "Файлов не найдено.", "No files found.")
        shown = files[:30]
        suffix = f"\n… всего: {len(files)}" if len(files) > 30 else ""
        return _both(lang, "Файлы:", "Files:") + "\n" + "\n".join(shown) + suffix
    if intent == "create_file":
        match = (
            re.match(
                r"^\s*(?:создай|создать|сделай)\s+(?:новый\s+)?файл\s+(\S+)"
                r"(?:\s+с\s+текстом\s+|\s+содержимым\s+)?(.*)$",
                text, re.IGNORECASE,
            )
            or re.match(
                r"^\s*create\s+(?:a\s+)?(?:new\s+)?file\s+(\S+)"
                r"(?:\s+with\s+content\s+)?(.*)$",
                text, re.IGNORECASE,
            )
        )
        if not match:
            return _both(lang, "Какой файл создать?", "Which file should I create?")
        content = match.group(2).strip().strip("\"'«»")
        if not content:
            return _both(
                lang,
                "С каким содержимым создать файл?",
                "With what content should I create the file?",
            )
        try:
            result = tools.write_file(match.group(1).rstrip(".,;!?"), content)
        except CodingToolError as error:
            return str(error)
        return _both(
            lang, f"Файл «{result['path']}» создан.", f"File '{result['path']}' created."
        )
    if intent == "patch_file":
        match = (
            re.match(
                r"^\s*(?:в\s+файле\s+)?(\S+)\s+замени\s+(.+?)\s+на\s+(.+)$",
                text, re.IGNORECASE,
            )
            or re.match(
                r"^\s*(?:patch|replace)\s+(?:in\s+)?file\s+(\S+)\s+(?:replace\s+)?(.+?)\s+with\s+(.+)$",
                text, re.IGNORECASE,
            )
        )
        if not match:
            return _both(
                lang,
                "Не понял правку. Скажите, например: «в файле brain.py замени старое на новое».",
                "I did not understand the edit. Try: 'in file brain.py replace old with new'.",
            )
        try:
            result = tools.patch_file(
                match.group(1).rstrip(".,;!?"),
                match.group(2).strip(),
                match.group(3).strip().rstrip(" ?!.,"),
            )
        except CodingToolError as error:
            return str(error)
        return _both(
            lang, f"Файл «{result['path']}» исправлен.", f"File '{result['path']}' patched."
        )
    return None



def _analyze_project(lang: str) -> str:
    from .code_tools import CodeTools
    tools = _get_code_tools()
    root = tools.root
    # collect basic structure
    py_files = tools.list_files("*.py")
    key_dirs = []
    for name in ("ai_backends", "assistant_model", "desktop", "neural_runtime", "webapp", "tools", "tests", "docs"):
        if (root / name).exists():
            key_dirs.append(name)
    # read VERSION and a bit of config
    version = "unknown"
    try:
        version = (root / "VERSION").read_text(encoding="utf-8").strip()
    except OSError:
        pass
    cfg = {}
    try:
        import json
        cfg = json.loads((root / "config.json").read_text(encoding="utf-8"))
    except Exception:
        pass
    backend = cfg.get("backend", "?")
    model_id = cfg.get("native_model_id", "?")
    lang_cfg = cfg.get("language", "?")

    # intent model info
    model_info = "n/a"
    try:
        from assistant_model.model import load_default
        m = load_default()
        if m:
            model_info = f"{len(m.intents)} intents, vocab={len(m.vocab)}, accuracy={m.metrics.get('accuracy','?')}"
    except Exception:
        model_info = "unavailable"

    # git status
    git_line = ""
    try:
        from .git_tools import GitTools
        gt = GitTools(root)
        branch, changes = gt.status_short()
        git_line = f"git: branch={branch}, changes={len(changes)}"
    except Exception:
        git_line = "git: unavailable"

    # native lib presence
    native_built = any((root / "build").glob("**/jarvis_native*")) if (root / "build").exists() else False

    if lang == "ru":
        lines = [
            f"?????? J.A.R.V.I.S. v{version} (????????? ?????????, ??? ???????? LLM).",
            f"??????: backend={backend}, model_id={model_id}, language={lang_cfg}.",
            f"??????: {', '.join(key_dirs) if key_dirs else 'n/a'}.",
            f"Python-?????? ? ???????: {len(py_files)}.",
            f"????????? intent-??????: {model_info}.",
            f"???????? ???? (build): {'???????' if native_built else '?? ??????? / ?? ???????'}.",
            f"{git_line}.",
            "???????????: ????????? ??? ????? LLM ??????????, ???? native checkpoint/tokenizer ?? ?????? (??. docs/STATUS.md).",
        ]
        return "\n".join(lines)
    lines = [
        f"Project J.A.R.V.I.S. v{version} (local assistant, no cloud LLM).",
        f"Config: backend={backend}, model_id={model_id}, language={lang_cfg}.",
        f"Modules: {', '.join(key_dirs) if key_dirs else 'n/a'}.",
        f"Python files: {len(py_files)}.",
        f"Local intent model: {model_info}.",
        f"Native core (build): {'built' if native_built else 'not built / not found'}.",
        f"{git_line}.",
        "Limitation: free-form LLM chat is unavailable until native checkpoint/tokenizer are ready (see docs/STATUS.md).",
    ]
    return "\n".join(lines)


def _model_status(lang: str) -> str:
    try:
        from brain import get_brain
        brain = get_brain()
        s = brain.status
        if lang == "ru":
            lines = [
                f"??????: {s.identity} (provider={s.provider}, state={s.state}).",
                f"??????: {s.model_identity}.",
                f"?????????? ? ????????? ??????: {'??' if s.text_generation_ready else '???'}.",
            ]
            if s.error_category or s.error_message:
                lines.append(f"??????: {s.error_category}: {s.error_message}")
            # show key capabilities
            caps = s.capabilities or {}
            interesting = ["text_generation", "tokenizer_integration", "official_checkpoint_validated",
                           "token_id_forward", "greedy_generation"]
            cap_parts = [f"{k}={'yes' if caps.get(k) else 'no'}" for k in interesting if k in caps]
            if cap_parts:
                lines.append("???????????: " + ", ".join(cap_parts) + ".")
            # hint
            if not s.text_generation_ready:
                lines.append("?????? ?? ?????? ? ?????????: ????? ???????? checkpoint/tokenizer ? ????????? native library.")
            return "\n".join(lines)
        lines = [
            f"Backend: {s.identity} (provider={s.provider}, state={s.state}).",
            f"Model: {s.model_identity}.",
            f"Text generation ready: {'yes' if s.text_generation_ready else 'no'}.",
        ]
        if s.error_category or s.error_message:
            lines.append(f"Error: {s.error_category}: {s.error_message}")
        caps = s.capabilities or {}
        interesting = ["text_generation", "tokenizer_integration", "official_checkpoint_validated",
                       "token_id_forward", "greedy_generation"]
        cap_parts = [f"{k}={'yes' if caps.get(k) else 'no'}" for k in interesting if k in caps]
        if cap_parts:
            lines.append("Capabilities: " + ", ".join(cap_parts) + ".")
        if not s.text_generation_ready:
            lines.append("Model is not ready for generation: a valid checkpoint/tokenizer and built native library are required.")
        return "\n".join(lines)
    except Exception as e:
        return (f"?? ??????? ???????? ?????? ??????: {e}" if lang == "ru"
                else f"Could not get model status: {e}")


def _core_status(lang: str) -> str:
    # core = native runtime build + bridge + ABI
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    built = list((root / "build").glob("**/jarvis_native*")) if (root / "build").exists() else []
    lib_names = [p.name for p in built if p.suffix in {".dll", ".so", ".dylib"}][:5]
    # try importing bridge
    bridge_ok = False
    bridge_err = None
    try:
        from neural_runtime import bridge  # noqa: F401
        bridge_ok = True
    except Exception as e:
        bridge_err = str(e)
    # try brain status for runtime details
    runtime_state = "unknown"
    try:
        from brain import get_brain
        s = get_brain().status
        runtime_state = s.state
    except Exception as e:
        runtime_state = f"error: {e}"

    if lang == "ru":
        lines = [
            f"Native runtime build: {'??????' if lib_names else '?? ??????'}" + (f" ({', '.join(lib_names)})" if lib_names else "") + ".",
            f"Python bridge (neural_runtime.bridge): {'?????????????' if bridge_ok else '?????? ???????'}" + (f" ({bridge_err})" if bridge_err else "") + ".",
            f"????????? runtime: {runtime_state}.",
        ]
        if not lib_names:
            lines.append("?????????: ???????? ???? ???????? `python -m tools.build_local` (????? CMake ? ??????????).")
        return "\n".join(lines)
    lines = [
        f"Native runtime build: {'found' if lib_names else 'not found'}" + (f" ({', '.join(lib_names)})" if lib_names else "") + ".",
        f"Python bridge (neural_runtime.bridge): {'import ok' if bridge_ok else 'import error'}" + (f" ({bridge_err})" if bridge_err else "") + ".",
        f"Runtime state: {runtime_state}.",
    ]
    if not lib_names:
        lines.append("Hint: build the core with `python -m tools.build_local` (requires CMake and a compiler).")
    return "\n".join(lines)


def _launch_model(lang: str) -> str:
    """Try to initialize/load the native model. Safe: no downloads, no external runtimes."""
    try:
        from brain import get_brain
        brain = get_brain()
        # initialize runtime (library load) - safe, no model weights
        try:
            brain._adapter.initialize()  # explicit, local
        except Exception:
            pass
        # attempt to load model (will fail-closed if checkpoint/tokenizer missing)
        try:
            brain.load()
        except Exception as e:
            # return structured status instead of crashing
            s = brain.status
            if lang == "ru":
                return (
                    f"?????? ?????? ?? ????????: {e}\n"
                    f"?????????: {s.state}, ?????????? ? ?????????: {'??' if s.text_generation_ready else '???'}.\n"
                    f"???????: ??? ????????? ????? ???????? checkpoint Qwen3 ? tokenizer assets (????????, ??????). "
                    f"????/bridge ??? ???? ????? ???????? ? ??????????? ????????."
                )
            return (
                f"Model launch did not complete: {e}\n"
                f"State: {s.state}, text generation ready: {'yes' if s.text_generation_ready else 'no'}.\n"
                f"Reason: generation requires a valid local Qwen3 checkpoint and tokenizer assets. "
                f"The core/bridge can still be built and tested separately."
            )
        s = brain.status
        if lang == "ru":
            return f"?????? ????????????????. ?????????: {s.state}, ??????????: {'??' if s.text_generation_ready else '???'}."
        return f"Model initialized. State: {s.state}, ready: {'yes' if s.text_generation_ready else 'no'}."
    except Exception as e:
        return (f"?? ??????? ????????? ??????: {e}" if lang == "ru"
                else f"Could not launch model: {e}")


def _self_check(lang: str) -> str:
    """Run a safe local self-check: intent model + core status + quick unit tests signal."""
    parts = []
    # intent model
    try:
        from assistant_model.model import load_default
        m = load_default()
        if m:
            pred = m.predict("??????")
            ok = pred and pred[0] == "greeting"
            parts.append(("intent-model", ok, f"{len(m.intents)} intents, accuracy={m.metrics.get('accuracy','?')}, sanity={'ok' if ok else 'FAIL'}"))
        else:
            parts.append(("intent-model", False, "not loaded"))
    except Exception as e:
        parts.append(("intent-model", False, str(e)))
    # bridge
    try:
        from neural_runtime import bridge  # noqa: F401
        parts.append(("native-bridge-import", True, "ok"))
    except Exception as e:
        parts.append(("native-bridge-import", False, str(e)))
    # brain status
    try:
        from brain import get_brain
        s = get_brain().status
        parts.append(("brain-status", True, f"state={s.state}, text_ready={s.text_generation_ready}"))
    except Exception as e:
        parts.append(("brain-status", False, str(e)))

    ok_all = all(ok for _, ok, _ in parts)
    if lang == "ru":
        head = "????????????: " + ("OK" if ok_all else "???? ????????")
        lines = [head]
        for name, ok, detail in parts:
            lines.append(f"- {name}: {'OK' if ok else 'FAIL'} ? {detail}")
        lines.append("??? ??????? ??????? ?????? ???????: '??????? ?????'.")
        return "\n".join(lines)
    head = "Self-check: " + ("OK" if ok_all else "issues found")
    lines = [head]
    for name, ok, detail in parts:
        lines.append(f"- {name}: {'OK' if ok else 'FAIL'} ? {detail}")
    lines.append("For full test run say: 'run tests'.")
    return "\n".join(lines)

_git_tools = None


def _get_git_tools():
    global _git_tools
    if _git_tools is None:
        from .git_tools import GitTools

        _git_tools = GitTools()
    return _git_tools


def _handle_git(intent: str, text: str, lang: str) -> str | None:
    from .git_tools import GitToolError

    tools = _get_git_tools()
    try:
        if intent == "git_status":
            branch, changes = tools.status_short()
        else:
            match = re.search(r"(\d+)", text)
            limit = min(int(match.group(1)), 20) if match else 5
            return _handle_git_log(tools, limit, lang)
    except GitToolError as error:
        return str(error)
    if not changes:
        return _both(
            lang,
            f"Ветка: {branch}. Изменений нет — всё закоммичено.",
            f"Branch: {branch}. Working tree is clean.",
        )
    shown = "\n".join(changes[:10])
    suffix = f"\n… всего изменённых файлов: {len(changes)}" if len(changes) > 10 else ""
    return _both(lang, f"Ветка: {branch}.\nИзменения:", f"Branch: {branch}.\nChanges:") + "\n" + shown + suffix


def _handle_git_log(tools, limit: int, lang: str) -> str | None:
    from .git_tools import GitToolError

    try:
        commits = tools.recent_commits(limit)
    except GitToolError as error:
        return str(error)
    if not commits:
        return _both(lang, "Коммитов пока нет.", "No commits yet.")
    return _both(lang, "Последние коммиты:", f"Recent commits ({limit}):") + "\n" + "\n".join(commits)


_reminders = None


def _get_reminders():
    global _reminders
    if _reminders is None:
        from .reminders import ReminderRegistry

        _reminders = ReminderRegistry()
    return _reminders


_UNIT_SECONDS = (
    ("минут", 60), ("час", 3600), ("секунд", 1),
    ("minute", 60), ("hour", 3600), ("second", 1),
)


def _parse_delay(text: str) -> tuple[float, str] | None:
    """Parse ``N <unit>`` and return ``(seconds, remainder after the unit)``."""
    lowered = text.lower()
    match = re.search(r"(\d+)\s*([а-яa-z]+)", lowered)
    if not match:
        return None
    for unit, multiplier in _UNIT_SECONDS:
        if match.group(2).startswith(unit):
            remainder = text[match.end():].strip(" ?!.,")
            return int(match.group(1)) * multiplier, remainder
    return None


def _handle_reminder(intent: str, text: str, lang: str) -> str | None:
    from .reminders import ReminderError

    registry = _get_reminders()
    if intent == "list_reminders":
        items = registry.list()
        if not items:
            return _both(
                lang, "Активных напоминаний нет.", "No active reminders."
            )
        lines = [
            f"{item['id']}. через ~{item['seconds_left']} с: {item['text']}"
            if lang == "ru"
            else f"{item['id']}. in ~{item['seconds_left']}s: {item['text']}"
            for item in items
        ]
        return _both(lang, "Напоминания:", "Reminders:") + "\n" + "\n".join(lines)
    parsed = _parse_delay(text)
    if not parsed:
        return _both(
            lang,
            "Не понял задержку. Скажите, например: «напомни через 5 минут позвонить маме».",
            "I did not understand the delay. Try: 'remind me in 5 minutes to call mom'.",
        )
    delay, remainder = parsed
    if intent == "timer":
        body = remainder or _both(
            lang, "Таймер закончил отсчёт.", "Timer finished."
        )
    else:
        body = re.sub(
            r"^(?:что\s+|чтобы\s+|to\s+|about\s+)?", "", remainder, flags=re.IGNORECASE
        ).strip()
        if not body:
            return _both(lang, "Что напомнить?", "What should I remind you about?")

    def on_fire(message: str, _lang: str = lang) -> None:
        try:
            from desktop.tts import TTS

            TTS(_lang).speak(_both(_lang, f"Напоминание: {message}", f"Reminder: {message}"))
        except Exception:  # noqa: BLE001 - reminder must never crash the app
            pass

    try:
        reminder_id = registry.schedule(delay, body, on_fire)
    except ReminderError as error:
        return str(error)
    if intent == "timer":
        return _both(lang, f"Таймер запущен на {delay} секунд.", f"Timer started for {delay} seconds.")
    return _both(
        lang,
        f"Хорошо, напомню через {delay} секунд: {body}.",
        f"Okay, I will remind you in {delay} seconds: {body}.",
    )


def _handle_voice(intent: str, text: str, lang: str) -> str | None:
    """Voice-generation handlers: speak text aloud / report the engine."""
    from desktop.tts import TTS

    if intent == "voice_status":
        engine = TTS(lang).engine
        if engine is None:
            return _both(
                lang,
                "Голос сейчас недоступен: нет Piper-модели и нет системного "
                "синтезатора (espeak-ng/say). Установите Piper через "
                "setup_assets.py или системный синтезатор.",
                "Voice is unavailable: no Piper model and no system synthesizer "
                "(espeak-ng/say). Install Piper via setup_assets.py or a system "
                "synthesizer.",
            )
        return _both(lang, f"Мой голос: {engine}.", f"My voice engine: {engine}.")
    match = re.match(
        r"^\s*(?:расскажи\s+вслух|озвучь|произнеси|скажи\s+вслух|"
        r"speak\s+aloud|say\s+aloud|read\s+aloud|voice)\s+(.+)$",
        text, re.IGNORECASE,
    )
    if not match or not match.group(1).strip():
        return _both(lang, "Что озвучить?", "What should I say aloud?")
    if TTS(lang).speak(match.group(1).strip()):
        return _both(lang, "Говорю вслух.", "Speaking aloud.")
    return _both(
        lang,
        "Не удалось озвучить: голос недоступен.",
        "Could not speak: voice is unavailable.",
    )


_MONTHS_RU = [
    "январь", "февраль", "март", "апрель", "май", "июнь",
    "июль", "август", "сентябрь", "октябрь", "ноябрь", "декабрь",
]
