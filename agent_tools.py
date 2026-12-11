"""Read-only web research tools shared by the desktop and web assistant.

The module never executes commands or writes files. Search uses DuckDuckGo's
HTML results page; page fetches require HTTPS and reject non-public IP targets.
"""
from __future__ import annotations

import html
import ipaddress
import re
import socket
from dataclasses import asdict, dataclass
from html.parser import HTMLParser
from typing import Callable, Iterable, Mapping
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qs, urlencode, urljoin, urlsplit, urlunsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener


_MAX_URL_CHARS = 4096
_MAX_RESULT_TITLE_CHARS = 240
_MAX_RESULT_SNIPPET_CHARS = 500
_MAX_PAGE_TITLE_CHARS = 300


class WebToolError(RuntimeError):
    """A safe, user-facing web tool failure."""


@dataclass(frozen=True)
class WebSearchResult:
    title: str
    url: str
    snippet: str


@dataclass(frozen=True)
class WebPage:
    title: str
    url: str
    text: str
    truncated: bool


class _DuckDuckGoParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.results: list[dict[str, str]] = []
        self._field: tuple[str, int, str] | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        values = dict(attrs)
        classes = set((values.get("class") or "").split())
        if tag == "a" and "result__a" in classes:
            self.results.append({
                "title": "",
                "url": values.get("href") or "",
                "snippet": "",
            })
            self._field = ("title", len(self.results) - 1, tag)
        elif "result__snippet" in classes and self.results:
            self._field = ("snippet", len(self.results) - 1, tag)

    def handle_endtag(self, tag: str) -> None:
        if self._field is not None and self._field[2] == tag:
            self._field = None

    def handle_data(self, data: str) -> None:
        if self._field is not None:
            field, index, _ = self._field
            self.results[index][field] += data


class _PageTextParser(HTMLParser):
    _IGNORED_TAGS = {"script", "style", "noscript", "svg", "iframe", "template"}
    _BLOCK_TAGS = {
        "address", "article", "blockquote", "br", "dd", "div", "dl", "dt",
        "h1", "h2", "h3", "h4", "h5", "h6", "li", "main", "ol", "p",
        "pre", "section", "table", "td", "th", "tr", "ul",
    }

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.title_parts: list[str] = []
        self.text_parts: list[str] = []
        self._inside_title = False
        self._ignored_depth = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in self._IGNORED_TAGS:
            self._ignored_depth += 1
        if tag == "title":
            self._inside_title = True
        elif self._ignored_depth == 0 and tag in self._BLOCK_TAGS:
            self.text_parts.append(" ")

    def handle_endtag(self, tag: str) -> None:
        if tag == "title":
            self._inside_title = False
        if tag in self._IGNORED_TAGS:
            self._ignored_depth = max(0, self._ignored_depth - 1)
        elif self._ignored_depth == 0 and tag in self._BLOCK_TAGS:
            self.text_parts.append(" ")

    def handle_data(self, data: str) -> None:
        if self._inside_title:
            self.title_parts.append(data)
        elif self._ignored_depth == 0:
            self.text_parts.append(data)


class _SafeRedirectHandler(HTTPRedirectHandler):
    def __init__(self, validate_url: Callable[[str], str]) -> None:
        super().__init__()
        self._validate_url = validate_url

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        absolute_url = urljoin(req.full_url, newurl)
        self._validate_url(absolute_url)
        return super().redirect_request(req, fp, code, msg, headers, absolute_url)


def _resolve_addresses(host: str) -> Iterable[str]:
    try:
        records = socket.getaddrinfo(host, None, type=socket.SOCK_STREAM)
    except OSError as error:
        raise WebToolError("Не удалось определить публичный адрес сайта.") from error
    return (record[4][0] for record in records)


def _normalized_text(parts: list[str]) -> str:
    return " ".join(" ".join(parts).split())


def _extract_result_url(raw_url: str) -> str | None:
    try:
        if not isinstance(raw_url, str) or len(raw_url) > _MAX_URL_CHARS:
            return None
        absolute = urljoin("https://html.duckduckgo.com/", html.unescape(raw_url.strip()))
        parsed = urlsplit(absolute)
        if parsed.hostname and parsed.hostname.lower() in {
            "duckduckgo.com", "www.duckduckgo.com", "html.duckduckgo.com",
        } and parsed.path == "/l/":
            destination = parse_qs(parsed.query).get("uddg", [""])[0]
            if destination:
                absolute = html.unescape(destination)
                parsed = urlsplit(absolute)
        if parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password:
            return None
        host = parsed.hostname.rstrip(".").lower()
        if host in {"localhost", "localhost.localdomain"} or host.endswith(".local"):
            return None
        try:
            address = ipaddress.ip_address(host)
        except ValueError:
            pass
        else:
            if not address.is_global:
                return None
        return urlunsplit(("https", parsed.netloc, parsed.path, parsed.query, ""))
    except (AttributeError, TypeError, ValueError):
        return None


class WebResearchClient:
    """Bounded HTTPS search/fetch client; `opener` and `resolver` are test seams."""

    SEARCH_ENDPOINT = "https://html.duckduckgo.com/html/"
    USER_AGENT = "JarvisWebResearch/1.0 (read-only)"

    def __init__(self,
                 timeout: float = 8.0,
                 max_response_bytes: int = 1_000_000,
                 max_page_chars: int = 12_000,
                 opener=None,
                 resolver: Callable[[str], Iterable[str]] = _resolve_addresses) -> None:
        if timeout <= 0 or max_response_bytes <= 0 or max_page_chars <= 0:
            raise ValueError("web research limits must be positive")
        self.timeout = timeout
        self.max_response_bytes = max_response_bytes
        self.max_page_chars = max_page_chars
        self._resolver = resolver
        self._opener = (
            opener if opener is not None
            else build_opener(_SafeRedirectHandler(self._validate_fetch_url))
        )

    def _validate_fetch_url(self, url: str) -> str:
        if not isinstance(url, str) or not url or len(url) > _MAX_URL_CHARS:
            raise WebToolError("Некорректный или слишком длинный URL страницы.")
        if any(ord(character) < 0x20 or character.isspace() for character in url):
            raise WebToolError("URL содержит пробелы или управляющие символы.")
        try:
            parsed = urlsplit(url)
            host = parsed.hostname
            _ = parsed.port  # Validate malformed and out-of-range ports before opening.
        except ValueError as error:
            raise WebToolError("Некорректный URL страницы.") from error
        if parsed.scheme.lower() != "https":
            raise WebToolError("Разрешены только HTTPS-страницы.")
        if not host or parsed.username or parsed.password:
            raise WebToolError("Некорректный URL страницы.")
        host = host.rstrip(".").lower()
        if not host or host in {"localhost", "localhost.localdomain"} or host.endswith(".local"):
            raise WebToolError("Локальные адреса недоступны для веб-инструмента.")
        try:
            address = ipaddress.ip_address(host)
        except ValueError:
            try:
                addresses = list(self._resolver(host))
            except Exception as error:  # noqa: BLE001
                raise WebToolError("Не удалось определить адрес сайта.") from error
            if not addresses:
                raise WebToolError("Не удалось определить адрес сайта.")
            try:
                public = all(ipaddress.ip_address(item.split("%", 1)[0]).is_global
                             for item in addresses)
            except (AttributeError, TypeError, ValueError) as error:
                raise WebToolError("Сайт разрешается в некорректный IP-адрес.") from error
            if not public:
                raise WebToolError("Сайт разрешается в непубличный IP-адрес.")
        else:
            if not address.is_global:
                raise WebToolError("Локальные и непубличные IP-адреса недоступны.")
        return urlunsplit(("https", parsed.netloc, parsed.path or "/", parsed.query, ""))

    def _read_response(self, request: Request) -> tuple[bytes, object]:
        response = self._opener.open(request, timeout=self.timeout)
        try:
            data = response.read(self.max_response_bytes + 1)
            if len(data) > self.max_response_bytes:
                raise WebToolError("Ответ сайта превышает лимит размера.")
            return data, response
        except Exception:
            close = getattr(response, "close", None)
            if close is not None:
                close()
            raise

    def search(self, query: str, limit: int = 5) -> list[WebSearchResult]:
        if not isinstance(query, str) or not query.strip():
            raise WebToolError("Укажите поисковый запрос.")
        query = query.strip()
        if len(query) > 512:
            raise WebToolError("Поисковый запрос длиннее 512 символов.")
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 10:
            raise WebToolError("Число результатов должно быть от 1 до 10.")

        url = self.SEARCH_ENDPOINT + "?" + urlencode({"q": query})
        request = Request(url, headers={
            "User-Agent": self.USER_AGENT,
            "Accept": "text/html",
            "Accept-Encoding": "identity",
        })
        try:
            payload, response = self._read_response(request)
            try:
                content_type = response.headers.get("Content-Type", "text/html")
                if "html" not in content_type.lower():
                    raise WebToolError("Поисковый сервис вернул неподдерживаемый формат.")
            finally:
                close = getattr(response, "close", None)
                if close is not None:
                    close()
        except WebToolError:
            raise
        except (HTTPError, URLError, TimeoutError, OSError) as error:
            raise WebToolError("Не удалось подключиться к поисковому сервису.") from error

        parser = _DuckDuckGoParser()
        try:
            parser.feed(payload.decode("utf-8", errors="replace"))
            parser.close()
        except Exception as error:
            raise WebToolError("Не удалось разобрать результаты поиска.") from error

        results: list[WebSearchResult] = []
        seen: set[str] = set()
        for raw in parser.results:
            result_url = _extract_result_url(raw["url"])
            title = _normalized_text([raw["title"]])[:_MAX_RESULT_TITLE_CHARS]
            snippet = _normalized_text([raw["snippet"]])[:_MAX_RESULT_SNIPPET_CHARS]
            if result_url and title and result_url not in seen:
                results.append(WebSearchResult(title, result_url, snippet))
                seen.add(result_url)
                if len(results) == limit:
                    break
        return results

    def fetch_page(self, url: str) -> WebPage:
        if not isinstance(url, str):
            raise WebToolError("URL страницы должен быть строкой.")
        url = self._validate_fetch_url(url.strip())
        request = Request(url, headers={
            "User-Agent": self.USER_AGENT,
            "Accept": "text/html,application/xhtml+xml,text/plain",
            "Accept-Encoding": "identity",
        })
        try:
            payload, response = self._read_response(request)
            try:
                final_url = self._validate_fetch_url(response.geturl())
                content_type = response.headers.get("Content-Type", "").lower()
                if not any(kind in content_type for kind in
                           ("text/html", "application/xhtml+xml", "text/plain")):
                    raise WebToolError("Разрешены только HTML- и текстовые страницы.")
                charset = "utf-8"
                get_charset = getattr(response.headers, "get_content_charset", None)
                if get_charset is not None:
                    charset = get_charset() or charset
                else:
                    match = re.search(r"charset=([\w.-]+)", content_type)
                    if match:
                        charset = match.group(1)
            finally:
                close = getattr(response, "close", None)
                if close is not None:
                    close()
        except WebToolError:
            raise
        except (HTTPError, URLError, TimeoutError, OSError) as error:
            raise WebToolError("Не удалось загрузить страницу.") from error

        try:
            decoded = payload.decode(charset, errors="replace")
        except LookupError:
            decoded = payload.decode("utf-8", errors="replace")
        if "text/plain" in content_type:
            title = ""
            text = " ".join(decoded.split())
        else:
            parser = _PageTextParser()
            try:
                parser.feed(decoded)
                parser.close()
            except Exception as error:
                raise WebToolError("Не удалось разобрать страницу.") from error
            title = _normalized_text(parser.title_parts)[:_MAX_PAGE_TITLE_CHARS]
            text = _normalized_text(parser.text_parts)
        truncated = len(text) > self.max_page_chars
        return WebPage(title, final_url, text[:self.max_page_chars], truncated)


class AgentToolRegistry:
    """Small, explicit registry of read-only web tools for the Jarvis clients."""

    def __init__(self, web: WebResearchClient | None = None) -> None:
        self.web = web if web is not None else WebResearchClient()

    @staticmethod
    def schemas() -> list[dict]:
        return [
            {
                "name": "web_search",
                "description": "Search public web pages and return titles, URLs, and snippets.",
                "permission": "read_only",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "minLength": 1, "maxLength": 512},
                        "limit": {"type": "integer", "minimum": 1, "maximum": 10},
                    },
                    "required": ["query"],
                    "additionalProperties": False,
                },
            },
            {
                "name": "web_fetch",
                "description": (
                    "Fetch readable text from a public HTTPS page; never executes page content."
                ),
                "permission": "read_only",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "url": {"type": "string", "minLength": 1, "maxLength": _MAX_URL_CHARS},
                    },
                    "required": ["url"],
                    "additionalProperties": False,
                },
            },
        ]

    def invoke(self, name: str, arguments: Mapping[str, object]) -> dict:
        if not isinstance(arguments, Mapping):
            raise WebToolError("Аргументы инструмента должны быть JSON-объектом.")
        if name == "web_search":
            allowed = {"query", "limit"}
            if set(arguments) - allowed or "query" not in arguments:
                raise WebToolError("Неверные аргументы web_search.")
            limit = arguments.get("limit", 5)
            results = self.web.search(arguments["query"], limit=limit)
            return {
                "query": arguments["query"],
                "results": [asdict(result) for result in results],
            }
        if name == "web_fetch":
            if set(arguments) != {"url"}:
                raise WebToolError("Неверные аргументы web_fetch.")
            return asdict(self.web.fetch_page(arguments["url"]))
        raise WebToolError(f"Неизвестный инструмент: {name}")
