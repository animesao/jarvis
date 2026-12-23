from __future__ import annotations

import io
import unittest
from email.message import Message
from urllib.parse import parse_qs, urlsplit
from urllib.request import Request
from unittest.mock import patch

from agent_tools import (
    AgentToolRegistry,
    WebResearchClient,
    WebSearchResult,
    WebToolError,
    _SafeRedirectHandler,
)
from desktop import skills
from webapp.skills_shim import try_skill as web_chat_try_skill


class FakeResponse:
    def __init__(self, body: bytes, content_type: str = "text/html; charset=utf-8",
                 url: str = "https://example.org/page") -> None:
        self._body = io.BytesIO(body)
        self.headers = Message()
        self.headers["Content-Type"] = content_type
        self._url = url
        self.closed = False

    def read(self, limit: int = -1) -> bytes:
        return self._body.read(limit)

    def geturl(self) -> str:
        return self._url

    def close(self) -> None:
        self.closed = True


class FakeOpener:
    def __init__(self, *responses: FakeResponse) -> None:
        self.responses = list(responses)
        self.requests: list[Request] = []
        self.timeouts: list[float] = []

    def open(self, request: Request, timeout: float):
        self.requests.append(request)
        self.timeouts.append(timeout)
        if not self.responses:
            raise AssertionError("unexpected network request")
        return self.responses.pop(0)


class FakeTools:
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict]] = []

    def invoke(self, name: str, arguments: dict) -> dict:
        self.calls.append((name, arguments))
        if name == "web_search":
            return {"query": arguments["query"], "results": [
                {"title": "Test result", "url": "https://example.org/", "snippet": "A snippet."}
            ]}
        if name == "web_fetch":
            return {
                "title": "Test page", "url": arguments["url"],
                "text": "Extracted page text.", "truncated": False,
            }
        raise AssertionError(f"unexpected tool name: {name}")


def public_resolver(_host: str) -> list[str]:
    return ["93.184.216.34"]


class WebResearchTests(unittest.TestCase):
    def test_search_parses_results_and_encodes_query(self) -> None:
        html = b"""
        <div class='result'>
          <h2><a class='result__a' href='https://example.org/a'>Example <b>page</b></a></h2>
          <a class='result__snippet'>Read &amp; learn safely.</a>
        </div>
        <div class='result'>
          <a class='result__a' href='javascript:alert(1)'>Unsafe</a>
        </div>
        <div class='result'>
          <a class='result__a' href='https://example.org/b'>Second result</a>
          <span class='result__snippet'>Another snippet.</span>
        </div>
        """
        response = FakeResponse(html, url=WebResearchClient.SEARCH_ENDPOINT)
        opener = FakeOpener(response)
        client = WebResearchClient(opener=opener, resolver=public_resolver)

        results = client.search("Qwen3 & J.A.R.V.I.S.", limit=5)

        self.assertEqual(len(results), 2)
        self.assertEqual(results[0], WebSearchResult(
            "Example page", "https://example.org/a", "Read & learn safely."))
        self.assertEqual(results[1].url, "https://example.org/b")
        self.assertEqual(parse_qs(urlsplit(opener.requests[0].full_url).query)["q"],
                         ["Qwen3 & J.A.R.V.I.S."])
        self.assertTrue(response.closed)
        self.assertEqual(opener.timeouts, [8.0])

    def test_search_ignores_malformed_result_urls_and_caps_fields(self) -> None:
        long_title = "T" * 400
        long_snippet = "S" * 700
        body = (
            "<a class='result__a' href='https://[broken'>Broken</a>"
            f"<div class='result'><a class='result__a' href='https://example.org/'>"
            f"{long_title}</a><span class='result__snippet'>{long_snippet}</span></div>"
        ).encode()
        client = WebResearchClient(
            opener=FakeOpener(FakeResponse(body, url=WebResearchClient.SEARCH_ENDPOINT)),
            resolver=public_resolver)

        results = client.search("safe query", limit=1)

        self.assertEqual(len(results), 1)
        self.assertEqual(len(results[0].title), 240)
        self.assertEqual(len(results[0].snippet), 500)
        self.assertEqual(results[0].url, "https://example.org/")

    def test_fetch_extracts_text_and_drops_active_content(self) -> None:
        body = b"""<html><head><title>Docs &amp; Guide</title>
        <script>ignore_this_secret()</script></head><body>
        <h1>Reference</h1><p>Hello <b>world</b>.</p>
        <style>.hidden { display:none }</style><p>Second sentence.</p>
        </body></html>"""
        response = FakeResponse(body)
        client = WebResearchClient(
            opener=FakeOpener(response), resolver=public_resolver, max_page_chars=100)

        page = client.fetch_page("https://example.org/page")

        self.assertEqual(page.title, "Docs & Guide")
        self.assertIn("Hello world", page.text)
        self.assertIn("Second sentence", page.text)
        self.assertNotIn("ignore_this_secret", page.text)
        self.assertNotIn("display:none", page.text)
        self.assertFalse(page.truncated)
        self.assertTrue(response.closed)

    def test_fetch_caps_page_title(self) -> None:
        title = "A" * 400
        body = f"<html><head><title>{title}</title></head><body>Body</body></html>".encode()
        client = WebResearchClient(
            opener=FakeOpener(FakeResponse(body)), resolver=public_resolver)
        page = client.fetch_page("https://example.org/page")
        self.assertEqual(page.title, "A" * 300)

    def test_fetch_applies_text_limit(self) -> None:
        response = FakeResponse(b"<html><body>abcdefghijk</body></html>")
        client = WebResearchClient(
            opener=FakeOpener(response), resolver=public_resolver, max_page_chars=5)
        page = client.fetch_page("https://example.org/page")
        self.assertEqual(page.text, "abcde")
        self.assertTrue(page.truncated)

    def test_fetch_rejects_insecure_and_non_public_targets_before_network(self) -> None:
        opener = FakeOpener()
        client = WebResearchClient(opener=opener, resolver=lambda _host: ["10.0.0.4"])
        for url in (
            "http://example.org/",
            "https://localhost/",
            "https://127.0.0.1/",
            "https://example.org/",
            "https://user:pass@example.org/",
        ):
            with self.subTest(url=url), self.assertRaises(WebToolError):
                client.fetch_page(url)
        self.assertEqual(opener.requests, [])

    def test_fetch_rejects_malformed_url_and_mixed_public_private_dns(self) -> None:
        opener = FakeOpener()

        def resolver(_host: str) -> list[str]:
            return ["93.184.216.34", "10.0.0.5"]

        client = WebResearchClient(opener=opener, resolver=resolver)
        for url in (
            "https://[broken/",
            "https://example.org:99999/",
            "https://example.org/path with spaces",
            "https://" + ("a" * 4100) + ".org/",
        ):
            with self.subTest(url=url[:80]), self.assertRaises(WebToolError):
                client.fetch_page(url)
        with self.assertRaises(WebToolError):
            client.fetch_page("https://example.org/")
        self.assertEqual(opener.requests, [])

    def test_redirect_handler_rejects_private_and_insecure_targets(self) -> None:
        client = WebResearchClient(opener=FakeOpener(), resolver=public_resolver)
        handler = _SafeRedirectHandler(client._validate_fetch_url)
        request = Request("https://example.org/start")
        for destination in ("https://127.0.0.1/", "http://example.org/", "https://[::1]/"):
            with self.subTest(destination=destination), self.assertRaises(WebToolError):
                handler.redirect_request(request, None, 302, "Found", {}, destination)

    def test_fetch_rechecks_final_redirect_url_and_closes_response(self) -> None:
        response = FakeResponse(b"<p>internal</p>", url="https://127.0.0.1/private")
        client = WebResearchClient(opener=FakeOpener(response), resolver=public_resolver)
        with self.assertRaises(WebToolError):
            client.fetch_page("https://example.org/start")
        self.assertTrue(response.closed)

    def test_fetch_rejects_non_html_and_oversized_response(self) -> None:
        binary_client = WebResearchClient(
            opener=FakeOpener(FakeResponse(b"data", "application/octet-stream")),
            resolver=public_resolver)
        with self.assertRaises(WebToolError):
            binary_client.fetch_page("https://example.org/file")

        large_response = FakeResponse(b"123456789")
        size_limited = WebResearchClient(
            opener=FakeOpener(large_response), resolver=public_resolver,
            max_response_bytes=8)
        with self.assertRaises(WebToolError):
            size_limited.fetch_page("https://example.org/page")
        self.assertTrue(large_response.closed)

    def test_search_validates_query_and_limit(self) -> None:
        client = WebResearchClient(opener=FakeOpener(), resolver=public_resolver)
        for query, limit in (("", 5), ("x", 0), ("x", 11), ("x", True)):
            with self.subTest(query=query, limit=limit), self.assertRaises(WebToolError):
                client.search(query, limit)

    def test_tool_registry_exposes_only_read_only_web_tools(self) -> None:
        search_html = (
            b"<div class='result'><a class='result__a' "
            b"href='https://example.org'>Example</a></div>"
        )
        client = WebResearchClient(
            opener=FakeOpener(FakeResponse(search_html, url=WebResearchClient.SEARCH_ENDPOINT)),
            resolver=public_resolver)
        tools = AgentToolRegistry(client)
        schemas = tools.schemas()
        self.assertEqual({schema["name"] for schema in schemas}, {"web_search", "web_fetch"})
        self.assertTrue(all(schema["permission"] == "read_only" for schema in schemas))
        result = tools.invoke("web_search", {"query": "test", "limit": 1})
        self.assertEqual(result["results"][0]["url"], "https://example.org")
        with self.assertRaises(WebToolError):
            tools.invoke("web_search", {"query": "test", "unknown": True})
        with self.assertRaises(WebToolError):
            tools.invoke("shell", {})


class SharedSkillTests(unittest.TestCase):
    def test_web_search_skill_uses_registered_tool_and_returns_sources(self) -> None:
        tools = FakeTools()
        answer = skills.try_skill("Поищи в интернете Qwen3 tokenizer", tools=tools)
        self.assertIn("Test result", answer)
        self.assertIn("https://example.org/", answer)
        self.assertEqual(tools.calls[0], ("web_search", {
            "query": "Qwen3 tokenizer", "limit": 3,
        }))

    def test_web_chat_uses_the_same_shared_skill_dispatch(self) -> None:
        tools = FakeTools()
        answer = web_chat_try_skill("search the web for Qwen3 tokenizer", "en", tools=tools)
        self.assertIn("Search results:", answer)
        self.assertIn("https://example.org/", answer)
        self.assertEqual(tools.calls[0][0], "web_search")

    def test_missing_search_query_and_non_string_content_are_safe(self) -> None:
        self.assertIn("Укажите", skills.try_skill("Поищи"))
        self.assertIn("Please specify", skills.try_skill("search the web for", "en"))
        self.assertIsNone(skills.try_skill({"not": "text"}))

    def test_search_empty_and_error_responses_are_handled(self) -> None:
        class EmptySearchTools:
            def invoke(self, name: str, arguments: dict) -> dict:
                return {"results": []}

        class FailingTools:
            def invoke(self, name: str, arguments: dict) -> dict:
                raise WebToolError("network down")

        empty = skills.try_skill("найди несуществующий запрос", tools=EmptySearchTools())
        self.assertEqual(empty, "Ничего не найдено.")
        failed = skills.try_skill("найди запрос", "en", tools=FailingTools())
        self.assertIn("Search failed", failed)

    def test_page_fetch_skill_is_explicitly_not_an_ai_summary(self) -> None:
        tools = FakeTools()
        answer = skills.try_skill("прочитай страницу https://example.org/page", tools=tools)
        self.assertIn("без AI-пересказа", answer)
        self.assertIn("Extracted page text.", answer)
        self.assertEqual(tools.calls[0][0], "web_fetch")
        self.assertEqual(tools.calls[0][1]["url"], "https://example.org/page")

        class TruncatedPageTools:
            def invoke(self, name: str, arguments: dict) -> dict:
                return {
                    "title": "Long page", "url": arguments["url"],
                    "text": "x" * 1400, "truncated": True,
                }

        shortened = skills.try_skill(
            "read https://example.org/page", "en", tools=TruncatedPageTools())
        fetch_line = shortened.split("\n")[1]
        preview = fetch_line.split(": ", 1)[1].removesuffix(" [text truncated]")
        self.assertEqual(preview, "x" * 1200)
        self.assertIn("[text truncated]", fetch_line)

    def test_existing_local_skills_and_site_allowlist(self) -> None:
        self.assertTrue(skills.try_skill("который час").startswith("Сейчас "))
        self.assertTrue(skills.try_skill("какая сегодня дата").startswith("Сегодня "))
        self.assertTrue(skills.try_skill("what time is it", "en").startswith("It's "))
        self.assertTrue(skills.try_skill("what's the date", "en").startswith("Today is "))
        with patch("desktop.skills._weather", return_value="Тестовая погода") as weather:
            self.assertEqual(skills.try_skill("какая погода"), "Тестовая погода")
            weather.assert_called_once_with("ru", None)
        with patch("desktop.skills._weather", return_value="Test weather") as weather:
            self.assertEqual(skills.try_skill("what is the weather", "en"), "Test weather")
            weather.assert_called_once_with("en", None)

        with patch("desktop.skills.webbrowser.open") as open_browser:
            answer = skills.try_skill("открой github")
            self.assertIn("github.com", answer)
            open_browser.assert_called_once_with("https://github.com")
            open_browser.reset_mock()
            self.assertIsNone(skills.try_skill("открой unknown.example"))
            open_browser.assert_not_called()

        self.assertIsNone(skills.try_skill("объясни устройство трансформера"))


if __name__ == "__main__":
    unittest.main()
