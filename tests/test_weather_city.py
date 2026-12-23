from __future__ import annotations

import json
import unittest
from contextlib import contextmanager
from unittest.mock import patch

import urllib.request

import desktop.skills as skills


def _payload(area: str) -> bytes:
    return json.dumps({
        "current_condition": [{
            "temp_C": "12", "FeelsLikeC": "10",
            "weatherDesc": [{"value": "Partly cloudy"}],
            "windspeedKmph": "7",
        }],
        "nearest_area": [{"areaName": [{"value": area}]}],
    }).encode("utf-8")


class WeatherCityTests(unittest.TestCase):
    def _run(self, city):
        captured = {}

        @contextmanager
        def fake_urlopen(request, timeout=None):
            captured["url"] = request.full_url
            yield type("Resp", (), {"read": lambda self, n=-1: _payload("Moscow")})()

        with patch.object(urllib.request, "urlopen", fake_urlopen):
            answer = skills._weather("ru", city=city)
        return captured["url"], answer

    def test_city_is_quoted_in_url(self) -> None:
        url, answer = self._run("Москва")
        self.assertIn("wttr.in/%D0%9C%D0%BE%D1%81%D0%BA%D0%B2%D0%B0?format=j1", url)
        self.assertIn("Moscow", answer or "")
        self.assertIn("12", answer or "")

    def test_no_city_uses_ip_location(self) -> None:
        url, _answer = self._run(None)
        self.assertEqual(url, "https://wttr.in/?format=j1")

    def test_try_skill_extracts_city(self) -> None:
        with patch.object(skills, "_weather", return_value="погода") as weather:
            answer = skills.try_skill("погода в Москве", "ru")
        self.assertEqual(answer, "погода")
        self.assertEqual(weather.call_args[0][1], "Москве")

    def test_try_skill_english_city(self) -> None:
        with patch.object(skills, "_weather", return_value="weather") as weather:
            skills.try_skill("weather in Berlin", "en")
        self.assertEqual(weather.call_args[0][1], "Berlin")


if __name__ == "__main__":
    unittest.main()
