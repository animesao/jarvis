from __future__ import annotations

import unittest

import webapp.server as web_server


class WebServerBindingTests(unittest.TestCase):
    def test_defaults_to_loopback_and_port_8000(self) -> None:
        self.assertEqual(web_server.resolve_host(["server.py"], {}), "127.0.0.1")
        self.assertEqual(web_server.resolve_port(["server.py"], {}), 8000)

    def test_positional_arguments_win_over_environment(self) -> None:
        self.assertEqual(
            web_server.resolve_host(
                ["server.py", "9000", "0.0.0.0"], {"JARVIS_WEB_HOST": "127.0.0.1"}
            ),
            "0.0.0.0",
        )
        self.assertEqual(
            web_server.resolve_port(["server.py", "9000"], {"PORT": "7000"}), 9000
        )

    def test_environment_is_used_without_arguments(self) -> None:
        self.assertEqual(
            web_server.resolve_host(["server.py"], {"JARVIS_WEB_HOST": "192.168.1.10"}),
            "192.168.1.10",
        )
        self.assertEqual(web_server.resolve_port(["server.py"], {"PORT": "7000"}), 7000)

    def test_unparsable_environment_values_fall_back_to_defaults(self) -> None:
        self.assertEqual(web_server.resolve_port(["server.py"], {"PORT": "abc"}), 8000)
        self.assertEqual(web_server.resolve_host(["server.py"], {"JARVIS_WEB_HOST": " "}), "127.0.0.1")

    def test_invalid_port_and_host_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            web_server.resolve_port(["server.py", "0"])
        with self.assertRaises(ValueError):
            web_server.resolve_port(["server.py", "65536"])
        with self.assertRaises(ValueError):
            web_server.resolve_host(["server.py", "8000", "bad host"])

    def test_loopback_detection(self) -> None:
        for host in ("127.0.0.1", "127.0.0.2", "::1", "localhost", "foo.localhost"):
            self.assertTrue(web_server.is_loopback_host(host), host)
        for host in ("0.0.0.0", "192.168.1.10", "example.com", "::"):
            self.assertFalse(web_server.is_loopback_host(host), host)

    def test_module_constants_use_loopback_default(self) -> None:
        self.assertEqual(web_server.DEFAULT_HOST, "127.0.0.1")
        self.assertEqual(web_server.DEFAULT_PORT, 8000)


if __name__ == "__main__":
    unittest.main()
