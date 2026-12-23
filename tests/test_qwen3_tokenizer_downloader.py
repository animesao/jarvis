from __future__ import annotations

import hashlib
import io
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import patch

from tools import download_qwen3_tokenizer as downloader


class FakeResponse:
    def __init__(self, data: bytes, content_length: str | None = None) -> None:
        self._stream = io.BytesIO(data)
        self.headers = {}
        if content_length is not None:
            self.headers["Content-Length"] = content_length
        self.closed = False

    def __enter__(self) -> FakeResponse:
        return self

    def __exit__(self, *_args) -> None:
        self.closed = True

    def read(self, size: int = -1) -> bytes:
        return self._stream.read(size)


class Qwen3TokenizerDownloaderTests(unittest.TestCase):
    def test_download_one_retries_transient_network_errors(self) -> None:
        import urllib.error

        data = b"retry me"
        digest = hashlib.sha256(data).hexdigest()
        with tempfile.TemporaryDirectory() as directory:
            attempts = []

            def flaky_urlopen(*_args, **_kwargs):
                attempts.append(1)
                if len(attempts) < 3:
                    raise urllib.error.URLError("transient failure")
                return FakeResponse(data)

            with (
                patch.object(downloader.urllib.request, "urlopen", side_effect=flaky_urlopen),
                patch.object(downloader.time, "sleep") as sleep,
            ):
                downloader.download_one(Path(directory), "tiny.json", len(data), digest, False)
            self.assertEqual(len(attempts), 3)
            self.assertEqual(sleep.call_count, 2)
            self.assertEqual((Path(directory) / "tiny.json").read_bytes(), data)

    def test_download_one_does_not_retry_hash_mismatch(self) -> None:
        data = b"wrong bytes"
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(
                downloader.urllib.request, "urlopen", return_value=FakeResponse(data)
            ) as open_url:
                with self.assertRaises(ValueError):
                    downloader.download_one(Path(directory), "tiny.json", len(data), "f" * 64, False)
            self.assertEqual(open_url.call_count, 1)

    def test_verify_file_accepts_expected_bytes_and_rejects_size_or_hash_mismatch(self) -> None:
        data = b"pinned test bytes"
        digest = hashlib.sha256(data).hexdigest()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "asset"
            path.write_bytes(data)
            downloader.verify_file(path, len(data), digest)
            with self.assertRaisesRegex(ValueError, "expected"):
                downloader.verify_file(path, len(data) + 1, digest)
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                downloader.verify_file(path, len(data), "0" * 64)

    def test_download_one_checks_and_atomically_installs_pinned_content(self) -> None:
        data = b"new verified asset"
        digest = hashlib.sha256(data).hexdigest()
        response = FakeResponse(data, str(len(data)))
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "tiny.json"
            with patch.object(downloader.urllib.request, "urlopen", return_value=response) as open_url:
                downloader.download_one(Path(directory), "tiny.json", len(data), digest, False)
            self.assertEqual(target.read_bytes(), data)
            self.assertFalse(target.with_name("tiny.json.part").exists())
            self.assertTrue(response.closed)
            request = open_url.call_args.args[0]
            self.assertIn(downloader.REVISION, request.full_url)

    def test_download_failure_removes_partial_file_and_does_not_install(self) -> None:
        data = b"corrupt asset"
        response = FakeResponse(data, str(len(data)))
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "tiny.json"
            with patch.object(downloader.urllib.request, "urlopen", return_value=response):
                with self.assertRaisesRegex(ValueError, "downloaded .* SHA-256"):
                    downloader.download_one(Path(directory), "tiny.json", len(data), "f" * 64, False)
            self.assertFalse(target.exists())
            self.assertFalse(target.with_name("tiny.json.part").exists())
            self.assertTrue(response.closed)

    def test_existing_file_is_verified_without_network_unless_force_is_requested(self) -> None:
        original = b"old valid copy"
        replacement = b"forced replacement"
        original_hash = hashlib.sha256(original).hexdigest()
        replacement_hash = hashlib.sha256(replacement).hexdigest()
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "asset.json"
            target.write_bytes(original)
            with patch.object(downloader.urllib.request, "urlopen") as open_url:
                downloader.download_one(Path(directory), target.name, len(original), original_hash, False)
                open_url.assert_not_called()

            response = FakeResponse(replacement, str(len(replacement)))
            with patch.object(downloader.urllib.request, "urlopen", return_value=response):
                downloader.download_one(
                    Path(directory), target.name, len(replacement), replacement_hash, True
                )
            self.assertEqual(target.read_bytes(), replacement)

    def test_cli_rejects_unpinned_revisions_before_network_access(self) -> None:
        with patch.object(downloader.sys, "argv", ["download", "--revision", "main"]):
            with patch.object(downloader.urllib.request, "urlopen") as open_url:
                with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as raised:
                    downloader.main()
            self.assertEqual(raised.exception.code, 2)
            open_url.assert_not_called()

    def test_verify_only_missing_asset_returns_error_without_network(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(
                downloader.sys, "argv", ["download", "--verify-only", "--output-dir", directory]
            ):
                with patch.object(downloader.urllib.request, "urlopen") as open_url:
                    with redirect_stderr(io.StringIO()):
                        status = downloader.main()
            self.assertEqual(status, 1)
            open_url.assert_not_called()


if __name__ == "__main__":
    unittest.main()
