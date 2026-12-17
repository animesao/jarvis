from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.request import Request

from tools import capture_qwen3_upstream_provenance as capture
from tools import qwen3_provenance as provenance

TEST_BYTES = {
    "config.json": b"{}",
    "model.safetensors": b"checkpoint fixture bytes",
    "merges.txt": b"merge fixture",
    "tokenizer.json": b"tokenizer fixture",
    "tokenizer_config.json": b"tokenizer config fixture",
    "vocab.json": b"vocabulary fixture",
}


def _git_blob_sha1(data: bytes) -> str:
    digest = hashlib.sha1(usedforsecurity=False)
    digest.update(f"blob {len(data)}\0".encode("ascii"))
    digest.update(data)
    return digest.hexdigest()


def _metadata_fixture() -> dict[str, object]:
    siblings: list[dict[str, object]] = []
    for name in provenance.REQUIRED_FILES:
        content = TEST_BYTES[name]
        entry: dict[str, object] = {
            "rfilename": name,
            "size": len(content),
            "blobId": _git_blob_sha1(content),
        }
        if name == "model.safetensors":
            pointer = b"test-only-lfs-pointer"
            entry["lfs"] = {
                "oid": "sha256:" + hashlib.sha256(content).hexdigest(),
                "size": len(content),
                "pointerSize": len(pointer),
            }
            entry["blobId"] = _git_blob_sha1(pointer)
            entry["xetHash"] = provenance.EXPECTED_XET_IDENTIFIERS["model.safetensors"]
        siblings.append(entry)
    return {
        "id": provenance.REPOSITORY_ID,
        "sha": provenance.PINNED_REVISION,
        "tree": {"sha": "d" * 40},
        "siblings": siblings,
    }


class Qwen3ProvenanceParserTests(unittest.TestCase):
    def test_strict_json_requires_utf8_and_rejects_duplicate_keys_recursively(self) -> None:
        self.assertEqual(provenance.strict_json_loads(b'{"outer":{"value":1}}'), {"outer": {"value": 1}})
        with self.assertRaisesRegex(provenance.ProvenanceError, "duplicate JSON key"):
            provenance.strict_json_loads(b'{"outer":{"value":1,"value":2}}')
        with self.assertRaisesRegex(provenance.ProvenanceError, "strict UTF-8 JSON"):
            provenance.strict_json_loads(b'{"value":"\xff"}')
        with self.assertRaisesRegex(provenance.ProvenanceError, "numeric constant"):
            provenance.strict_json_loads(b'{"value":NaN}')
        with self.assertRaisesRegex(provenance.ProvenanceError, "non-finite number"):
            provenance.strict_json_loads(b'{"value":1e9999}')

    def test_pinned_metadata_preserves_distinct_git_lfs_xet_and_local_identities(self) -> None:
        parsed = provenance.parse_revision_metadata(_metadata_fixture())
        self.assertEqual(parsed["repository_id"], provenance.REPOSITORY_ID)
        self.assertEqual(parsed["requested_revision"], provenance.PINNED_REVISION)
        self.assertEqual(parsed["resolved_commit_sha"], provenance.PINNED_REVISION)
        self.assertEqual(parsed["git_tree_sha"], "d" * 40)
        self.assertEqual(parsed["required_files"], list(provenance.REQUIRED_FILES))
        self.assertEqual(tuple(row["repo_path"] for row in parsed["files"]), provenance.REQUIRED_FILES)

        model = parsed["files"][1]
        expected_payload_sha = hashlib.sha256(TEST_BYTES["model.safetensors"]).hexdigest()
        self.assertEqual(model["upstream_git_blob_sha1"], _git_blob_sha1(b"test-only-lfs-pointer"))
        self.assertEqual(model["upstream_lfs_oid"], f"sha256:{expected_payload_sha}")
        self.assertEqual(model["upstream_lfs_sha256"], expected_payload_sha)
        self.assertEqual(model["upstream_content_sha256"], expected_payload_sha)
        self.assertEqual(
            model["upstream_xet_identifier"],
            provenance.EXPECTED_XET_IDENTIFIERS["model.safetensors"],
        )
        self.assertEqual(model["storage_kind"], "lfs+xet")
        self.assertEqual(model["content_identity_method"], "upstream_lfs_sha256")

        config = parsed["files"][0]
        self.assertEqual(config["upstream_git_blob_sha1"], _git_blob_sha1(TEST_BYTES["config.json"]))
        self.assertIsNone(config["upstream_lfs_sha256"])
        self.assertIsNone(config["upstream_xet_identifier"])
        self.assertEqual(config["content_identity_method"], "upstream_git_blob_sha1")

    def test_top_level_sha256_oid_is_not_misclassified_as_a_git_blob(self) -> None:
        payload = _metadata_fixture()
        sibling = payload["siblings"][2]  # merges.txt
        sibling.pop("blobId")
        sibling["oid"] = hashlib.sha256(TEST_BYTES["merges.txt"]).hexdigest()
        parsed = provenance.parse_revision_metadata(payload)
        row = parsed["files"][2]
        self.assertIsNone(row["upstream_git_blob_sha1"])
        self.assertEqual(row["upstream_content_sha256"], hashlib.sha256(TEST_BYTES["merges.txt"]).hexdigest())
        self.assertEqual(row["content_identity_method"], "upstream_content_sha256")

    def test_revision_repository_and_required_entries_are_fail_closed(self) -> None:
        for mutation, pattern in (
            ({"id": "other/repository"}, "repository identity"),
            ({"sha": "a" * 40}, "pinned revision"),
        ):
            payload = _metadata_fixture()
            payload.update(mutation)
            with self.subTest(mutation=mutation), self.assertRaisesRegex(provenance.ProvenanceError, pattern):
                provenance.parse_revision_metadata(payload)

        payload = _metadata_fixture()
        payload["siblings"] = payload["siblings"][:-1]
        with self.assertRaisesRegex(provenance.ProvenanceError, "missing required files"):
            provenance.parse_revision_metadata(payload)

    def test_all_sibling_paths_are_canonical_unique_and_safe(self) -> None:
        for unsafe in ("../model.safetensors", "/config.json", "folder\\file", "bad\x01name"):
            payload = _metadata_fixture()
            payload["siblings"].append({"rfilename": unsafe, "size": 1, "blobId": "a" * 40})
            with self.subTest(path=unsafe), self.assertRaises(provenance.ProvenanceError):
                provenance.parse_revision_metadata(payload)

        payload = _metadata_fixture()
        payload["siblings"].append(dict(payload["siblings"][0]))
        with self.assertRaisesRegex(provenance.ProvenanceError, "duplicate path"):
            provenance.parse_revision_metadata(payload)

    def test_malformed_sizes_hashes_xet_ids_and_conflicting_tree_are_rejected(self) -> None:
        cases = []
        payload = _metadata_fixture()
        payload["tree"] = {"sha": "not-a-git-tree"}
        cases.append((payload, "Git tree identity"))

        payload = _metadata_fixture()
        payload["siblings"][0]["size"] = True
        cases.append((payload, "invalid size"))

        payload = _metadata_fixture()
        payload["siblings"][1]["xetHash"] = "not-an-xet-id"
        cases.append((payload, "Xet identifier"))

        payload = _metadata_fixture()
        payload["siblings"][1]["lfs"]["oid"] = "sha256:bad"
        cases.append((payload, "LFS oid metadata is malformed"))

        for payload, pattern in cases:
            with self.subTest(pattern=pattern), self.assertRaisesRegex(provenance.ProvenanceError, pattern):
                provenance.parse_revision_metadata(payload)

    def test_storage_pointer_requires_payload_sha256_and_sizes_must_agree(self) -> None:
        payload = _metadata_fixture()
        payload["siblings"][1]["lfs"].pop("oid")
        with self.assertRaisesRegex(provenance.ProvenanceError, "lacks a payload SHA-256"):
            provenance.parse_revision_metadata(payload)

        payload = _metadata_fixture()
        payload["siblings"][1]["lfs"]["size"] += 1
        with self.assertRaisesRegex(provenance.ProvenanceError, "conflicting sizes"):
            provenance.parse_revision_metadata(payload)

    def test_metadata_privacy_validator_rejects_secrets_and_any_url_query(self) -> None:
        provenance.validate_raw_metadata_is_public({"id": "Qwen/Qwen3-0.6B", "url": "https://huggingface.co/Qwen/Qwen3-0.6B"})
        provenance.validate_raw_metadata_is_public(
            {
                "config": {"bos_token": "<|begin_of_text|>", "eos_token": "<|im_end|>"},
                "tokenizer_config": {"unk_token": None, "pad_token": "<|pad|>"},
            }
        )
        for unsafe in (
            {"Authorization": "Bearer examplecredential"},
            {"nested": {"hf_token": "not-to-be-recorded"}},
            {"nested": {"private_token": "not-to-be-recorded"}},
            {"X-Amz-Signature": "not-to-be-recorded"},
            {"accessKey": "not-to-be-recorded"},
            {"api-key": "not-to-be-recorded"},
            {"notes": "hf_ABCDEFGHIJKLMNOPQRSTUVWXYZ1234567890"},
            {"notes": "token=not-to-be-recorded"},
            {"download": "https://cdn.example/model?X-Amz-Signature=hidden"},
            {"download": "https://cdn.example/model?version=1"},
            {"download": "HTTPS://CDN.EXAMPLE/model?X-Amz-Signature=hidden"},
            {"download": "HTTPS://user:password@cdn.example/model"},
            {"download": "https://user:password@cdn.example/model"},
        ):
            with self.subTest(unsafe=unsafe), self.assertRaises(provenance.ProvenanceError):
                provenance.validate_raw_metadata_is_public(unsafe)

    def test_existing_six_file_allowlist_and_lock_expectations_are_read_only(self) -> None:
        repository_root = Path(__file__).resolve().parents[1]
        lock_path = repository_root / "neural_runtime" / "qwen3_checkpoint_artifacts.json"
        tokenizer_path = repository_root / "tools" / "download_qwen3_tokenizer.py"
        lock_before = lock_path.read_bytes()
        tokenizer_before = tokenizer_path.read_bytes()

        expectations = provenance.load_locked_expectations(repository_root)
        self.assertEqual(
            set(expectations), set(provenance.REQUIRED_FILES) - {"config.json"}
        )
        self.assertNotIn("config.json", expectations)
        self.assertEqual(
            expectations["model.safetensors"],
            {
                "size_bytes": 1_503_300_328,
                "sha256": "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b",
            },
        )
        self.assertEqual(tuple(provenance.REQUIRED_FILES), (
            "config.json",
            "model.safetensors",
            "merges.txt",
            "tokenizer.json",
            "tokenizer_config.json",
            "vocab.json",
        ))
        self.assertEqual(lock_path.read_bytes(), lock_before)
        self.assertEqual(tokenizer_path.read_bytes(), tokenizer_before)

    def test_metadata_lock_comparison_does_not_invent_absent_hashes(self) -> None:
        parsed = provenance.parse_revision_metadata(_metadata_fixture())
        expectations = {
            "model.safetensors": {
                "size_bytes": len(TEST_BYTES["model.safetensors"]),
                "sha256": hashlib.sha256(TEST_BYTES["model.safetensors"]).hexdigest(),
            }
        }
        compared = provenance.compare_metadata_with_lock(parsed, expectations)
        self.assertTrue(compared["model.safetensors"]["expected_size_match"])
        self.assertTrue(compared["model.safetensors"]["expected_sha256_match"])
        self.assertIsNone(compared["config.json"]["expected_size_match"])

        expectations["model.safetensors"]["sha256"] = "0" * 64
        with self.assertRaisesRegex(provenance.ProvenanceError, "disagrees with the existing lock"):
            provenance.compare_metadata_with_lock(parsed, expectations)

    def test_local_identity_recomputes_sha256_and_git_blob_independently(self) -> None:
        parsed = provenance.parse_revision_metadata(_metadata_fixture())
        by_name = {row["repo_path"]: row for row in parsed["files"]}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config_path = root / "config.json"
            config_path.write_bytes(TEST_BYTES["config.json"])
            config_result = provenance.verify_local_file_identity(config_path, by_name["config.json"], None)
            self.assertEqual(config_result["actual_sha256"], hashlib.sha256(TEST_BYTES["config.json"]).hexdigest())
            self.assertEqual(config_result["actual_git_blob_sha1"], _git_blob_sha1(TEST_BYTES["config.json"]))
            self.assertTrue(config_result["content_identity_match"])
            self.assertEqual(config_result["git_blob_comparison"], "match")

            weight_path = root / "model.safetensors"
            weight_path.write_bytes(TEST_BYTES["model.safetensors"])
            expected_weight = {
                "size_bytes": len(TEST_BYTES["model.safetensors"]),
                "sha256": hashlib.sha256(TEST_BYTES["model.safetensors"]).hexdigest(),
            }
            weight_result = provenance.verify_local_file_identity(
                weight_path, by_name["model.safetensors"], expected_weight
            )
            self.assertEqual(weight_result["actual_sha256"], by_name["model.safetensors"]["upstream_lfs_sha256"])
            self.assertEqual(
                weight_result["upstream_xet_identifier"],
                provenance.EXPECTED_XET_IDENTIFIERS["model.safetensors"],
            )
            self.assertEqual(weight_result["git_blob_comparison"], "not_compared_lfs_pointer_identity")
            self.assertTrue(weight_result["expected_lock_sha256_match"])

    def test_local_identity_mismatch_wrong_size_symlink_and_lock_mismatch_fail(self) -> None:
        parsed = provenance.parse_revision_metadata(_metadata_fixture())
        by_name = {row["repo_path"]: row for row in parsed["files"]}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "config.json"
            path.write_bytes(b"not the expected config")
            with self.assertRaisesRegex(provenance.ProvenanceError, "wrong size"):
                provenance.verify_local_file_identity(path, by_name["config.json"], None)

            path.write_bytes(TEST_BYTES["config.json"])
            wrong_blob = dict(by_name["config.json"])
            wrong_blob["upstream_git_blob_sha1"] = _git_blob_sha1(b"[]")
            with self.assertRaisesRegex(provenance.ProvenanceError, "differs from canonical Git blob"):
                provenance.verify_local_file_identity(path, wrong_blob, None)

            wrong_lock = {"size_bytes": len(TEST_BYTES["config.json"]), "sha256": "0" * 64}
            with self.assertRaisesRegex(provenance.ProvenanceError, "existing lock expectation"):
                provenance.verify_local_file_identity(path, by_name["config.json"], wrong_lock)

            link = root / "link.json"
            try:
                link.symlink_to(path)
            except (OSError, NotImplementedError):
                self.skipTest("symlink creation is not available on this platform")
            with self.assertRaisesRegex(provenance.ProvenanceError, "non-symlink"):
                provenance.file_sha256_and_git_blob(link, expected_size=len(TEST_BYTES["config.json"]))

    def test_bounded_safetensors_inventory_and_memory_estimate_are_metadata_only(self) -> None:
        header = json.dumps(
            {"weight": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}},
            separators=(",", ":"),
        ).encode("utf-8")
        header += b" " * ((8 - len(header) % 8) % 8)
        payload = struct.pack("<f", 0.25)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "tiny.safetensors"
            path.write_bytes(struct.pack("<Q", len(header)) + header + payload)
            inventory = provenance.read_safetensors_inventory(path)
            self.assertEqual(inventory["tensor_count"], 1)
            self.assertEqual(inventory["tensor_payload_bytes"], 4)
            self.assertTrue(inventory["all_dtypes_supported_by_native"])
            config = {
                "hidden_size": 2,
                "intermediate_size": 4,
                "num_hidden_layers": 1,
                "num_attention_heads": 2,
                "num_key_value_heads": 1,
                "head_dim": 1,
                "vocab_size": 8,
                "tie_word_embeddings": False,
            }
            runner = {
                "effective_memory_limit_bytes": 1 << 30,
                "effective_memory_used_bytes": 1 << 28,
                "effective_memory_available_bytes": 3 << 29,
            }
            estimate = provenance.calculate_short_prompt_memory(
                config, inventory, checkpoint_file_size=path.stat().st_size, runner=runner
            )
            self.assertTrue(estimate["conservative_full_load_fits_reserve"])
            self.assertFalse(estimate["full_weight_materialization_attempted"])
            self.assertEqual(estimate["load_decision"], "not_attempted_stage_scope")

            constrained_runner = dict(runner)
            constrained_runner["effective_memory_available_bytes"] = 256 * (1 << 20)
            constrained = provenance.calculate_short_prompt_memory(
                config,
                inventory,
                checkpoint_file_size=path.stat().st_size,
                runner=constrained_runner,
            )
            self.assertFalse(constrained["conservative_full_load_fits_reserve"])
            self.assertEqual(
                constrained["load_decision"],
                "not_attempted_25_percent_reserve_would_not_remain",
            )
            self.assertFalse(constrained["full_weight_materialization_attempted"])


class Qwen3ProvenanceCaptureSafetyTests(unittest.TestCase):
    class _FakeResponse:
        def __init__(self, data: bytes, headers: dict[str, str], final_url: str) -> None:
            self._data = data
            self._offset = 0
            self.headers = headers
            self._final_url = final_url

        def __enter__(self) -> Qwen3ProvenanceCaptureSafetyTests._FakeResponse:
            return self

        def __exit__(self, *_args: object) -> None:
            return None

        def getcode(self) -> int:
            return 200

        def geturl(self) -> str:
            return self._final_url

        def read(self, size: int = -1) -> bytes:
            if self._offset >= len(self._data):
                return b""
            end = len(self._data) if size < 0 else self._offset + size
            chunk = self._data[self._offset:end]
            self._offset += len(chunk)
            return chunk

    class _FakeOpener:
        def __init__(self, response: Qwen3ProvenanceCaptureSafetyTests._FakeResponse) -> None:
            self.response = response
            self.requests: list[tuple[Request, int]] = []

        def open(self, request: Request, timeout: int) -> Qwen3ProvenanceCaptureSafetyTests._FakeResponse:
            self.requests.append((request, timeout))
            return self.response

    def test_metadata_request_is_single_bounded_public_get_without_auth(self) -> None:
        body = json.dumps(_metadata_fixture()).encode("utf-8")
        response = self._FakeResponse(
            body,
            {
                "content-length": str(len(body)),
                "content-type": "application/json; charset=utf-8",
                "date": "Thu, 01 Jan 2026 00:00:00 GMT",
            },
            "https://huggingface.co/api/models/Qwen/Qwen3-0.6B/revision/"
            "c1899de289a04d12100db370d81485cdf75e47ca?blobs=true",
        )
        opener = self._FakeOpener(response)
        redirects = capture.HTTPSOnlyRedirectHandler()
        with patch.object(capture, "_new_opener", return_value=(opener, redirects)):
            received, summary, redirect_count = capture._fetch_canonical_metadata()
        self.assertEqual(received, body)
        self.assertEqual(summary["status_code"], 200)
        self.assertEqual(redirect_count, 0)
        self.assertEqual(len(opener.requests), 1)
        request, timeout = opener.requests[0]
        self.assertIn("?blobs=true", request.full_url)
        self.assertEqual(request.get_method(), "GET")
        self.assertIsNone(request.get_header("Authorization"))
        self.assertLessEqual(timeout, 60)

    def test_download_is_tokenless_identity_checked_once_and_removes_bad_checkpoint_bytes(self) -> None:
        parsed = provenance.parse_revision_metadata(_metadata_fixture())
        upstream = parsed["files"][1]
        good_response = self._FakeResponse(
            TEST_BYTES["model.safetensors"],
            {"content-length": str(len(TEST_BYTES["model.safetensors"]))},
            "https://cdn.example/model.safetensors",
        )
        opener = self._FakeOpener(good_response)
        redirects = capture.HTTPSOnlyRedirectHandler()
        with tempfile.TemporaryDirectory() as directory:
            scratch = Path(directory)
            attempts: list[bool] = []
            with patch.object(capture, "_new_opener", return_value=(opener, redirects)):
                local, _response_summary = capture._download_one(
                    scratch,
                    "model.safetensors",
                    upstream,
                    20 * (1 << 30),
                    on_request_attempt=lambda: attempts.append(True),
                )
            destination = scratch / "checkpoint" / "model.safetensors"
            self.assertEqual(destination.read_bytes(), TEST_BYTES["model.safetensors"])
            self.assertEqual(local["actual_sha256"], upstream["upstream_lfs_sha256"])
            self.assertEqual(attempts, [True])
            self.assertEqual(len(opener.requests), 1)
            request, _timeout = opener.requests[0]
            self.assertEqual(request.get_method(), "GET")
            self.assertIsNone(request.get_header("Authorization"))
            self.assertEqual(request.full_url, capture._asset_url("model.safetensors"))

        bad_response = self._FakeResponse(
            b"x" * len(TEST_BYTES["model.safetensors"]),
            {"content-length": str(len(TEST_BYTES["model.safetensors"]))},
            "https://cdn.example/model.safetensors",
        )
        bad_opener = self._FakeOpener(bad_response)
        with tempfile.TemporaryDirectory() as directory:
            scratch = Path(directory)
            attempts = []
            with (
                patch.object(capture, "_new_opener", return_value=(bad_opener, redirects)),
                self.assertRaisesRegex(capture.CaptureError, "canonical payload SHA-256"),
            ):
                capture._download_one(
                    scratch,
                    "model.safetensors",
                    upstream,
                    20 * (1 << 30),
                    on_request_attempt=lambda: attempts.append(True),
                )
            destination = scratch / "checkpoint" / "model.safetensors"
            self.assertFalse(destination.exists())
            self.assertFalse(destination.with_name(destination.name + ".part").exists())
            self.assertEqual(attempts, [True])
            self.assertEqual(len(bad_opener.requests), 1)

        with tempfile.TemporaryDirectory() as directory:
            scratch = Path(directory)
            attempts = []
            with self.assertRaisesRegex(capture.CaptureError, "free disk space"):
                capture._download_one(
                    scratch,
                    "model.safetensors",
                    upstream,
                    0,
                    on_request_attempt=lambda: attempts.append(True),
                )
            self.assertEqual(attempts, [])

    def test_evidence_package_writes_only_sanitized_json_and_markdown_files(self) -> None:
        evidence = capture._new_evidence()
        with tempfile.TemporaryDirectory() as directory:
            evidence_dir = Path(directory)
            capture._persist_evidence(evidence, evidence_dir)
            self.assertEqual(
                {path.name for path in evidence_dir.iterdir()},
                {"qwen3-provenance-evidence.json", "qwen3-provenance-evidence.md"},
            )
            package = json.loads((evidence_dir / "qwen3-provenance-evidence.json").read_text(encoding="utf-8"))
            self.assertFalse(package["evidence_package"]["payload_bytes_included"])
            self.assertTrue(package["evidence_package"]["artifact_contains_only_json_and_markdown"])
            markdown = (evidence_dir / "qwen3-provenance-evidence.md").read_text(encoding="utf-8")
            self.assertNotIn("token=", markdown)
            self.assertNotIn(TEST_BYTES["model.safetensors"].decode("ascii"), markdown)

    def test_runner_interruption_is_recordable_without_untrusted_signal_details(self) -> None:
        with self.assertRaises(capture.CaptureError) as raised:
            capture._runner_interruption_handler(capture.signal.SIGTERM, None)
        self.assertEqual(raised.exception.category, "runner_interruption")
        self.assertEqual(str(raised.exception), "capture interrupted by the hosted runner")

    def test_metadata_validation_failures_map_to_safe_reason_codes(self) -> None:
        cases = (
            ("raw Hub metadata contains a sensitive model_token_key at $.config", "metadata_model_token_field_rejected"),
            ("canonical Hub metadata contains a duplicate JSON key", "metadata_duplicate_json_key"),
            ("Hub metadata commit SHA does not equal the pinned revision", "metadata_pinned_revision_mismatch"),
            ("Pinned revision is missing required files: vocab.json", "metadata_required_files_missing"),
            ("unrecognized metadata failure with https://example.invalid/?token=secret", "metadata_contract_rejected"),
        )
        for message, expected in cases:
            with self.subTest(expected=expected):
                error = provenance.ProvenanceError(message)
                self.assertEqual(
                    capture._metadata_validation_failure_category(error, "pinned_revision_contract"),
                    expected,
                )

    def test_capture_summary_logs_safe_classification_without_diagnostic_text(self) -> None:
        evidence = capture._new_evidence()
        evidence["stage"] = "failed_canonical_metadata_request"
        evidence["metadata"]["validation_substage"] = "raw_metadata_privacy"
        evidence["acquisition"]["status"] = "blocked_github_runner_egress"
        evidence["diagnostics"].append(
            {
                "stage": "canonical_metadata_request",
                "category": "tls_verification_failure",
                "message": "https://cdn.example/payload?token=do-not-log",
            }
        )
        output = io.StringIO()
        with contextlib.redirect_stderr(output):
            capture._report_evidence_status(evidence)
        self.assertIn("blocked_github_runner_egress", output.getvalue())
        self.assertIn("metadata_substage=raw_metadata_privacy", output.getvalue())
        self.assertIn("tls_verification_failure", output.getvalue())
        self.assertNotIn("https://", output.getvalue())
        self.assertNotIn("do-not-log", output.getvalue())

    def test_redirect_handler_rejects_downgrade_and_accepts_https_without_auth(self) -> None:
        handler = capture.HTTPSOnlyRedirectHandler()
        request = Request("https://huggingface.co/api/models/example")
        with self.assertRaisesRegex(capture.CaptureError, "not a credential-free HTTPS"):
            handler.redirect_request(request, None, 302, "Found", {}, "http://cdn.example/payload")
        redirected = handler.redirect_request(
            request, None, 302, "Found", {}, "https://cdn.example/payload?signature=not-logged"
        )
        self.assertEqual(redirected.full_url, "https://cdn.example/payload?signature=not-logged")
        self.assertEqual(handler.redirect_count, 1)
        self.assertNotIn("Authorization", {key.title() for key in redirected.headers})

    def test_only_safe_response_headers_are_preserved(self) -> None:
        headers = {
            "content-length": "123",
            "content-type": "application/json; charset=utf-8",
            "etag": '"abcd"',
            "x-request-id": "request-id-123",
            "location": "https://cdn.example/file?X-Amz-Signature=secret",
            "set-cookie": "session=secret",
            "x-linked-etag": "https://cdn.example/?token=secret",
        }
        safe = capture._safe_response_headers(headers)
        self.assertEqual(safe["content-length"], "123")
        self.assertEqual(safe["content-type"], "application/json; charset=utf-8")
        self.assertNotIn("location", safe)
        self.assertNotIn("set-cookie", safe)
        self.assertNotIn("x-linked-etag", safe)

    def test_bounded_response_reader_checks_length_and_size_without_network(self) -> None:
        class FakeResponse:
            def __init__(self, data: bytes, content_length: str | None) -> None:
                self.data = data
                self.offset = 0
                self.headers = {"content-length": content_length} if content_length is not None else {}

            def read(self, size: int = -1) -> bytes:
                if self.offset >= len(self.data):
                    return b""
                end = len(self.data) if size < 0 else self.offset + size
                chunk = self.data[self.offset:end]
                self.offset += len(chunk)
                return chunk

        self.assertEqual(capture._read_bounded_response(FakeResponse(b"abc", "3"), 8), b"abc")
        with self.assertRaisesRegex(capture.CaptureError, "byte bound"):
            capture._read_bounded_response(FakeResponse(b"abcd", None), 3)
        with self.assertRaisesRegex(capture.CaptureError, "differs from canonical"):
            capture._read_bounded_response(FakeResponse(b"abc", "3"), 8, expected_length=4)

    def test_url_allowlist_and_safe_diagnostics_never_retain_signed_query(self) -> None:
        self.assertEqual(
            capture._asset_url("model.safetensors"),
            "https://huggingface.co/Qwen/Qwen3-0.6B/resolve/"
            "c1899de289a04d12100db370d81485cdf75e47ca/model.safetensors",
        )
        with self.assertRaisesRegex(capture.CaptureError, "outside the six-file allowlist"):
            capture._asset_url("unexpected.bin")
        message = capture._safe_diagnostic_message(
            RuntimeError(
                "failed https://cdn.example/payload?token=private "
                "HTTPS://cdn.example/payload?X-Amz-Signature=uppersecret "
                "hf_ABCDEFGHIJKLMNOPQRSTUVWXYZ1234567890"
            )
        )
        self.assertNotIn("token=private", message)
        self.assertNotIn("X-Amz-Signature=uppersecret", message)
        self.assertNotIn("hf_ABCDEFGHIJKLMNOPQRSTUVWXYZ", message)
        self.assertNotIn("https://", message.casefold())
        command_tail = capture._sanitized_command_tail(
            "failed HTTPS://cdn.example/payload?X-Amz-Signature=uppersecret"
        )
        self.assertNotIn("uppersecret", " ".join(command_tail))

    def test_production_gate_precheck_observes_required_fail_closed_values(self) -> None:
        gates = capture._verify_production_gates(provenance.Path(__file__).resolve().parents[1])
        self.assertTrue(gates["verified"])
        self.assertEqual(gates["application_backend"], "native")
        self.assertEqual(gates["native_model_path"], "")
        self.assertEqual(gates["native_tokenizer_path"], "")
        self.assertFalse(gates["tokenizer_assets_provenance_verified"])
        self.assertFalse(gates["official_qwen3_0_6b_checkpoint_validated"])
        self.assertFalse(gates["native_application_text_readiness_enabled"])

    def test_production_gate_requires_native_selection_and_empty_model_tokenizer_paths(self) -> None:
        repository_root = Path(__file__).resolve().parents[1]
        application = capture._read_json_file(repository_root / "config.json")
        lock = capture._read_json_file(
            repository_root / "neural_runtime" / "qwen3_checkpoint_artifacts.json"
        )
        invalid_configs = (
            application | {"backend": "python"},
            application | {"native_model_path": "/unverified/checkpoint"},
            application | {"native_tokenizer_path": "/unverified/tokenizer"},
        )
        for invalid_application in invalid_configs:
            with (
                self.subTest(config=invalid_application),
                patch.object(
                    capture,
                    "_read_json_file",
                    side_effect=[invalid_application, lock],
                ),
                self.assertRaisesRegex(
                    capture.CaptureError, "native-only backend while keeping model and tokenizer paths empty"
                ),
            ):
                capture._verify_production_gates(repository_root)

    def test_full_capture_orchestration_is_offline_allowlisted_and_cleans_payloads(self) -> None:
        repository_root = Path(__file__).resolve().parents[1]
        expectations = {
            name: {
                "size_bytes": len(TEST_BYTES[name]),
                "sha256": hashlib.sha256(TEST_BYTES[name]).hexdigest(),
            }
            for name in provenance.REQUIRED_FILES
            if name != "config.json"
        }
        metadata_body = json.dumps(_metadata_fixture()).encode("utf-8")
        resources = {
            "sampled_at_utc": "2026-01-01T00:00:00Z",
            "effective_memory_available_bytes": 8 * (1 << 30),
            "available_disk_bytes": 20 * (1 << 30),
        }
        downloaded: list[str] = []

        def fake_download(
            scratch: Path,
            name: str,
            upstream: dict[str, object],
            _available_disk_bytes: int | None,
            *,
            on_request_attempt: object = None,
        ) -> tuple[dict[str, object], dict[str, object]]:
            if callable(on_request_attempt):
                on_request_attempt()
            destination = capture._payload_path(scratch, name)
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(TEST_BYTES[name])
            downloaded.append(name)
            local = provenance.verify_local_file_identity(destination, upstream, None)
            return local, {
                "status_code": 200,
                "headers": {},
                "redirect_count": 0,
                "stream_sha256": local["actual_sha256"],
                "stream_git_blob_sha1": local["actual_git_blob_sha1"],
            }

        def fake_resource_preflight(
            evidence: dict[str, object],
            _scratch: Path,
            _local_files: dict[str, Path],
        ) -> None:
            validation = evidence["validation"]
            validation["resource_preflight"] = {"conclusion": "success"}

        def fake_post_identity_validations(
            evidence: dict[str, object],
            _repository_root: Path,
            _scratch: Path,
            _build_dir: Path,
        ) -> None:
            validation = evidence["validation"]
            for key in (
                "tokenizer_asset_verification",
                "native_tokenizer_integration",
                "checkpoint_python_structural_validation",
                "checkpoint_native_structural_validation",
            ):
                validation[key] = {"conclusion": "success"}

        with tempfile.TemporaryDirectory() as directory:
            temp_root = Path(directory)
            scratch_parent = temp_root / "scratch"
            evidence_dir = temp_root / "evidence"
            args = argparse.Namespace(
                repository_root=repository_root,
                scratch_parent=scratch_parent,
                evidence_dir=evidence_dir,
            )
            with (
                patch.object(
                    capture,
                    "_fetch_canonical_metadata",
                    return_value=(
                        metadata_body,
                        {"status_code": 200, "headers": {"content-type": "application/json"}},
                        0,
                    ),
                ) as metadata_request,
                patch.object(capture, "collect_runner_resources", return_value=resources),
                patch.object(provenance, "load_locked_expectations", return_value=expectations),
                patch.object(capture, "_download_one", side_effect=fake_download),
                patch.object(capture, "_run_resource_preflight", side_effect=fake_resource_preflight),
                patch.object(capture, "_run_post_identity_validations", side_effect=fake_post_identity_validations),
            ):
                self.assertEqual(capture._run_capture(args), 0)

            metadata_request.assert_called_once_with()
            self.assertEqual(downloaded, list(provenance.REQUIRED_FILES))
            self.assertEqual(list(scratch_parent.iterdir()), [])
            self.assertEqual(
                {path.name for path in evidence_dir.iterdir()},
                {"qwen3-provenance-evidence.json", "qwen3-provenance-evidence.md"},
            )
            package = json.loads(
                (evidence_dir / "qwen3-provenance-evidence.json").read_text(encoding="utf-8")
            )
            self.assertEqual(package["metadata"]["request_attempts"], 1)
            self.assertEqual(package["acquisition"]["file_get_attempts"], 6)
            self.assertTrue(package["acquisition"]["all_six_identities_verified"])
            self.assertEqual(
                [row["download_request_attempts"] for row in package["files"]],
                [1] * 6,
            )
            self.assertFalse(package["validation"]["real_model_inference_performed"])
            self.assertNotIn(TEST_BYTES["model.safetensors"].decode("ascii"), json.dumps(package))

    def test_metadata_validation_failure_is_persisted_as_failed_without_payload_requests(self) -> None:
        repository_root = Path(__file__).resolve().parents[1]
        unsafe_body = json.dumps(
            {"id": provenance.REPOSITORY_ID, "private_token": "must-not-be-recorded"}
        ).encode("utf-8")
        resources = {
            "sampled_at_utc": "2026-01-01T00:00:00Z",
            "effective_memory_available_bytes": 8 * (1 << 30),
            "available_disk_bytes": 20 * (1 << 30),
        }
        with tempfile.TemporaryDirectory() as directory:
            temp_root = Path(directory)
            evidence_dir = temp_root / "evidence"
            args = argparse.Namespace(
                repository_root=repository_root,
                scratch_parent=temp_root / "scratch",
                evidence_dir=evidence_dir,
            )
            with (
                patch.object(
                    capture,
                    "_fetch_canonical_metadata",
                    return_value=(
                        unsafe_body,
                        {"status_code": 200, "headers": {"content-type": "application/json"}},
                        0,
                    ),
                ) as metadata_request,
                patch.object(capture, "collect_runner_resources", return_value=resources),
                patch.object(capture, "_download_one") as download,
                contextlib.redirect_stderr(io.StringIO()),
            ):
                self.assertEqual(capture._run_capture(args), 1)

            metadata_request.assert_called_once_with()
            download.assert_not_called()
            package = json.loads(
                (evidence_dir / "qwen3-provenance-evidence.json").read_text(encoding="utf-8")
            )
            self.assertEqual(package["metadata"]["status"], "validation_failed")
            self.assertEqual(package["metadata"]["validation_substage"], "raw_metadata_privacy")
            self.assertEqual(package["acquisition"]["file_get_attempts"], 0)
            self.assertEqual(package["diagnostics"][-1]["category"], "metadata_model_token_field_rejected")
            self.assertNotIn("must-not-be-recorded", json.dumps(package))
            self.assertEqual(list((temp_root / "scratch").iterdir()), [])

    def test_external_output_directories_reject_tracked_repository_paths(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "checkout"
            root.mkdir()
            evidence = Path(directory) / "evidence"
            with self.assertRaisesRegex(capture.CaptureError, "outside the tracked repository"):
                capture._prepare_external_directories(root, root / "scratch", evidence)
            self.assertFalse((root / "scratch").exists())


if __name__ == "__main__":
    unittest.main()
