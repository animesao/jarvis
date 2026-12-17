from __future__ import annotations

import base64
import hashlib
import http.client
import io
import json
import tempfile
import unittest
import urllib.error
import urllib.request
import zipfile
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

from tools import bootstrap_voice_assets as bootstrap


_COMMIT = "0123456789abcdef0123456789abcdef01234567"


def _piper_payload(spec: dict[str, str]) -> bytes:
    if spec["role"] == "model":
        return b"synthetic ONNX bytes, not a production model: " + spec["voice"].encode("ascii")
    if spec["role"] == "config":
        value = {
            "audio": {"sample_rate": 22050},
            "espeak": {"voice": spec["voice"]},
            "num_symbols": 8,
            "num_speakers": 1,
            "phoneme_id_map": {"a": [1]},
        }
        return json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return (
        f"# {spec['voice']} test fixture\n\n"
        "## Dataset\n\nSynthetic test-only data.\n\n"
        "## License\n\nSynthetic fixture; no license grant.\n\n"
        "## Training\n\nSynthetic test-only training lineage.\n\n"
        "## Base model\n\nSynthetic fixture base.\n\n"
        "## Attribution\n\nTest fixture only.\n"
    ).encode("utf-8")


def _piper_api_payload(commit: str = _COMMIT) -> tuple[dict, dict[str, bytes]]:
    files: dict[str, bytes] = {}
    siblings = []
    for spec in bootstrap.PIPER_SPECS:
        payload = _piper_payload(spec)
        files[spec["asset_id"]] = payload
        row = {"rfilename": spec["repo_path"], "size": len(payload), "lastCommit": commit}
        if spec["role"] == "model":
            row["lfs"] = {
                "oid": "sha256:" + hashlib.sha256(payload).hexdigest(),
                "size": len(payload),
                "pointerSize": 128,
            }
        else:
            row["blobId"] = hashlib.sha1(spec["repo_path"].encode()).hexdigest()
        siblings.append(row)
    return {"sha": commit, "siblings": siblings}, files


def _vosk_zip_bytes(spec: dict) -> bytes:
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for relative in spec["required_files"]:
            payload = b"fixture bytes for " + relative.encode("ascii") + b"\n"
            archive.writestr(f"{spec['model_root']}/{relative}", payload)
        archive.writestr(f"{spec['model_root']}/LICENSE.txt", b"Synthetic archive license fixture.\n")
        archive.writestr(f"{spec['model_root']}/README.md", b"Synthetic documentation fixture.\n")
    return output.getvalue()


def _api_sources(commit: str = _COMMIT) -> dict:
    revision_url = bootstrap.PIPER_API_REVISION_URL.format(commit=commit)
    return {
        "head_api_url": bootstrap.PIPER_API_URL,
        "head_api_status": 200,
        "head_api_final_host": "huggingface.co",
        "head_api_final_scheme": "https",
        "head_api_redirect_chain": [],
        "revision_api_url": revision_url,
        "revision_api_status": 200,
        "revision_api_final_host": "huggingface.co",
        "revision_api_final_scheme": "https",
        "revision_api_redirect_chain": [],
    }


def _write_fixture_output(directory: Path) -> tuple[Path, dict]:
    directory.mkdir(parents=True)
    records: list[dict] = []
    pairs: list[dict] = []
    for spec in bootstrap.VOSK_SPECS:
        payload = _vosk_zip_bytes(spec)
        path = directory / spec["filename"]
        path.write_bytes(payload)
        size, digest = bootstrap.measure_file(path, max_bytes=spec["max_bytes"])
        structure = bootstrap.inspect_vosk_archive(path, spec)
        source_meta = {
            "catalog_entry": f"Synthetic fixture row for {spec['version']}",
            "catalog_display_size_text": None,
            "publisher_digest_observation": "not_observed_in_checked_official_metadata",
            "publisher_sha256_sources": [],
            "signature_links": [],
            "checksum_sidecars": [],
            "endpoint_content_length_bytes": None,
            "endpoint_final_scheme": "https",
            "endpoint_final_host": "alphacephei.com",
            "live_catalog_reachable": False,
        }
        record = bootstrap._record_base(
            spec,
            source_url=spec["source_url"],
            revision=spec["version"],
            size=size,
            digest=digest,
            final_scheme="https",
            final_host="alphacephei.com",
            upstream_digest=None,
            digest_provenance="project_pin_from_two_independent_canonical_downloads",
            structure=structure,
            upstream_metadata={
                "pinned_catalog_revision": bootstrap.VOSK_CATALOG_REVISION,
                "pinned_catalog_url": bootstrap.VOSK_CATALOG_SNAPSHOT_URL,
                "catalog_entry": source_meta["catalog_entry"],
                "catalog_display_size_text": None,
                "publisher_digest_observation": source_meta["publisher_digest_observation"],
                "publisher_sha256_sources": [],
                "publisher_signature_links": [],
                "catalog_checksum_sidecars": [],
                "head_content_length_bytes": None,
                "head_final_scheme": "https",
                "head_final_host": "alphacephei.com",
                "live_catalog_reachable": False,
            },
        )
        records.append(record)
        transfer = lambda number: {
            "download_number": number,
            "source_url": spec["source_url"],
            "final_scheme": "https",
            "final_host": "alphacephei.com",
            "size_bytes": size,
            "sha256": digest,
            "publisher_header_sha256": None,
            "redirect_chain": [],
        }
        pairs.append({
            "asset_id": spec["asset_id"],
            "transfers": [transfer(1), transfer(2)],
            "identical_size_and_sha256": True,
            "comparison": "independent HTTPS transfers; copy one was deleted before copy two began",
        })

    api_payload, piper_files = _piper_api_payload()
    revision = bootstrap.parse_piper_repository_metadata(api_payload, expected_revision=_COMMIT)
    api_sources = _api_sources()
    for spec in bootstrap.PIPER_SPECS:
        path = directory / spec["filename"]
        path.write_bytes(piper_files[spec["asset_id"]])
        payload = piper_files[spec["asset_id"]]
        metadata = revision["files"][spec["asset_id"]]
        final_host = "cdn-lfs.huggingface.co" if spec["role"] == "model" else "huggingface.co"
        redirect_chain = (
            ({
                "status": 302,
                "from_scheme": "https",
                "from_host": "huggingface.co",
                "to_scheme": "https",
                "to_host": final_host,
            },)
            if final_host != "huggingface.co"
            else ()
        )
        result = bootstrap.DownloadResult(
            size_bytes=len(payload),
            sha256=hashlib.sha256(payload).hexdigest(),
            final_scheme="https",
            final_host=final_host,
            publisher_sha256=None,
            redirect_chain=redirect_chain,
        )
        records.append(bootstrap._build_piper_asset_record(spec, path, revision, api_sources, result))

    vosk_metadata = {
        "pinned_catalog": {
            "url": bootstrap.VOSK_CATALOG_API_URL,
            "snapshot_url": bootstrap.VOSK_CATALOG_SNAPSHOT_URL,
            "revision": bootstrap.VOSK_CATALOG_REVISION,
            "file_blob_sha": "a" * 40,
            "final_scheme": "https",
            "final_host": "api.github.com",
            "status": 200,
            "redirect_chain": [],
            "catalog_url": bootstrap.VOSK_CATALOG_URL,
            "catalog_retrieved_from_live_host": False,
        },
        "live_catalog": {"reachable": False, "error_type": "fixture"},
    }
    report = bootstrap._build_bootstrap_report(
        records,
        pairs,
        revision,
        api_sources,
        vosk_metadata,
        acquired_at_utc="2026-01-01T00:00:00Z",
    )
    bootstrap._write_report_atomically(directory / bootstrap.REPORT_FILENAME, report)
    return directory, report


class FakeResponse:
    def __init__(
        self,
        body: bytes,
        url: str,
        *,
        headers: dict[str, str] | None = None,
        interrupt_after: int | None = None,
    ) -> None:
        self.body = body
        self.url = url
        self.status = 200
        self.headers = headers or {"Content-Length": str(len(body))}
        self.position = 0
        self.interrupt_after = interrupt_after
        self.interrupted = False
        self.closed = False

    def read(self, size: int = -1) -> bytes:
        if self.interrupt_after is not None and not self.interrupted and self.position >= self.interrupt_after:
            self.interrupted = True
            raise http.client.IncompleteRead(self.body[self.position:])
        if size < 0:
            size = len(self.body) - self.position
        if self.interrupt_after is not None and not self.interrupted:
            size = min(size, max(self.interrupt_after - self.position, 0))
        start = self.position
        self.position = min(len(self.body), self.position + size)
        return self.body[start:self.position]

    def geturl(self) -> str:
        return self.url

    def close(self) -> None:
        self.closed = True


@contextmanager
def _response_context(response: FakeResponse, redirects=()):
    try:
        yield response, tuple(redirects)
    finally:
        response.close()


class PiperMetadataTests(unittest.TestCase):
    def test_full_immutable_revision_and_all_six_paths_are_parsed(self) -> None:
        payload, _files = _piper_api_payload()
        parsed = bootstrap.parse_piper_repository_metadata(payload, expected_revision=_COMMIT)

        self.assertEqual(parsed["commit_sha"], _COMMIT)
        self.assertEqual(set(parsed["files"]), {spec["asset_id"] for spec in bootstrap.PIPER_SPECS})
        self.assertEqual(parsed["files"]["piper_ru_model"]["storage_kind"], "git-lfs")
        self.assertTrue(parsed["files"]["piper_ru_model"]["lfs_sha256"])
        self.assertEqual(parsed["files"]["piper_ru_model"]["reported_size_bytes"], len(_piper_payload(bootstrap.PIPER_SPECS[0])))
        self.assertEqual(parsed["files"]["piper_ru_config"]["storage_kind"], "git-blob")

    def test_card_parser_extracts_bulleted_dataset_license_and_finetuned_lineage(self) -> None:
        card = (
            "# Voice\n\n"
            "## Dataset\n"
            "* URL: https://github.com/OHF-Voice/voice-datasets\n"
            "* License: CC0\n\n"
            "## Training\n"
            "Finetuned from the rdh base model (medium quality; nl_BE, one Flemish speaker, CC0), "
            "with MRD and SDP.\n"
        ).encode("utf-8")

        facts = bootstrap.inspect_piper_card(card, "en_US-joe-medium")

        self.assertIn("License: CC0", facts["dataset_section"])
        self.assertEqual(facts["direct_dataset_license"], "CC0")
        self.assertIn("Finetuned from the rdh base model", facts["training_lineage"])
        self.assertIn("the rdh base model", facts["base_model"])
        # A mention in the voice card's training line is not a substitute for
        # the exact base-model card or its independent review.
        self.assertIsNone(facts["base_model_dataset_license"])
        self.assertIsNone(facts["required_attribution"])

    def test_revision_parser_rejects_mutable_or_mismatched_revisions_and_missing_paths(self) -> None:
        payload, _files = _piper_api_payload()
        with self.assertRaisesRegex(bootstrap.BootstrapIntegrityError, "full immutable"):
            bootstrap.parse_piper_repository_metadata({**payload, "sha": "main"})
        with self.assertRaisesRegex(bootstrap.BootstrapIntegrityError, "does not match"):
            bootstrap.parse_piper_repository_metadata(payload, expected_revision="f" * 40)

        incomplete = json.loads(json.dumps(payload))
        incomplete["siblings"].pop()
        with self.assertRaisesRegex(bootstrap.BootstrapIntegrityError, "missing selected paths"):
            bootstrap.parse_piper_repository_metadata(incomplete)

    def test_xet_git_blob_and_lfs_metadata_are_not_conflated(self) -> None:
        payload, _files = _piper_api_payload()
        rows = {item["rfilename"]: item for item in payload["siblings"]}
        model = rows[bootstrap.PIPER_SPECS[0]["repo_path"]]
        model.pop("lfs")
        model["xetHash"] = "xet-content-hash-not-sha256"
        config = rows[bootstrap.PIPER_SPECS[1]["repo_path"]]
        config.pop("blobId")
        config["xetHash"] = "another-xet-hash"

        parsed = bootstrap.parse_piper_repository_metadata(payload)
        self.assertEqual(parsed["files"]["piper_ru_model"]["storage_kind"], "xet")
        self.assertIsNone(parsed["files"]["piper_ru_model"]["lfs_sha256"])
        self.assertEqual(parsed["files"]["piper_ru_config"]["storage_kind"], "xet")
        self.assertEqual(parsed["files"]["piper_ru_card"]["storage_kind"], "git-blob")


class HttpDownloaderTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.url = "https://alphacephei.com/vosk/models/fixture.bin"

    def test_exact_size_and_sha256_are_generated_and_atomically_written(self) -> None:
        payload = b"canonical synthetic asset"
        dest = self.root / "asset.bin"
        response = FakeResponse(payload, self.url)
        with patch.object(bootstrap, "_open_http_response", return_value=_response_context(response)):
            result = bootstrap.download_http_asset(
                self.url,
                dest,
                official_domains=bootstrap.OFFICIAL_DOMAINS["vosk"],
                max_bytes=1024,
                expected_size=len(payload),
                expected_sha256=hashlib.sha256(payload).hexdigest(),
                attempts=1,
            )

        self.assertEqual(dest.read_bytes(), payload)
        self.assertEqual(result.size_bytes, len(payload))
        self.assertEqual(result.sha256, hashlib.sha256(payload).hexdigest())
        self.assertEqual(result.final_scheme, "https")
        self.assertEqual(result.final_host, "alphacephei.com")
        self.assertEqual(list(self.root.glob(".*.part")), [])

    def test_upstream_digest_mismatch_is_rejected_without_installing_output(self) -> None:
        payload = b"not the upstream object"
        dest = self.root / "asset.bin"
        response = FakeResponse(payload, self.url)
        with patch.object(bootstrap, "_open_http_response", return_value=_response_context(response)):
            with self.assertRaisesRegex(bootstrap.BootstrapIntegrityError, "differs from upstream"):
                bootstrap.download_http_asset(
                    self.url,
                    dest,
                    official_domains=bootstrap.OFFICIAL_DOMAINS["vosk"],
                    max_bytes=1024,
                    expected_size=len(payload),
                    expected_sha256="0" * 64,
                    attempts=1,
                )
        self.assertFalse(dest.exists())
        self.assertEqual(list(self.root.glob(".*.part")), [])

    def test_hugging_face_digest_headers_are_parsed_as_sha256_not_etag(self) -> None:
        expected = hashlib.sha256(b"digest header fixture").hexdigest()
        encoded = base64.b64encode(bytes.fromhex(expected)).decode("ascii")
        self.assertEqual(bootstrap.sha256_from_http_headers({"Digest": f"sha-256={encoded}"}), expected)
        self.assertEqual(bootstrap.sha256_from_http_headers({"ETag": f'"{expected}"'}), None)

    def test_redirect_scheme_and_host_checks_reject_untrusted_targets(self) -> None:
        handler = bootstrap._SafeRedirectHandler(bootstrap.OFFICIAL_DOMAINS["huggingface"])
        request = urllib.request.Request("https://huggingface.co/source")
        allowed = handler.redirect_request(
            request, None, 302, "Found", {}, "https://cdn-lfs.huggingface.co/file"
        )
        self.assertEqual(allowed.full_url, "https://cdn-lfs.huggingface.co/file")
        for target in (
            "http://huggingface.co/insecure",
            "https://evil.example/asset",
            "https://user@huggingface.co/credential",
            "https://huggingface.co:444/wrong-port",
        ):
            with self.subTest(target=target):
                with self.assertRaises(bootstrap.BootstrapIntegrityError):
                    handler.redirect_request(request, None, 302, "Found", {}, target)

    def test_interrupted_download_cleans_temp_and_retries_fresh(self) -> None:
        payload = b"complete content after interrupted first transfer"
        first = FakeResponse(payload, self.url, interrupt_after=9)
        second = FakeResponse(payload, self.url)
        dest = self.root / "recovered.bin"
        with (
            patch.object(
                bootstrap,
                "_open_http_response",
                side_effect=[_response_context(first), _response_context(second)],
            ) as opener,
            patch.object(bootstrap.time, "sleep"),
        ):
            result = bootstrap.download_http_asset(
                self.url,
                dest,
                official_domains=bootstrap.OFFICIAL_DOMAINS["vosk"],
                max_bytes=1024,
                expected_size=len(payload),
                attempts=2,
            )
        self.assertEqual(opener.call_count, 2)
        self.assertEqual(dest.read_bytes(), payload)
        self.assertEqual(result.sha256, hashlib.sha256(payload).hexdigest())
        self.assertEqual(list(self.root.glob(".*.part")), [])

    def test_existing_output_is_never_overwritten(self) -> None:
        dest = self.root / "existing.bin"
        dest.write_bytes(b"user-owned bytes")
        with patch.object(bootstrap, "_open_http_response", side_effect=AssertionError("network used")):
            with self.assertRaisesRegex(bootstrap.BootstrapError, "refusing to overwrite"):
                bootstrap.download_http_asset(
                    self.url,
                    dest,
                    official_domains=bootstrap.OFFICIAL_DOMAINS["vosk"],
                    max_bytes=1024,
                    attempts=1,
                )
        self.assertEqual(dest.read_bytes(), b"user-owned bytes")


class VoskArchiveTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.spec = bootstrap.VOSK_SPECS[0]

    def test_valid_zip_inventory_critical_files_and_embedded_notices_are_recorded(self) -> None:
        path = self.root / self.spec["filename"]
        path.write_bytes(_vosk_zip_bytes(self.spec))
        result = bootstrap.inspect_vosk_archive(path, self.spec)

        self.assertTrue(result["valid_zip"])
        self.assertTrue(result["crc_test_passed"])
        self.assertEqual(result["expected_model_root"], self.spec["model_root"])
        self.assertEqual(len(result["required_model_files"]), len(self.spec["required_files"]))
        self.assertTrue(any(item["path"].endswith("LICENSE.txt") for item in result["license_notice_attribution_files"]))
        self.assertTrue(any(item["path"].endswith("README.md") for item in result["documentation_files"]))

    def test_corrupt_or_incomplete_zip_is_rejected(self) -> None:
        bad = self.root / "corrupt.zip"
        bad.write_bytes(b"not a ZIP archive")
        with self.assertRaises(bootstrap.BootstrapIntegrityError):
            bootstrap.inspect_vosk_archive(bad, self.spec)

        output = io.BytesIO()
        with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_STORED) as archive:
            archive.writestr(f"{self.spec['model_root']}/am/final.mdl", b"model only")
        incomplete = self.root / "incomplete.zip"
        incomplete.write_bytes(output.getvalue())
        with self.assertRaisesRegex(bootstrap.BootstrapIntegrityError, "missing required"):
            bootstrap.inspect_vosk_archive(incomplete, self.spec)

    def test_two_download_comparison_rejects_different_bytes(self) -> None:
        with self.assertRaisesRegex(bootstrap.BootstrapIntegrityError, "two independent"):
            bootstrap._verify_vosk_pair_equality(
                "vosk_ru_archive",
                {"size_bytes": 10, "sha256": "a" * 64},
                {"size_bytes": 10, "sha256": "b" * 64},
            )
        bootstrap._verify_vosk_pair_equality(
            "vosk_ru_archive",
            {"size_bytes": 10, "sha256": "a" * 64},
            {"size_bytes": 10, "sha256": "a" * 64},
        )

    def test_vosk_pair_downloads_use_separate_temp_directories_and_keep_second_copy(self) -> None:
        stage = self.root / "stage"
        stage.mkdir()
        payload = _vosk_zip_bytes(self.spec)
        destinations: list[Path] = []

        def fake_download(_url, destination, **_kwargs):
            destination = Path(destination)
            if len(destinations) == 1:
                self.assertFalse(destinations[0].parent.exists(), "first temporary copy must be deleted before transfer two")
            destinations.append(destination)
            destination.write_bytes(payload)
            size, digest = bootstrap.measure_file(destination, max_bytes=self.spec["max_bytes"])
            return bootstrap.DownloadResult(size, digest, "https", "alphacephei.com", None, ())

        metadata = {
            "endpoint_content_length_bytes": None,
            "publisher_sha256": None,
            "publisher_sha256_sources": [],
            "catalog_entry": "official fixture row",
            "catalog_display_size_text": "45M",
            "publisher_digest_observation": "not observed",
            "signature_links": [],
            "checksum_sidecars": [],
            "endpoint_final_scheme": "https",
            "endpoint_final_host": "alphacephei.com",
            "live_catalog_reachable": True,
        }
        with patch.object(bootstrap, "download_http_asset", side_effect=fake_download):
            final_path, record, pair = bootstrap.download_vosk_archive_pair(self.spec, stage, metadata)

        self.assertEqual(len(destinations), 2)
        self.assertNotEqual(destinations[0].parent, destinations[1].parent)
        self.assertEqual(final_path.read_bytes(), payload)
        self.assertEqual(record["digest_provenance"], "project_pin_from_two_independent_canonical_downloads")
        self.assertEqual([item["download_number"] for item in pair["transfers"]], [1, 2])
        self.assertTrue(pair["identical_size_and_sha256"])
        self.assertEqual(list(stage.glob(".*.first-*")), [])
        self.assertEqual(list(stage.glob(".*.second-*")), [])


class ReportVerificationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.output = self.root / "verified-bootstrap"
        _write_fixture_output(self.output)

    def test_generated_report_is_canonical_and_verifies_all_raw_files_offline(self) -> None:
        before_assets = (bootstrap.PROJECT_ROOT / "assets").exists()
        with patch.object(bootstrap, "_open_http_response", side_effect=AssertionError("network used")):
            report, report_hash = bootstrap.verify_existing_output(self.output)
        self.assertEqual(report_hash, hashlib.sha256((self.output / bootstrap.REPORT_FILENAME).read_bytes()).hexdigest())
        self.assertEqual(len(report["assets"]), 8)
        self.assertEqual(report["piper_revision"]["commit_sha"], _COMMIT)
        self.assertFalse(report["licensing_review"]["release_distribution_approved"])
        self.assertTrue(all(not voice["distribution_approved"] for voice in report["licensing_review"]["voices"]))
        guidance = report["licensing_review"]["known_upstream_guidance"]
        self.assertEqual(
            [item["voice"] for item in guidance],
            ["ru_RU-denis-medium", "en_US-joe-medium"],
        )
        self.assertTrue(all(item["reference"] == bootstrap.PIPER_COMMERCIAL_USE_URL for item in guidance))
        piper_model = next(item for item in report["assets"] if item["asset_id"] == "piper_ru_model")
        self.assertEqual(
            piper_model["upstream_metadata"]["download_redirect_chain"][0]["to_host"],
            "cdn-lfs.huggingface.co",
        )
        self.assertEqual((bootstrap.PROJECT_ROOT / "assets").exists(), before_assets)

    def test_report_rejects_untrusted_or_incoherent_piper_redirect_chains(self) -> None:
        report = bootstrap._read_report(self.output / bootstrap.REPORT_FILENAME)
        piper_model = next(item for item in report["assets"] if item["asset_id"] == "piper_ru_model")
        piper_model["upstream_metadata"]["download_redirect_chain"][0]["to_host"] = "evil.example"
        with self.assertRaisesRegex(bootstrap.BootstrapIntegrityError, "not a coherent official HTTPS hop"):
            bootstrap._validate_report_shape(report)

    def test_report_rejects_modified_files_report_hashes_and_missing_files(self) -> None:
        piper_model = self.output / "ru_RU-denis-medium.onnx"
        original = piper_model.read_bytes()
        piper_model.write_bytes(original + b"tamper")
        with self.assertRaisesRegex(bootstrap.BootstrapIntegrityError, "actual file bytes"):
            bootstrap.verify_existing_output(self.output)
        piper_model.write_bytes(original)

        report_path = self.output / bootstrap.REPORT_FILENAME
        report = json.loads(report_path.read_text(encoding="utf-8"))
        report["assets"][0]["sha256"] = "0" * 64
        report_path.write_text(json.dumps(report), encoding="utf-8")
        with self.assertRaises(bootstrap.BootstrapIntegrityError):
            bootstrap.verify_existing_output(self.output)

        report_path.unlink()
        (self.output / "vosk-model-small-ru-0.22.zip").unlink()
        with self.assertRaisesRegex(bootstrap.BootstrapIntegrityError, "missing="):
            bootstrap.verify_existing_output(self.output)

    def test_report_writer_is_atomic_and_does_not_overwrite_user_report(self) -> None:
        target = self.root / "report.json"
        report = {"schema_version": 1, "status": "fixture"}
        digest = bootstrap._write_report_atomically(target, report)
        expected = bootstrap._canonical_report_bytes(report)
        self.assertEqual(target.read_bytes(), expected)
        self.assertEqual(digest, hashlib.sha256(expected).hexdigest())
        self.assertEqual(list(self.root.glob(".*.tmp")), [])

        target.write_bytes(b"user report")
        with self.assertRaisesRegex(bootstrap.BootstrapError, "overwrite"):
            bootstrap._write_report_atomically(target, report)
        self.assertEqual(target.read_bytes(), b"user report")

    def test_piper_invalid_json_and_invalid_card_encoding_are_rejected(self) -> None:
        with self.assertRaises(bootstrap.BootstrapIntegrityError):
            bootstrap.inspect_piper_config(b'{"audio":', "ru_RU-denis-medium")
        with self.assertRaisesRegex(bootstrap.BootstrapIntegrityError, "not UTF-8"):
            bootstrap.inspect_piper_card(b"## Dataset\n\xff\n## Training\n", "ru_RU-denis-medium")
        with self.assertRaisesRegex(bootstrap.BootstrapIntegrityError, "Training section"):
            bootstrap.inspect_piper_card(b"## Dataset\ntext\n", "ru_RU-denis-medium")

    def test_verify_existing_rejects_output_inside_repository_and_does_not_create_assets(self) -> None:
        before = (bootstrap.PROJECT_ROOT / "assets").exists()
        with self.assertRaisesRegex(bootstrap.BootstrapError, "outside the repository"):
            bootstrap._allowed_output_directory(bootstrap.PROJECT_ROOT / "assets", must_exist=False)
        self.assertEqual((bootstrap.PROJECT_ROOT / "assets").exists(), before)


class DownloadWorkflowTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.output = self.root / "JARVIS-Asset-Bootstrap"
        self.piper_api, self.piper_payloads = _piper_api_payload()
        self.piper_revision = bootstrap.parse_piper_repository_metadata(self.piper_api)
        self.vosk_payloads = {spec["asset_id"]: _vosk_zip_bytes(spec) for spec in bootstrap.VOSK_SPECS}
        self.download_counts: dict[str, int] = {}

    def _vosk_metadata(self) -> dict:
        archives = {}
        for spec in bootstrap.VOSK_SPECS:
            archives[spec["asset_id"]] = {
                "asset_id": spec["asset_id"],
                "source_url": spec["source_url"],
                "publisher_sha256": None,
                "publisher_sha256_sources": [],
                "signature_links": [],
                "checksum_sidecars": [],
                "catalog_entry": f"Pinned official catalogue row for {spec['version']}",
                "catalog_display_size_text": "45M",
                "publisher_digest_observation": "not_observed_in_checked_official_metadata",
                "endpoint_reachable": True,
                "endpoint_content_length_bytes": None,
                "endpoint_final_scheme": "https",
                "endpoint_final_host": "alphacephei.com",
                "endpoint_status": 200,
                "live_catalog_reachable": False,
            }
        return {
            "pinned_catalog": {
                "url": bootstrap.VOSK_CATALOG_API_URL,
                "snapshot_url": bootstrap.VOSK_CATALOG_SNAPSHOT_URL,
                "revision": bootstrap.VOSK_CATALOG_REVISION,
                "file_blob_sha": "a" * 40,
                "final_scheme": "https",
                "final_host": "api.github.com",
                "status": 200,
                "redirect_chain": [],
                "catalog_url": bootstrap.VOSK_CATALOG_URL,
                "catalog_retrieved_from_live_host": False,
            },
            "live_catalog": {"reachable": False, "error_type": "fixture"},
            "archives": archives,
        }

    def _fake_download(self, url, destination, **_kwargs):
        destination = Path(destination)
        if "alphacephei.com" in url:
            spec = next(item for item in bootstrap.VOSK_SPECS if item["source_url"] == url)
            key = spec["asset_id"]
            self.download_counts[key] = self.download_counts.get(key, 0) + 1
            payload = self.vosk_payloads[key]
            if self.download_counts[key] == 2:
                first_candidates = list(destination.parent.parent.glob(f".{key}.first-*"))
                self.assertEqual(first_candidates, [], "first archive copy must be deleted before second request")
        else:
            spec = next(item for item in bootstrap.PIPER_SPECS if url.endswith(item["repo_path"]))
            key = spec["asset_id"]
            payload = self.piper_payloads[key]
            self.download_counts[key] = self.download_counts.get(key, 0) + 1
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(payload)
        size, digest = bootstrap.measure_file(
            destination,
            max_bytes=next(
                (spec["max_bytes"] for spec in bootstrap.VOSK_SPECS if spec["filename"] == destination.name),
                bootstrap.PIPER_MAX_BYTES.get(next((s["role"] for s in bootstrap.PIPER_SPECS if s["filename"] == destination.name), "model"), bootstrap.MAX_DOWNLOAD_BYTES),
            ),
        )
        if "alphacephei.com" in url:
            host = "alphacephei.com"
            redirect_chain = ()
        else:
            piper_spec = next(item for item in bootstrap.PIPER_SPECS if item["filename"] == destination.name)
            host = "cdn-lfs.huggingface.co" if piper_spec["role"] == "model" else "huggingface.co"
            redirect_chain = (
                ({
                    "status": 302,
                    "from_scheme": "https",
                    "from_host": "huggingface.co",
                    "to_scheme": "https",
                    "to_host": host,
                },)
                if host != "huggingface.co"
                else ()
            )
        return bootstrap.DownloadResult(size, digest, "https", host, None, redirect_chain)

    def test_full_workflow_publishes_only_after_all_eight_assets_and_report_verify(self) -> None:
        before_assets = (bootstrap.PROJECT_ROOT / "assets").exists()
        with (
            patch.object(bootstrap, "_collect_vosk_source_metadata", return_value=self._vosk_metadata()),
            patch.object(bootstrap, "discover_piper_revision", return_value=(self.piper_revision, _api_sources())),
            patch.object(bootstrap, "download_http_asset", side_effect=self._fake_download),
        ):
            output, report_hash, report = bootstrap._download_assets_to_new_directory(self.output)

        # Windows may canonicalize the temporary directory through its 8.3
        # alias; compare filesystem identity instead of path spelling.
        self.assertTrue(output.samefile(self.output))
        self.assertEqual(set(path.name for path in output.iterdir()), bootstrap.EXPECTED_OUTPUT_FILES)
        self.assertEqual(len(report["assets"]), 8)
        self.assertEqual(report_hash, hashlib.sha256((output / bootstrap.REPORT_FILENAME).read_bytes()).hexdigest())
        self.assertEqual(self.download_counts["vosk_ru_archive"], 2)
        self.assertEqual(self.download_counts["vosk_en_archive"], 2)
        self.assertFalse(report["licensing_review"]["release_distribution_approved"])
        bootstrap.verify_existing_output(output)
        self.assertEqual((bootstrap.PROJECT_ROOT / "assets").exists(), before_assets)

    def test_mismatched_vosk_transfers_abort_and_leave_no_report_or_output(self) -> None:
        original = self.vosk_payloads["vosk_ru_archive"]
        alternate = _vosk_zip_bytes({**bootstrap.VOSK_SPECS[0], "required_files": bootstrap.VOSK_SPECS[0]["required_files"] + ("extra.txt",)})
        def fake_write_download(_url, destination, **_kwargs):
            destination = Path(destination)
            if not hasattr(fake_write_download, "counter"):
                fake_write_download.counter = 0
            fake_write_download.counter += 1
            payload = original if fake_write_download.counter == 1 else alternate
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(payload)
            size, digest = bootstrap.measure_file(destination, max_bytes=bootstrap.MAX_VOSK_ARCHIVE_BYTES)
            return bootstrap.DownloadResult(size, digest, "https", "alphacephei.com", None, ())

        with (
            patch.object(bootstrap, "_collect_vosk_source_metadata", return_value=self._vosk_metadata()),
            patch.object(bootstrap, "discover_piper_revision", return_value=(self.piper_revision, _api_sources())),
            patch.object(bootstrap, "download_http_asset", side_effect=fake_write_download),
        ):
            with self.assertRaisesRegex(bootstrap.BootstrapIntegrityError, "two independent"):
                bootstrap._download_assets_to_new_directory(self.output)
        self.assertFalse(self.output.exists())
        self.assertEqual(list(self.root.glob(".*.bootstrap-*")), [])


class HttpFailureDiagnosticsTests(unittest.TestCase):
    def test_forbidden_download_reports_asset_and_host_without_signed_url(self):
        url = 'https://huggingface.co/example/model.onnx'
        error = urllib.error.HTTPError(
            'https://cdn.example.org/private/path?signature=secret', 403, 'Forbidden', {}, None,
        )
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / 'model.onnx'
            with patch.object(bootstrap, '_open_http_response', side_effect=error) as request:
                with self.assertRaises(bootstrap.HttpStatusError) as caught:
                    bootstrap.download_http_asset(
                        url, target, official_domains=('huggingface.co',), max_bytes=1024,
                    )
            request.assert_called_once()
            self.assertEqual(caught.exception.status, 403)
            self.assertIn("asset download 'model.onnx' (host: cdn.example.org)", str(caught.exception))
            self.assertNotIn('secret', str(caught.exception))
            self.assertNotIn('/private/path', str(caught.exception))
            self.assertEqual(list(Path(directory).iterdir()), [])


if __name__ == "__main__":
    unittest.main()
