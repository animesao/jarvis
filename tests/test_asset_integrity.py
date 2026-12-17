from __future__ import annotations

import copy
import hashlib
import io
import json
import os
import stat
import tempfile
import unittest
import urllib.error
import zipfile
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

import setup_assets


_TEST_COMMIT = "0123456789abcdef0123456789abcdef01234567"


def _active_manifest() -> dict:
    manifest = copy.deepcopy(setup_assets.load_manifest())
    manifest["state"] = "active"
    manifest["blocker"] = None
    for policy in manifest["redistribution_policy"].values():
        policy["status"] = "requires_maintainer_review"
        policy["distribution_approved"] = False
        policy["review_record"] = None
    manifest["vosk_distribution_policy"]["status"] = "requires_maintainer_review"
    manifest["vosk_distribution_policy"]["distribution_approved"] = False
    manifest["vosk_distribution_policy"]["review_record"] = None
    for entry in manifest["assets"]:
        if entry["kind"] == "vosk_archive":
            entry["sha256"] = hashlib.sha256(entry["id"].encode()).hexdigest()
            entry["size_bytes"] = 1
            entry["model_directory"] = entry["filename"][:-4]
            entry["pin_basis"] = setup_assets.VOSK_PROJECT_PIN_BASIS
            entry["clean_downloads"] = 2
            entry["download_evidence"] = [
                {"sha256": entry["sha256"], "size_bytes": entry["size_bytes"]},
                {"sha256": entry["sha256"], "size_bytes": entry["size_bytes"]},
            ]
            entry["contents_validated"] = True
        else:
            entry["repo_commit"] = _TEST_COMMIT
            entry["source_url"] = (
                f"{entry['repository']}/resolve/{_TEST_COMMIT}/{entry['repo_path']}"
            )
            entry["allowed_hosts"] = ["huggingface.co", "cdn-lfs.huggingface.co"]
            entry["sha256"] = hashlib.sha256(entry["id"].encode()).hexdigest()
            entry["size_bytes"] = 1
            entry["upstream_sha256"] = entry["sha256"]
            entry["upstream_size_bytes"] = 1
            entry["pin_basis"] = "huggingface_content_sha256_match"
            entry["upstream_storage"] = "git-lfs"
            entry["upstream_lfs_oid"] = "sha256:" + entry["upstream_sha256"]
            entry["upstream_xet_hash"] = None
            entry["upstream_git_blob_id"] = None
            entry["upstream_metadata_source"] = (
                f"{setup_assets.PIPER_METADATA_API_BASE}/revision/{_TEST_COMMIT}"
                "?blobs=true&files_metadata=true"
            )
    return setup_assets.validate_manifest_data(manifest)


def _zip_bytes(model_directory: str, extra: dict[str, bytes] | None = None) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(f"{model_directory}/am/final.mdl", b"Vosk model fixture 0123456789")
        archive.writestr(f"{model_directory}/conf/model.conf", b"fixture-config=true\n")
        for name, data in (extra or {}).items():
            archive.writestr(name, data)
    return buffer.getvalue()


def _piper_payload(entry: dict) -> bytes:
    voice = entry["voice"]
    if entry["role"] == "model":
        return f"synthetic ONNX fixture for {voice}".encode("ascii")
    if entry["role"] == "config":
        metadata = {
            "audio": {"sample_rate": 22050},
            "espeak": {"voice": voice},
            "num_symbols": 10,
            "num_speakers": 1,
            "phoneme_id_map": {"a": [1]},
        }
        return json.dumps(metadata, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return (
        f"# {voice}\n\n## Dataset\n\nTest-only dataset fixture.\n\n"
        "## Training\n\nTest-only training fixture.\n"
    ).encode("utf-8")


def _set_test_upstream_metadata(entry: dict, sha256: str, size_bytes: int) -> None:
    entry["upstream_sha256"] = sha256
    entry["upstream_size_bytes"] = size_bytes
    entry["pin_basis"] = "huggingface_content_sha256_match"
    entry["upstream_storage"] = "git-lfs"
    entry["upstream_lfs_oid"] = "sha256:" + sha256
    entry["upstream_xet_hash"] = None
    entry["upstream_git_blob_id"] = None
    entry["upstream_metadata_source"] = (
        f"{setup_assets.PIPER_METADATA_API_BASE}/revision/{entry['repo_commit']}"
        "?blobs=true&files_metadata=true"
    )


def _populate_assets(manifest: dict, assets_root: Path, cache_root: Path) -> dict:
    assets_root.mkdir(parents=True, exist_ok=True)
    for entry in manifest["assets"]:
        if entry["kind"] == "vosk_archive":
            entry["model_directory"] = entry["filename"][:-4]
            payload = _zip_bytes(entry["model_directory"])
            entry["size_bytes"] = len(payload)
            entry["sha256"] = hashlib.sha256(payload).hexdigest()
            entry["download_evidence"] = [
                {"sha256": entry["sha256"], "size_bytes": entry["size_bytes"]},
                {"sha256": entry["sha256"], "size_bytes": entry["size_bytes"]},
            ]
            cache_path = setup_assets._asset_cache_path(entry, cache_root)
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_bytes(payload)
        else:
            payload = _piper_payload(entry)
            entry["size_bytes"] = len(payload)
            entry["sha256"] = hashlib.sha256(payload).hexdigest()
            _set_test_upstream_metadata(entry, entry["sha256"], len(payload))
            output = assets_root / "piper-voices" / entry["install_filename"]
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_bytes(payload)
    manifest = setup_assets.validate_manifest_data(manifest)
    for entry in manifest["assets"]:
        if entry["kind"] == "vosk_archive":
            target = assets_root / entry["asset_directory"]
            target.mkdir(parents=True)
            setup_assets.safe_extract_vosk_zip(
                setup_assets._asset_cache_path(entry, cache_root), target, entry
            )
    return manifest


def _write_manifest(path: Path, manifest: dict) -> Path:
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return path


class FakeResponse:
    def __init__(self, body: bytes, url: str, *, content_length: bool = True) -> None:
        self._body = body
        self._position = 0
        self._url = url
        self.headers = {"Content-Length": str(len(body))} if content_length else {}

    def __enter__(self):
        return self

    def __exit__(self, *_args) -> None:
        return None

    def geturl(self) -> str:
        return self._url

    def read(self, size: int = -1) -> bytes:
        if size < 0:
            size = len(self._body) - self._position
        start = self._position
        self._position = min(len(self._body), start + size)
        return self._body[start:self._position]


class AssetManifestTests(unittest.TestCase):
    def test_checked_in_lock_stays_blocked_until_provenance_and_reviews_are_complete(self) -> None:
        manifest = setup_assets.load_manifest()

        self.assertEqual(manifest["schema_version"], 4)
        self.assertEqual(manifest["state"], "bootstrap-blocked")
        self.assertIn("future-dated", manifest["blocker"])
        self.assertEqual(
            {entry["id"] for entry in manifest["assets"]},
            set(setup_assets.EXPECTED_ASSET_IDS),
        )
        for entry in manifest["assets"]:
            self.assertIsNone(entry["sha256"])
            self.assertIsNone(entry["size_bytes"])
            if entry["kind"] == "piper_file":
                self.assertIsNone(entry["repo_commit"])
                self.assertIsNone(entry["source_url"])

        for voice in setup_assets.PIPER_VOICES:
            policy = manifest["redistribution_policy"][voice]
            self.assertEqual(policy["status"], "requires_maintainer_review")
            self.assertFalse(policy["distribution_approved"])
            self.assertIsNone(policy["review_record"])
        vosk_policy = manifest["vosk_distribution_policy"]
        self.assertEqual(vosk_policy["status"], "requires_maintainer_review")
        self.assertFalse(vosk_policy["distribution_approved"])
        self.assertIsNone(vosk_policy["review_record"])
        with self.assertRaisesRegex(setup_assets.AssetLockNotReadyError, "future-dated"):
            setup_assets.require_distribution_approval(manifest)

    def test_active_fixture_requires_vosk_bootstrap_evidence_and_exact_piper_revision(self) -> None:
        manifest = _active_manifest()
        self.assertEqual(manifest["state"], "active")

        bad_vosk = copy.deepcopy(manifest)
        next(entry for entry in bad_vosk["assets"] if entry["id"] == "vosk_ru_archive")[
            "clean_downloads"
        ] = 1
        with self.assertRaisesRegex(setup_assets.AssetManifestError, "two matching clean downloads"):
            setup_assets.validate_manifest_data(bad_vosk)

        bad_root = copy.deepcopy(manifest)
        next(entry for entry in bad_root["assets"] if entry["id"] == "vosk_ru_archive")[
            "model_directory"
        ] = "vosk-model-other-version"
        with self.assertRaisesRegex(setup_assets.AssetManifestError, "unexpected Vosk model directory"):
            setup_assets.validate_manifest_data(bad_root)

        bad_piper = copy.deepcopy(manifest)
        next(entry for entry in bad_piper["assets"] if entry["id"] == "piper_ru_model")[
            "repo_commit"
        ] = "main"
        with self.assertRaisesRegex(setup_assets.AssetManifestError, "full immutable"):
            setup_assets.validate_manifest_data(bad_piper)

    def test_manifest_rejects_unknown_fields_duplicate_records_and_upstream_mismatch(self) -> None:
        manifest = _active_manifest()
        bad_fields = copy.deepcopy(manifest)
        bad_fields["unreviewed"] = True
        with self.assertRaisesRegex(setup_assets.AssetManifestError, "unknown unreviewed"):
            setup_assets.validate_manifest_data(bad_fields)

        duplicate = copy.deepcopy(manifest)
        duplicate["assets"].append(copy.deepcopy(duplicate["assets"][0]))
        with self.assertRaisesRegex(setup_assets.AssetManifestError, "exactly 8"):
            setup_assets.validate_manifest_data(duplicate)

        bad_upstream = copy.deepcopy(manifest)
        next(entry for entry in bad_upstream["assets"] if entry["id"] == "piper_en_model")[
            "upstream_sha256"
        ] = "0" * 64
        with self.assertRaisesRegex(setup_assets.AssetManifestError, "upstream content SHA-256 metadata"):
            setup_assets.validate_manifest_data(bad_upstream)

    def test_distribution_approval_is_a_separate_voice_asset_release_gate(self) -> None:
        manifest = _active_manifest()
        # Technically active pins do not imply permission to redistribute.
        self.assertEqual(manifest["state"], "active")
        with self.assertRaises(setup_assets.AssetDistributionNotApprovedError):
            setup_assets.require_distribution_approval(manifest)

        approved = copy.deepcopy(manifest)
        for voice, policy in approved["redistribution_policy"].items():
            policy["status"] = "permissive"
            policy["distribution_approved"] = True
            policy["review_record"] = {
                "reviewed_on_utc": "2026-01-01",
                "evidence_urls": [
                    f"{setup_assets.PIPER_REPOSITORY}/blob/{_TEST_COMMIT}/MODEL_CARD"
                ],
                "decision_note": f"Explicit test-only approval record for {voice}.",
                "residual_risk_accepted": False,
            }
        vosk_policy = approved["vosk_distribution_policy"]
        vosk_policy["status"] = "permissive"
        vosk_policy["distribution_approved"] = True
        vosk_policy["review_record"] = {
            "reviewed_on_utc": "2026-01-01",
            "evidence_urls": [
                "https://alphacephei.com/vosk/models"
            ],
            "decision_note": "Explicit test-only Vosk notice approval record.",
            "residual_risk_accepted": False,
        }
        validated = setup_assets.validate_manifest_data(approved)
        setup_assets.require_distribution_approval(validated)

        vosk_pending = copy.deepcopy(approved)
        vosk_pending["vosk_distribution_policy"]["status"] = "requires_maintainer_review"
        vosk_pending["vosk_distribution_policy"]["distribution_approved"] = False
        vosk_pending["vosk_distribution_policy"]["review_record"] = None
        with self.assertRaisesRegex(setup_assets.AssetDistributionNotApprovedError, "Vosk models"):
            setup_assets.require_distribution_approval(
                setup_assets.validate_manifest_data(vosk_pending)
            )

        pending = copy.deepcopy(approved)
        pending["redistribution_policy"]["en_US-joe-medium"]["distribution_approved"] = False
        pending["redistribution_policy"]["en_US-joe-medium"]["review_record"] = None
        with self.assertRaises(setup_assets.AssetDistributionNotApprovedError):
            setup_assets.require_distribution_approval(setup_assets.validate_manifest_data(pending))

        conditional = copy.deepcopy(approved)
        conditional_policy = conditional["redistribution_policy"]["ru_RU-denis-medium"]
        conditional_policy["status"] = "conditional"
        with self.assertRaisesRegex(setup_assets.AssetManifestError, "residual-risk acceptance"):
            setup_assets.validate_manifest_data(conditional)

        conditional_policy["review_record"]["residual_risk_accepted"] = True
        setup_assets.require_distribution_approval(setup_assets.validate_manifest_data(conditional))

    def test_lock_parser_rejects_duplicate_json_keys(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "lock.json"
            path.write_text(
                '{"schema_version":1,"schema_version":1,"state":"bootstrap-blocked",'
                '"blocker":"blocked","assets":[]}',
                encoding="utf-8",
            )
            with self.assertRaisesRegex(setup_assets.AssetManifestError, "strict UTF-8 JSON"):
                setup_assets.load_manifest(path)


class AssetDownloaderTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.payload = b"locked-payload"
        self.entry = {
            "id": "download_fixture",
            "source_url": "https://alphacephei.com/asset.bin",
            "allowed_hosts": ["alphacephei.com"],
            "size_bytes": len(self.payload),
            "sha256": hashlib.sha256(self.payload).hexdigest(),
            "max_bytes": 1000,
        }
        self.destination = self.root / "cache" / "asset.bin"

    def test_download_streams_hashes_and_atomically_replaces_a_bad_cache(self) -> None:
        self.destination.parent.mkdir(parents=True)
        self.destination.write_bytes(b"bad cache")
        with patch.object(
            setup_assets,
            "_open_response",
            return_value=FakeResponse(self.payload, self.entry["source_url"]),
        ) as open_response:
            downloaded = setup_assets.download_locked_file(self.entry, self.destination)

        self.assertTrue(downloaded)
        self.assertEqual(self.destination.read_bytes(), self.payload)
        open_response.assert_called_once()
        self.assertEqual(list(self.destination.parent.glob("*.part")), [])
        setup_assets.verify_locked_file(self.destination, self.entry)

    def test_bad_digest_preserves_existing_file_and_removes_unique_temporary_file(self) -> None:
        self.destination.parent.mkdir(parents=True)
        self.destination.write_bytes(b"preserve old cache")
        same_size_wrong_bytes = b"evil-payload!!"
        self.assertEqual(len(same_size_wrong_bytes), len(self.payload))
        with patch.object(
            setup_assets,
            "_open_response",
            return_value=FakeResponse(same_size_wrong_bytes, self.entry["source_url"]),
        ):
            with self.assertRaisesRegex(setup_assets.AssetVerificationError, "SHA-256"):
                setup_assets.download_locked_file(self.entry, self.destination)

        self.assertEqual(self.destination.read_bytes(), b"preserve old cache")
        self.assertEqual(list(self.destination.parent.glob(".*.part")), [])

    def test_transient_failure_retries_without_real_sleep(self) -> None:
        sleep = Mock()
        with (
            patch.object(
                setup_assets,
                "_open_response",
                side_effect=[
                    urllib.error.URLError("temporary failure"),
                    FakeResponse(self.payload, self.entry["source_url"]),
                ],
            ) as open_response,
            patch.object(setup_assets.time, "sleep", sleep),
        ):
            result = setup_assets.download_locked_file(
                self.entry, self.destination, attempts=2
            )

        self.assertTrue(result)
        self.assertEqual(open_response.call_count, 2)
        sleep.assert_called_once_with(1.0)
        self.assertEqual(self.destination.read_bytes(), self.payload)

    def test_verified_existing_cache_is_used_without_network(self) -> None:
        self.destination.parent.mkdir(parents=True)
        self.destination.write_bytes(self.payload)
        with patch.object(setup_assets, "_open_response", side_effect=AssertionError("network used")):
            result = setup_assets.download_locked_file(self.entry, self.destination)
        self.assertFalse(result)

    def test_redirects_are_https_only_and_restricted_to_manifest_hosts(self) -> None:
        handler = setup_assets._HostCheckedRedirectHandler(
            ["alphacephei.com", "cdn.alphacephei.com"]
        )
        request = setup_assets.urllib.request.Request("https://alphacephei.com/source.zip")
        redirected = handler.redirect_request(
            request, None, 302, "Found", {}, "https://cdn.alphacephei.com/source.zip"
        )
        self.assertEqual(redirected.full_url, "https://cdn.alphacephei.com/source.zip")

        for target in (
            "http://alphacephei.com/insecure.zip",
            "https://evil.example/injected.zip",
            "https://user@alphacephei.com/credential.zip",
            "https://alphacephei.com:444/unexpected-port.zip",
        ):
            with self.subTest(target=target):
                with self.assertRaises(setup_assets.AssetVerificationError):
                    handler.redirect_request(request, None, 302, "Found", {}, target)


class VoskZipSecurityTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.model_directory = "vosk-model-small-test"

    def _entry_for(self, payload: bytes) -> dict:
        return {
            "id": "vosk_fixture",
            "model_directory": self.model_directory,
            "size_bytes": len(payload),
            "sha256": hashlib.sha256(payload).hexdigest(),
            "max_bytes": 1_000_000,
        }

    def _write_zip(self, name: str, extra_writer=None) -> tuple[Path, bytes]:
        path = self.root / name
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            archive.writestr(f"{self.model_directory}/am/final.mdl", b"fixture model bytes")
            archive.writestr(f"{self.model_directory}/conf/model.conf", b"x=1\n")
            if extra_writer is not None:
                extra_writer(archive)
        payload = buffer.getvalue()
        path.write_bytes(payload)
        return path, payload

    def test_vosk_archives_install_from_verified_cache_without_network(self) -> None:
        manifest = _active_manifest()
        assets_root = self.root / "assets"
        cache_root = self.root / ".asset-cache"
        for entry in setup_assets._manifest_entries(manifest, "vosk_archive"):
            model_root = entry["filename"][:-4]
            payload = _zip_bytes(model_root)
            entry["model_directory"] = model_root
            entry["size_bytes"] = len(payload)
            entry["sha256"] = hashlib.sha256(payload).hexdigest()
            entry["download_evidence"] = [
                {"sha256": entry["sha256"], "size_bytes": entry["size_bytes"]},
                {"sha256": entry["sha256"], "size_bytes": entry["size_bytes"]},
            ]
            cache = setup_assets._asset_cache_path(entry, cache_root)
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_bytes(payload)
        manifest = setup_assets.validate_manifest_data(manifest)

        with patch.object(setup_assets, "_open_response", side_effect=AssertionError("network used")):
            setup_assets.get_vosk(manifest, assets_root, cache_root)

        setup_assets._verify_vosk_group(manifest, assets_root, cache_root)
        for entry in setup_assets._manifest_entries(manifest, "vosk_archive"):
            self.assertTrue(
                (assets_root / entry["asset_directory"] / entry["model_directory"] / "am" / "final.mdl").is_file()
            )
        self.assertEqual(list(assets_root.glob(".*.stage-*")), [])

    def test_safe_staged_extraction_matches_exact_archive_tree(self) -> None:
        archive_path, payload = self._write_zip("valid.zip")
        entry = self._entry_for(payload)
        staging = self.root / "staging"
        staging.mkdir()

        setup_assets.safe_extract_vosk_zip(archive_path, staging, entry)

        self.assertEqual(
            (staging / self.model_directory / "am" / "final.mdl").read_bytes(),
            b"fixture model bytes",
        )
        setup_assets._verify_vosk_tree(archive_path, staging, entry)

    def test_rejects_traversal_absolute_backslash_and_symlink_members(self) -> None:
        cases = {
            "traversal": lambda z: z.writestr("../escaped.txt", b"bad"),
            "absolute": lambda z: z.writestr("/escaped.txt", b"bad"),
            "backslash": lambda z: self._write_backslash_member(z),
            "dotdot": lambda z: z.writestr(f"{self.model_directory}/../escaped.txt", b"bad"),
            "symlink": lambda z: self._write_symlink(z),
        }
        for name, writer in cases.items():
            with self.subTest(name=name):
                path, _payload = self._write_zip(f"{name}.zip", writer)
                with zipfile.ZipFile(path) as archive:
                    with self.assertRaises(setup_assets.AssetVerificationError):
                        setup_assets._zip_members(archive, {"model_directory": self.model_directory})

    def _write_backslash_member(self, archive: zipfile.ZipFile) -> None:
        # ZipInfo normalizes backslashes on Windows when it is constructed from
        # a string. Mutate the object after construction so the fixture really
        # writes a backslash byte into both ZIP headers on every platform.
        raw_name = f"{self.model_directory}\\escaped.txt"
        info = zipfile.ZipInfo(f"{self.model_directory}/escaped.txt")
        info.filename = raw_name
        info.orig_filename = raw_name
        archive.writestr(info, b"bad")

    @staticmethod
    def _write_symlink(archive: zipfile.ZipFile) -> None:
        info = zipfile.ZipInfo("vosk-model-small-test/link")
        info.create_system = 3
        info.external_attr = (stat.S_IFLNK | 0o777) << 16
        archive.writestr(info, "../outside")

    def test_rejects_compression_bombs_case_collisions_and_member_limits(self) -> None:
        bomb, _ = self._write_zip(
            "bomb.zip",
            lambda z: z.writestr(f"{self.model_directory}/compressed.txt", b"A" * 200_000),
        )
        with zipfile.ZipFile(bomb) as archive:
            with self.assertRaisesRegex(setup_assets.AssetVerificationError, "compression-ratio"):
                setup_assets._zip_members(archive, {"model_directory": self.model_directory})

        collision, _ = self._write_zip(
            "collision.zip",
            lambda z: (
                z.writestr(f"{self.model_directory}/conf/Name.txt", b"one"),
                z.writestr(f"{self.model_directory}/conf/name.txt", b"two"),
            ),
        )
        with zipfile.ZipFile(collision) as archive:
            with self.assertRaisesRegex(setup_assets.AssetVerificationError, "case-colliding"):
                setup_assets._zip_members(archive, {"model_directory": self.model_directory})

        limited, _ = self._write_zip(
            "limited.zip", lambda z: z.writestr(f"{self.model_directory}/extra.txt", b"extra")
        )
        with zipfile.ZipFile(limited) as archive, patch.object(setup_assets, "MAX_ZIP_MEMBERS", 1):
            with self.assertRaisesRegex(setup_assets.AssetVerificationError, "member-count"):
                setup_assets._zip_members(archive, {"model_directory": self.model_directory})

        oversized, _ = self._write_zip(
            "oversized.zip", lambda z: z.writestr(f"{self.model_directory}/extra.bin", b"x" * 64)
        )
        with zipfile.ZipFile(oversized) as archive, patch.object(
            setup_assets, "MAX_ZIP_MEMBER_BYTES", 20
        ):
            with self.assertRaisesRegex(setup_assets.AssetVerificationError, "per-file"):
                setup_assets._zip_members(archive, {"model_directory": self.model_directory})

    def test_safe_extractor_rejects_bad_hash_before_writing(self) -> None:
        archive_path, payload = self._write_zip("tampered.zip")
        entry = self._entry_for(payload)
        entry["sha256"] = "0" * 64
        staging = self.root / "empty-stage"
        staging.mkdir()

        with self.assertRaisesRegex(setup_assets.AssetVerificationError, "SHA-256"):
            setup_assets.safe_extract_vosk_zip(archive_path, staging, entry)
        self.assertEqual(list(staging.iterdir()), [])


class PiperSetTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.manifest = _active_manifest()
        self.voice_dir = self.root / "piper-voices"
        self.entries: list[dict] = []
        for entry in self.manifest["assets"]:
            if entry["kind"] != "piper_file":
                continue
            payload = _piper_payload(entry)
            entry["size_bytes"] = len(payload)
            entry["sha256"] = hashlib.sha256(payload).hexdigest()
            _set_test_upstream_metadata(entry, entry["sha256"], len(payload))
            self.voice_dir.mkdir(exist_ok=True)
            (self.voice_dir / entry["install_filename"]).write_bytes(payload)
            self.entries.append(entry)

    def test_valid_two_voice_model_config_and_card_sets(self) -> None:
        setup_assets.validate_manifest_data(self.manifest)
        setup_assets.validate_piper_set(self.voice_dir, self.entries)
        self.assertTrue((self.voice_dir / "ru_RU-denis-medium.MODEL_CARD").is_file())
        self.assertTrue((self.voice_dir / "en_US-joe-medium.MODEL_CARD").is_file())

    def test_missing_card_invalid_metadata_and_unexpected_files_are_rejected(self) -> None:
        ru_card = self.voice_dir / "ru_RU-denis-medium.MODEL_CARD"
        ru_card.unlink()
        with self.assertRaisesRegex(setup_assets.AssetVerificationError, "exactly the six"):
            setup_assets.validate_piper_set(self.voice_dir, self.entries)

        ru_card.write_text("## Dataset\n", encoding="utf-8")
        card_entry = next(entry for entry in self.entries if entry["id"] == "piper_ru_card")
        card_entry["size_bytes"] = ru_card.stat().st_size
        card_entry["sha256"] = hashlib.sha256(ru_card.read_bytes()).hexdigest()
        _set_test_upstream_metadata(card_entry, card_entry["sha256"], card_entry["size_bytes"])
        with self.assertRaisesRegex(setup_assets.AssetVerificationError, "Training section"):
            setup_assets.validate_piper_set(self.voice_dir, self.entries)

        ru_card.write_bytes(_piper_payload(card_entry))
        card_entry["size_bytes"] = ru_card.stat().st_size
        card_entry["sha256"] = hashlib.sha256(ru_card.read_bytes()).hexdigest()
        _set_test_upstream_metadata(card_entry, card_entry["sha256"], card_entry["size_bytes"])
        extra = self.voice_dir / "unexpected.onnx"
        extra.write_bytes(b"extra")
        with self.assertRaisesRegex(setup_assets.AssetVerificationError, "exactly the six"):
            setup_assets.validate_piper_set(self.voice_dir, self.entries)

    def test_complete_piper_set_is_installed_from_verified_cache_as_one_directory(self) -> None:
        manifest = setup_assets.validate_manifest_data(self.manifest)
        assets_root = self.root / "assets"
        cache_root = self.root / ".asset-cache"
        cache_root.mkdir()
        for entry in manifest["assets"]:
            if entry["kind"] != "piper_file":
                continue
            cache = setup_assets._asset_cache_path(entry, cache_root)
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_bytes(_piper_payload(entry))
        with patch.object(setup_assets, "_open_response", side_effect=AssertionError("network used")):
            setup_assets.get_voices(manifest, assets_root, cache_root)

        installed = assets_root / "piper-voices"
        setup_assets.validate_piper_set(installed, setup_assets._manifest_entries(manifest, "piper_file"))
        self.assertEqual(len(list(installed.iterdir())), 6)

    def test_failed_piper_replacement_preserves_previous_directory(self) -> None:
        manifest = setup_assets.validate_manifest_data(self.manifest)
        assets_root = self.root / "assets"
        cache_root = self.root / ".asset-cache"
        target = assets_root / "piper-voices"
        target.mkdir(parents=True)
        (target / "user-kept.txt").write_text("preserve", encoding="utf-8")
        # One locked cache item is corrupt; failure must happen before the old set moves.
        first = setup_assets._manifest_entries(manifest, "piper_file")[0]
        cache = setup_assets._asset_cache_path(first, cache_root)
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_bytes(b"wrong")
        with (
            patch.object(setup_assets, "_open_response", side_effect=urllib.error.URLError("offline")),
            patch.object(setup_assets.time, "sleep", Mock()),
        ):
            with self.assertRaises(setup_assets.AssetError):
                setup_assets.get_voices(manifest, assets_root, cache_root)
        self.assertEqual((target / "user-kept.txt").read_text(encoding="utf-8"), "preserve")


class AssetCliAndOfflineVerificationTests(unittest.TestCase):
    def test_verify_cli_fails_closed_without_network_when_lock_is_bootstrap_blocked(self) -> None:
        stderr = io.StringIO()
        manifest = setup_assets.load_manifest()
        with (
            patch.object(setup_assets, "load_manifest", return_value=manifest),
            patch.object(setup_assets, "_open_response", side_effect=AssertionError("network used")),
            redirect_stderr(stderr),
        ):
            result = setup_assets.main(["--verify"])
        self.assertEqual(result, 2)
        self.assertIn("future-dated", stderr.getvalue())
        self.assertNotIn("network used", stderr.getvalue())

    def test_verify_cli_checks_fixture_assets_offline_without_downloading(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = _populate_assets(_active_manifest(), root / "assets", root / ".asset-cache")
            lock_path = _write_manifest(root / "assets.lock.json", manifest)
            stdout = io.StringIO()
            with (
                patch.object(setup_assets, "LOCK_PATH", lock_path),
                patch.object(setup_assets, "ASSETS_PATH", root / "assets"),
                patch.object(setup_assets, "CACHE_PATH", root / ".asset-cache"),
                patch.object(setup_assets, "_open_response", side_effect=AssertionError("network used")),
                redirect_stdout(stdout),
            ):
                result = setup_assets.main(["--verify"])

        self.assertEqual(result, 0)
        self.assertIn("verified offline", stdout.getvalue())
        with self.assertRaises(setup_assets.AssetDistributionNotApprovedError):
            setup_assets.require_distribution_approval(manifest)

    def test_cli_rejects_mutually_exclusive_asset_modes(self) -> None:
        with redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as raised:
                setup_assets.main(["--verify", "--piper"])
        self.assertEqual(raised.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
