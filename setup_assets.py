#!/usr/bin/env python3
"""Acquire and verify the locked offline Vosk and Piper voice assets.

Normal use (only after verified pins are activated in ``assets.lock.json``):

    python setup_assets.py            # download/install the complete voice set
    python setup_assets.py --vosk     # only the two Vosk archives/models
    python setup_assets.py --piper    # only both Piper model/config/card sets
    python setup_assets.py --verify   # offline verification; never downloads

The checked-in lock stays blocked until provenance data is independently
verified and the separate voice redistribution reviews are complete. Even an
active lock would pin only byte identities; release packaging must also pass
``require_distribution_approval()``. This setup path is for explicit local
retrieval/verification and never runs implicitly at application startup.
"""
from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import os
import re
import shutil
import stat
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
import zipfile
import zlib
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, BinaryIO, Callable, Mapping, Sequence

ROOT = Path(__file__).resolve().parent
LOCK_PATH = ROOT / "assets.lock.json"
ASSETS_PATH = ROOT / "assets"
CACHE_PATH = ROOT / ".asset-cache"

SCHEMA_VERSION = 4
REDISTRIBUTION_STATUSES = frozenset({
    "permissive", "conditional", "restricted", "unknown", "requires_maintainer_review",
})
PIPER_VOICES = frozenset({"ru_RU-denis-medium", "en_US-joe-medium"})
VOSK_PROJECT_PIN_BASIS = "project_pin_from_two_independent_canonical_downloads"
PIPER_PIN_BASES = frozenset({
    "huggingface_content_sha256_match",
    "project_measured_at_immutable_revision",
})
MAX_MANIFEST_BYTES = 2 * 1024 * 1024
MAX_DOWNLOAD_BYTES = 1_000_000_000
MAX_VOSK_ARCHIVE_BYTES = 200_000_000
PIPER_ROLE_MAX_BYTES = {"model": 500_000_000, "config": 2_000_000, "card": 5_000_000}
DOWNLOAD_TIMEOUT_SECONDS = 45
DOWNLOAD_ATTEMPTS = 3
DOWNLOAD_CHUNK_BYTES = 1024 * 1024

MAX_ZIP_MEMBERS = 20_000
MAX_ZIP_MEMBER_BYTES = 512 * 1024 * 1024
MAX_ZIP_TOTAL_BYTES = 1024 * 1024 * 1024
MAX_ZIP_COMPRESSION_RATIO = 250
MAX_ZIP_PATH_LENGTH = 1024
MAX_ZIP_PATH_DEPTH = 32

PIPER_REPOSITORY = "https://huggingface.co/rhasspy/piper-voices"
PIPER_METADATA_API_BASE = "https://huggingface.co/api/models/rhasspy/piper-voices"
VOSK_SPECS: dict[str, dict[str, str]] = {
    "vosk_ru_archive": {
        "kind": "vosk_archive",
        "source_url": "https://alphacephei.com/vosk/models/vosk-model-small-ru-0.22.zip",
        "filename": "vosk-model-small-ru-0.22.zip",
        "asset_directory": "vosk-ru",
        "model_directory": "vosk-model-small-ru-0.22",
    },
    "vosk_en_archive": {
        "kind": "vosk_archive",
        "source_url": "https://alphacephei.com/vosk/models/vosk-model-small-en-us-0.15.zip",
        "filename": "vosk-model-small-en-us-0.15.zip",
        "asset_directory": "vosk-en",
        "model_directory": "vosk-model-small-en-us-0.15",
    },
}
PIPER_SPECS: tuple[dict[str, str], ...] = (
    {
        "id": "piper_ru_model",
        "voice": "ru_RU-denis-medium",
        "role": "model",
        "repo_path": "ru/ru_RU/denis/medium/ru_RU-denis-medium.onnx",
        "filename": "ru_RU-denis-medium.onnx",
        "install_filename": "ru_RU-denis-medium.onnx",
    },
    {
        "id": "piper_ru_config",
        "voice": "ru_RU-denis-medium",
        "role": "config",
        "repo_path": "ru/ru_RU/denis/medium/ru_RU-denis-medium.onnx.json",
        "filename": "ru_RU-denis-medium.onnx.json",
        "install_filename": "ru_RU-denis-medium.onnx.json",
    },
    {
        "id": "piper_ru_card",
        "voice": "ru_RU-denis-medium",
        "role": "card",
        "repo_path": "ru/ru_RU/denis/medium/MODEL_CARD",
        "filename": "MODEL_CARD",
        "install_filename": "ru_RU-denis-medium.MODEL_CARD",
    },
    {
        "id": "piper_en_model",
        "voice": "en_US-joe-medium",
        "role": "model",
        "repo_path": "en/en_US/joe/medium/en_US-joe-medium.onnx",
        "filename": "en_US-joe-medium.onnx",
        "install_filename": "en_US-joe-medium.onnx",
    },
    {
        "id": "piper_en_config",
        "voice": "en_US-joe-medium",
        "role": "config",
        "repo_path": "en/en_US/joe/medium/en_US-joe-medium.onnx.json",
        "filename": "en_US-joe-medium.onnx.json",
        "install_filename": "en_US-joe-medium.onnx.json",
    },
    {
        "id": "piper_en_card",
        "voice": "en_US-joe-medium",
        "role": "card",
        "repo_path": "en/en_US/joe/medium/MODEL_CARD",
        "filename": "MODEL_CARD",
        "install_filename": "en_US-joe-medium.MODEL_CARD",
    },
)
EXPECTED_ASSET_IDS = frozenset((*VOSK_SPECS, *(item["id"] for item in PIPER_SPECS)))


class AssetError(RuntimeError):
    """Base class for manifest, acquisition, and verification failures."""


class AssetManifestError(AssetError):
    """The lock is malformed, incomplete, or does not match the supported schema."""


class AssetLockNotReadyError(AssetError):
    """The lock is blocked pending provenance verification and maintainer review."""


class AssetDistributionNotApprovedError(AssetError):
    """One or more voice asset redistribution decisions are not approved."""


class AssetVerificationError(AssetError):
    """A cached, downloaded, extracted, or installed asset failed validation."""


class _RetryableDownloadError(Exception):
    """A transient network failure for which a fresh bounded attempt is safe."""


@dataclass(frozen=True)
class _ZipMember:
    info: zipfile.ZipInfo
    parts: tuple[str, ...]
    is_directory: bool


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"non-standard JSON constant: {value}")


def _decode_json(data: bytes, description: str) -> Any:
    try:
        text = data.decode("utf-8")
        return json.loads(
            text,
            object_pairs_hook=_reject_duplicate_keys,
            parse_constant=_reject_json_constant,
        )
    except (UnicodeError, json.JSONDecodeError, ValueError) as error:
        raise AssetVerificationError(f"{description} is not strict UTF-8 JSON") from error


def _expect_keys(value: Mapping[str, Any], expected: set[str], description: str) -> None:
    actual = set(value)
    if actual != expected:
        missing = sorted(expected - actual)
        unknown = sorted(actual - expected)
        details: list[str] = []
        if missing:
            details.append("missing " + ", ".join(missing))
        if unknown:
            details.append("unknown " + ", ".join(unknown))
        raise AssetManifestError(f"{description} has invalid fields ({'; '.join(details)})")


def _is_positive_int(value: Any) -> bool:
    return type(value) is int and value > 0


def _is_sha256(value: Any) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _is_safe_basename(value: Any) -> bool:
    return (
        isinstance(value, str)
        and bool(value)
        and value not in {".", ".."}
        and "/" not in value
        and "\\" not in value
        and ":" not in value
        and "\x00" not in value
        and _safe_windows_basename(value)
    )


def _safe_windows_basename(value: str) -> bool:
    """Reject path syntax and Windows special names for cross-platform installs."""
    if value.rstrip(" .") != value or any(ord(char) < 32 for char in value):
        return False
    if any(char in '<>"|?*' for char in value):
        return False
    stem = value.split(".", 1)[0].upper()
    if stem in {"CON", "PRN", "AUX", "NUL"}:
        return False
    if re.fullmatch(r"(?:COM|LPT)[1-9]", stem):
        return False
    return True


def _validate_host_list(
    value: Any,
    *,
    source_host: str,
    namespaces: tuple[str, ...],
    description: str,
    allow_empty: bool = False,
) -> list[str]:
    if not isinstance(value, list) or (not value and not allow_empty):
        raise AssetManifestError(f"{description} must be a non-empty host list")
    hosts: list[str] = []
    for host in value:
        if (
            not isinstance(host, str)
            or not host
            or host != host.lower()
            or host.endswith(".")
            or "*" in host
            or "/" in host
            or ":" in host
            or "@" in host
        ):
            raise AssetManifestError(f"{description} contains an invalid hostname")
        if not any(host == namespace or host.endswith("." + namespace) for namespace in namespaces):
            raise AssetManifestError(f"{description} contains a host outside the canonical publisher domains")
        if host in hosts:
            raise AssetManifestError(f"{description} contains a duplicate hostname")
        hosts.append(host)
    if source_host not in hosts:
        raise AssetManifestError(f"{description} must include its canonical source host")
    return hosts


def _parse_https_url(
    url: Any,
    allowed_hosts: Sequence[str],
    description: str,
    *,
    allow_query: bool,
) -> urllib.parse.SplitResult:
    if not isinstance(url, str) or not url or any(ord(char) < 32 for char in url):
        raise AssetManifestError(f"{description} must be an HTTPS URL")
    try:
        parsed = urllib.parse.urlsplit(url)
        port = parsed.port
    except ValueError as error:
        raise AssetManifestError(f"{description} is malformed") from error
    if (
        parsed.scheme != "https"
        or not parsed.hostname
        or parsed.username is not None
        or parsed.password is not None
        or port not in (None, 443)
        or parsed.fragment
        or (parsed.query and not allow_query)
        or parsed.hostname.lower() not in allowed_hosts
    ):
        raise AssetManifestError(f"{description} must use HTTPS on an explicitly allowed publisher host")
    return parsed


def _validate_vosk_entry(entry: Mapping[str, Any], state: str) -> None:
    expected = VOSK_SPECS[entry.get("id", "")]
    keys = {
        "id", "kind", "source_url", "allowed_hosts", "filename", "sha256",
        "size_bytes", "max_bytes", "asset_directory", "model_directory", "pin_basis",
        "publisher_checksum_url", "clean_downloads", "download_evidence", "contents_validated",
    }
    _expect_keys(entry, keys, f"asset {entry.get('id', '<unknown>')}")
    if entry["kind"] != expected["kind"] or entry["source_url"] != expected["source_url"]:
        raise AssetManifestError(f"{entry['id']} is not the canonical Vosk archive source")
    if entry["filename"] != expected["filename"] or entry["asset_directory"] != expected["asset_directory"]:
        raise AssetManifestError(f"{entry['id']} has an unexpected archive or install path")
    if not _is_positive_int(entry["max_bytes"]) or entry["max_bytes"] > MAX_VOSK_ARCHIVE_BYTES:
        raise AssetManifestError(f"{entry['id']} has an invalid Vosk archive download bound")
    host = urllib.parse.urlsplit(expected["source_url"]).hostname
    if host is None:
        raise AssetManifestError(f"{entry['id']} has no canonical hostname")
    hosts = _validate_host_list(
        entry["allowed_hosts"], source_host=host, namespaces=("alphacephei.com",),
        description=f"{entry['id']} allowed_hosts",
    )
    _parse_https_url(entry["source_url"], hosts, f"{entry['id']} source_url", allow_query=False)

    if state == "bootstrap-blocked":
        if any(entry[field] is not None for field in (
            "sha256", "size_bytes", "model_directory", "pin_basis",
            "publisher_checksum_url", "clean_downloads", "download_evidence",
        )) or entry["contents_validated"] is not False:
            raise AssetManifestError(f"{entry['id']} must not contain an unverified active pin")
        return

    if not _is_sha256(entry["sha256"]) or not _is_positive_int(entry["size_bytes"]):
        raise AssetManifestError(f"{entry['id']} requires a lowercase SHA-256 and exact positive byte size")
    if entry["size_bytes"] > entry["max_bytes"]:
        raise AssetManifestError(f"{entry['id']} exceeds its declared download bound")
    if (
        not _is_safe_basename(entry["model_directory"])
        or entry["model_directory"] != expected["model_directory"]
    ):
        raise AssetManifestError(f"{entry['id']} has an unexpected Vosk model directory name")
    if entry["contents_validated"] is not True:
        raise AssetManifestError(f"{entry['id']} archive contents must be explicitly validated before activation")
    if entry["pin_basis"] == VOSK_PROJECT_PIN_BASIS:
        evidence = entry["download_evidence"]
        if (
            entry["publisher_checksum_url"] is not None
            or entry["clean_downloads"] != 2
            or not isinstance(evidence, list)
            or len(evidence) != 2
        ):
            raise AssetManifestError(f"{entry['id']} project-owned pins require two matching clean downloads")
        for item in evidence:
            if (
                not isinstance(item, dict)
                or set(item) != {"sha256", "size_bytes"}
                or not _is_sha256(item["sha256"])
                or not _is_positive_int(item["size_bytes"])
                or item["sha256"] != entry["sha256"]
                or item["size_bytes"] != entry["size_bytes"]
            ):
                raise AssetManifestError(f"{entry['id']} clean-download evidence must match the locked bytes")
    elif entry["pin_basis"] == "publisher_checksum":
        if (
            entry["clean_downloads"] is not None
            or entry["download_evidence"] is not None
            or not isinstance(entry["publisher_checksum_url"], str)
        ):
            raise AssetManifestError(f"{entry['id']} publisher pins require a checksum source URL")
        _parse_https_url(
            entry["publisher_checksum_url"], hosts,
            f"{entry['id']} publisher_checksum_url", allow_query=False,
        )
    else:
        raise AssetManifestError(f"{entry['id']} has an unsupported digest provenance")


def _validate_piper_entry(entry: Mapping[str, Any], state: str) -> str | None:
    spec_by_id = {item["id"]: item for item in PIPER_SPECS}
    spec = spec_by_id[entry.get("id", "")]
    keys = {
        "id", "kind", "repository", "repo_commit", "repo_path", "source_url",
        "allowed_hosts", "filename", "install_filename", "voice", "role", "sha256",
        "size_bytes", "max_bytes", "pin_basis", "upstream_sha256", "upstream_size_bytes",
        "upstream_storage", "upstream_lfs_oid", "upstream_xet_hash", "upstream_git_blob_id",
        "upstream_metadata_source",
    }
    _expect_keys(entry, keys, f"asset {entry.get('id', '<unknown>')}")
    if (
        entry["kind"] != "piper_file"
        or entry["repository"] != PIPER_REPOSITORY
        or entry["repo_path"] != spec["repo_path"]
        or entry["filename"] != spec["filename"]
        or entry["install_filename"] != spec["install_filename"]
        or entry["voice"] != spec["voice"]
        or entry["role"] != spec["role"]
    ):
        raise AssetManifestError(f"{entry['id']} does not match the selected Piper voice file")
    if not _is_safe_basename(entry["filename"]) or not _is_safe_basename(entry["install_filename"]):
        raise AssetManifestError(f"{entry['id']} has an unsafe filename")
    role_limit = PIPER_ROLE_MAX_BYTES[spec["role"]]
    if not _is_positive_int(entry["max_bytes"]) or entry["max_bytes"] > role_limit:
        raise AssetManifestError(f"{entry['id']} has an invalid Piper {spec['role']} download bound")

    if state == "bootstrap-blocked":
        if (
            entry["repo_commit"] is not None
            or entry["source_url"] is not None
            or entry["allowed_hosts"] != []
            or entry["sha256"] is not None
            or entry["size_bytes"] is not None
            or entry["pin_basis"] is not None
            or entry["upstream_sha256"] is not None
            or entry["upstream_size_bytes"] is not None
            or entry["upstream_storage"] is not None
            or entry["upstream_lfs_oid"] is not None
            or entry["upstream_xet_hash"] is not None
            or entry["upstream_git_blob_id"] is not None
            or entry["upstream_metadata_source"] is not None
        ):
            raise AssetManifestError(f"{entry['id']} must not contain an unverified Piper pin")
        return None

    commit = entry["repo_commit"]
    if not isinstance(commit, str) or re.fullmatch(r"[0-9a-f]{40}", commit) is None:
        raise AssetManifestError(f"{entry['id']} requires a full immutable Piper repository commit")
    if not _is_sha256(entry["sha256"]) or not _is_positive_int(entry["size_bytes"]):
        raise AssetManifestError(f"{entry['id']} requires a lowercase SHA-256 and exact positive byte size")
    if entry["size_bytes"] > entry["max_bytes"]:
        raise AssetManifestError(f"{entry['id']} exceeds its declared download bound")
    pin_basis = entry["pin_basis"]
    if not isinstance(pin_basis, str) or pin_basis not in PIPER_PIN_BASES:
        raise AssetManifestError(f"{entry['id']} has an unsupported Piper digest provenance")
    upstream_sha = entry["upstream_sha256"]
    upstream_size = entry["upstream_size_bytes"]
    if upstream_sha is not None and (
        not _is_sha256(upstream_sha) or upstream_sha != entry["sha256"]
    ):
        raise AssetManifestError(f"{entry['id']} does not match the upstream content SHA-256 metadata")
    if upstream_size is not None and (
        not _is_positive_int(upstream_size) or upstream_size != entry["size_bytes"]
    ):
        raise AssetManifestError(f"{entry['id']} does not match the upstream content size metadata")
    if pin_basis == "huggingface_content_sha256_match" and upstream_sha is None:
        raise AssetManifestError(f"{entry['id']} must have an upstream SHA-256 for that digest basis")
    if pin_basis == "project_measured_at_immutable_revision" and upstream_sha is not None:
        raise AssetManifestError(f"{entry['id']} has an upstream SHA-256 but does not record its match")

    if not isinstance(entry["upstream_storage"], str) or entry["upstream_storage"] not in {"git-lfs", "xet", "git-blob", "unknown"}:
        raise AssetManifestError(f"{entry['id']} must record the observed upstream storage mechanism")
    lfs_oid = entry["upstream_lfs_oid"]
    if lfs_oid is not None and (
        not isinstance(lfs_oid, str)
        or re.fullmatch(r"(?:sha256:)?[0-9a-f]{64}", lfs_oid) is None
    ):
        raise AssetManifestError(f"{entry['id']} has malformed upstream Git LFS object metadata")
    if upstream_sha is not None and lfs_oid is not None:
        normalized_lfs_oid = lfs_oid.removeprefix("sha256:")
        if normalized_lfs_oid != upstream_sha:
            raise AssetManifestError(f"{entry['id']} LFS object ID conflicts with the recorded upstream SHA-256")
    xet_hash = entry["upstream_xet_hash"]
    if xet_hash is not None and (
        not isinstance(xet_hash, str)
        or not xet_hash
        or len(xet_hash) > 256
        or any(ord(char) < 32 for char in xet_hash)
    ):
        raise AssetManifestError(f"{entry['id']} has malformed upstream Xet metadata")
    git_blob_id = entry["upstream_git_blob_id"]
    if git_blob_id is not None and (
        not isinstance(git_blob_id, str)
        or re.fullmatch(r"[0-9a-f]{40,64}", git_blob_id) is None
    ):
        raise AssetManifestError(f"{entry['id']} has malformed upstream Git blob metadata")
    expected_metadata_url = f"{PIPER_METADATA_API_BASE}/revision/{commit}?blobs=true&files_metadata=true"
    if entry["upstream_metadata_source"] != expected_metadata_url:
        raise AssetManifestError(f"{entry['id']} must identify its exact-revision Hub metadata source")
    _parse_https_url(
        entry["upstream_metadata_source"], ["huggingface.co"],
        f"{entry['id']} upstream_metadata_source", allow_query=True,
    )

    canonical_url = f"{PIPER_REPOSITORY}/resolve/{commit}/{spec['repo_path']}"
    if entry["source_url"] != canonical_url:
        raise AssetManifestError(f"{entry['id']} must use the exact-revision canonical Piper URL")
    hosts = _validate_host_list(
        entry["allowed_hosts"], source_host="huggingface.co",
        namespaces=("huggingface.co", "hf.co"),
        description=f"{entry['id']} allowed_hosts",
    )
    _parse_https_url(entry["source_url"], hosts, f"{entry['id']} source_url", allow_query=False)
    return commit


def _validate_distribution_policy(
    policy: Any, subject: str, evidence_hosts: Sequence[str]
) -> None:
    if not isinstance(policy, dict):
        raise AssetManifestError(f"distribution policy for {subject} must be an object")
    _expect_keys(
        policy,
        {"status", "distribution_approved", "evidence_urls", "review_record"},
        f"distribution policy for {subject}",
    )
    status = policy["status"]
    if not isinstance(status, str) or status not in REDISTRIBUTION_STATUSES:
        raise AssetManifestError(f"{subject} has an unsupported redistribution status")
    if type(policy["distribution_approved"]) is not bool:
        raise AssetManifestError(f"{subject} distribution_approved must be a boolean")
    evidence_urls = policy["evidence_urls"]
    if not isinstance(evidence_urls, list) or not evidence_urls or len(evidence_urls) > 100:
        raise AssetManifestError(f"{subject} redistribution evidence must be a non-empty URL list")
    for index, url in enumerate(evidence_urls, 1):
        _parse_https_url(
            url, evidence_hosts,
            f"{subject} evidence URL {index}", allow_query=False,
        )

    review = policy["review_record"]
    if review is not None:
        if not isinstance(review, dict):
            raise AssetManifestError(f"{subject} review record must be an object or null")
        _expect_keys(
            review,
            {"reviewed_on_utc", "evidence_urls", "decision_note", "residual_risk_accepted"},
            f"{subject} redistribution review record",
        )
        reviewed_on = review["reviewed_on_utc"]
        if not isinstance(reviewed_on, str) or re.fullmatch(r"\d{4}-\d{2}-\d{2}", reviewed_on) is None:
            raise AssetManifestError(f"{subject} review date must be an ISO UTC calendar date")
        try:
            date.fromisoformat(reviewed_on)
        except ValueError as error:
            raise AssetManifestError(f"{subject} review date is invalid") from error
        review_urls = review["evidence_urls"]
        if not isinstance(review_urls, list) or not review_urls or len(review_urls) > 100:
            raise AssetManifestError(f"{subject} review record must reference evidence URLs")
        for index, url in enumerate(review_urls, 1):
            _parse_https_url(
                url, evidence_hosts,
                f"{subject} review evidence URL {index}", allow_query=False,
            )
        note = review["decision_note"]
        if (
            not isinstance(note, str)
            or not note.strip()
            or len(note) > 4000
            or any(ord(char) < 32 and char not in "\n\t" for char in note)
        ):
            raise AssetManifestError(f"{subject} review decision note is empty or invalid")
        if type(review["residual_risk_accepted"]) is not bool:
            raise AssetManifestError(f"{subject} residual-risk acceptance must be an explicit boolean")
    if policy["distribution_approved"] is True and (
        status not in {"permissive", "conditional"} or review is None
    ):
        raise AssetManifestError(
            f"{subject} cannot be approved without an explicit review record and an approvable status"
        )
    if (
        policy["distribution_approved"] is True
        and status == "conditional"
        and review["residual_risk_accepted"] is not True
    ):
        raise AssetManifestError(
            f"{subject} conditional approval requires explicit residual-risk acceptance"
        )


def _validate_redistribution_policy(value: Any) -> None:
    if not isinstance(value, dict) or set(value) != PIPER_VOICES:
        raise AssetManifestError("manifest redistribution_policy must cover exactly the two selected Piper voices")
    for voice, policy in value.items():
        _validate_distribution_policy(policy, voice, ["github.com", "huggingface.co"])


def _validate_vosk_distribution_policy(value: Any) -> None:
    _validate_distribution_policy(
        value,
        "Vosk models",
        ["github.com", "alphacephei.com"],
    )


def validate_manifest_data(value: Any) -> dict[str, Any]:
    """Validate the complete, versioned lock, including its deliberately blocked state."""
    if not isinstance(value, dict):
        raise AssetManifestError("assets.lock.json root must be an object")
    _expect_keys(
        value,
        {"schema_version", "state", "blocker", "redistribution_policy", "vosk_distribution_policy", "assets"},
        "manifest",
    )
    if type(value["schema_version"]) is not int or value["schema_version"] != SCHEMA_VERSION:
        raise AssetManifestError(f"unsupported asset-lock schema version: {value['schema_version']!r}")
    state = value["state"]
    if not isinstance(state, str) or state not in {"active", "bootstrap-blocked"}:
        raise AssetManifestError("manifest state must be 'active' or 'bootstrap-blocked'")
    if state == "bootstrap-blocked":
        if not isinstance(value["blocker"], str) or not value["blocker"].strip():
            raise AssetManifestError("a blocked manifest must explain its bootstrap blocker")
    elif value["blocker"] is not None:
        raise AssetManifestError("an active manifest must set blocker to null")
    _validate_redistribution_policy(value["redistribution_policy"])
    _validate_vosk_distribution_policy(value["vosk_distribution_policy"])
    assets = value["assets"]
    if not isinstance(assets, list) or len(assets) != len(EXPECTED_ASSET_IDS):
        raise AssetManifestError(f"manifest must contain exactly {len(EXPECTED_ASSET_IDS)} asset records")
    seen: set[str] = set()
    piper_commits: set[str] = set()
    for entry in assets:
        if not isinstance(entry, dict):
            raise AssetManifestError("every asset record must be an object")
        asset_id = entry.get("id")
        if not isinstance(asset_id, str) or asset_id not in EXPECTED_ASSET_IDS:
            raise AssetManifestError(f"unexpected asset identifier: {asset_id!r}")
        if asset_id in seen:
            raise AssetManifestError(f"duplicate asset identifier: {asset_id}")
        seen.add(asset_id)
        if asset_id in VOSK_SPECS:
            _validate_vosk_entry(entry, state)
        else:
            commit = _validate_piper_entry(entry, state)
            if commit is not None:
                piper_commits.add(commit)
    if seen != EXPECTED_ASSET_IDS:
        raise AssetManifestError("manifest is missing one or more required voice assets")
    if state == "active" and len(piper_commits) != 1:
        raise AssetManifestError("all six Piper files must be pinned to one immutable repository commit")
    return value


def load_manifest(path: Path | str | None = None) -> dict[str, Any]:
    """Load JSON with duplicate-key rejection and validate the full lock schema."""
    manifest_path = LOCK_PATH if path is None else Path(path)
    try:
        if manifest_path.stat().st_size > MAX_MANIFEST_BYTES:
            raise AssetManifestError("assets.lock.json exceeds the manifest size limit")
        raw = manifest_path.read_bytes()
    except OSError as error:
        raise AssetManifestError(f"could not read asset lock: {error}") from error
    try:
        value = json.loads(
            raw.decode("utf-8"),
            object_pairs_hook=_reject_duplicate_keys,
            parse_constant=_reject_json_constant,
        )
    except (UnicodeError, json.JSONDecodeError, ValueError) as error:
        raise AssetManifestError("assets.lock.json is not strict UTF-8 JSON") from error
    return validate_manifest_data(value)


def _require_active(manifest: Mapping[str, Any]) -> None:
    if manifest["state"] != "active":
        raise AssetLockNotReadyError(str(manifest["blocker"]))


def require_distribution_approval(manifest: Mapping[str, Any] | None = None) -> None:
    """Fail release packaging unless the lock and all voice assets have approval.

    The lock must be technically active, then Vosk and both Piper voices need
    explicit reviewed approval. Technical ``verify_assets`` deliberately does
    not call this function: byte identity and redistribution are separate gates.
    """
    actual_manifest = load_manifest() if manifest is None else validate_manifest_data(manifest)
    _require_active(actual_manifest)
    blocked: list[str] = []
    policies = [
        (voice, actual_manifest["redistribution_policy"][voice])
        for voice in sorted(PIPER_VOICES)
    ]
    policies.append(("Vosk models", actual_manifest["vosk_distribution_policy"]))
    for subject, policy in policies:
        review = policy["review_record"]
        status_is_approvable = policy["status"] == "permissive" or (
            policy["status"] == "conditional"
            and isinstance(review, dict)
            and review.get("residual_risk_accepted") is True
        )
        if (
            not status_is_approvable
            or policy["distribution_approved"] is not True
            or review is None
        ):
            blocked.append(f"{subject} ({policy['status']})")
    if blocked:
        raise AssetDistributionNotApprovedError(
            "Release packaging is blocked until redistribution is explicitly reviewed and approved: "
            + ", ".join(blocked)
        )


def _manifest_entries(manifest: Mapping[str, Any], kind: str) -> list[dict[str, Any]]:
    return [entry for entry in manifest["assets"] if entry["kind"] == kind]


def _asset_cache_path(entry: Mapping[str, Any], cache_root: Path) -> Path:
    if entry["kind"] == "vosk_archive":
        return cache_root / "vosk" / f"{entry['id']}.zip"
    return cache_root / "piper" / f"{entry['id']}.asset"


def _validate_download_url(url: str, allowed_hosts: Sequence[str]) -> None:
    try:
        parsed = urllib.parse.urlsplit(url)
        port = parsed.port
    except ValueError as error:
        raise AssetVerificationError("download redirect URL is malformed") from error
    hostname = parsed.hostname.lower() if parsed.hostname else None
    if (
        parsed.scheme != "https"
        or hostname is None
        or hostname not in allowed_hosts
        or parsed.username is not None
        or parsed.password is not None
        or port not in (None, 443)
        or parsed.fragment
        or any(ord(char) < 32 for char in url)
    ):
        raise AssetVerificationError("download redirect left the HTTPS publisher-host allowlist")


class _HostCheckedRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Permit HTTPS redirects only to hosts recorded in the active lock."""

    max_redirections = 5
    max_repeats = 5

    def __init__(self, allowed_hosts: Sequence[str]) -> None:
        super().__init__()
        self._allowed_hosts = tuple(allowed_hosts)

    def redirect_request(
        self,
        request: urllib.request.Request,
        response: Any,
        code: int,
        message: str,
        headers: Any,
        new_url: str,
    ) -> urllib.request.Request | None:
        target = urllib.parse.urljoin(request.full_url, new_url)
        _validate_download_url(target, self._allowed_hosts)
        return super().redirect_request(request, response, code, message, headers, target)


def _open_response(entry: Mapping[str, Any], timeout: int = DOWNLOAD_TIMEOUT_SECONDS):
    allowed_hosts = entry["allowed_hosts"]
    _validate_download_url(entry["source_url"], allowed_hosts)
    request = urllib.request.Request(
        entry["source_url"],
        headers={
            "User-Agent": "JARVIS-locked-voice-assets/1",
            "Accept-Encoding": "identity",
        },
    )
    opener = urllib.request.build_opener(_HostCheckedRedirectHandler(allowed_hosts))
    return opener.open(request, timeout=timeout)


def _open_regular_file(path: Path, description: str) -> BinaryIO:
    if path.is_symlink():
        raise AssetVerificationError(f"refusing symlink {description}")
    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(path, flags)
    except OSError as error:
        raise AssetVerificationError(f"could not open regular {description}") from error
    try:
        if not stat.S_ISREG(os.fstat(descriptor).st_mode):
            raise AssetVerificationError(f"{description} is not a regular file")
        return os.fdopen(descriptor, "rb")
    except Exception:
        os.close(descriptor)
        raise


def verify_locked_file(path: Path | str, entry: Mapping[str, Any]) -> None:
    """Require an opened regular non-symlink file with the exact locked size and SHA-256."""
    file_path = Path(path)
    expected_size = entry["size_bytes"]
    expected_hash = entry["sha256"]
    try:
        with _open_regular_file(file_path, f"locked asset {file_path.name}") as source:
            actual_size = os.fstat(source.fileno()).st_size
            if actual_size != expected_size or actual_size > entry["max_bytes"]:
                raise AssetVerificationError(f"locked asset has an unexpected byte size: {file_path.name}")
            digest = hashlib.sha256()
            counted = 0
            while True:
                chunk = source.read(DOWNLOAD_CHUNK_BYTES)
                if not chunk:
                    break
                counted += len(chunk)
                if counted > expected_size or counted > entry["max_bytes"]:
                    raise AssetVerificationError(f"locked asset exceeds its byte limit: {file_path.name}")
                digest.update(chunk)
    except AssetError:
        raise
    except OSError as error:
        raise AssetVerificationError(f"could not read locked asset: {file_path.name}") from error
    if counted != expected_size or digest.hexdigest() != expected_hash:
        raise AssetVerificationError(f"locked asset SHA-256 mismatch: {file_path.name}")


def _file_matches_lock(path: Path, entry: Mapping[str, Any]) -> bool:
    try:
        verify_locked_file(path, entry)
    except AssetVerificationError:
        return False
    return True


def _retry_delay(attempt_number: int) -> float:
    return min(float(2 ** (attempt_number - 1)), 8.0)


def download_locked_file(
    entry: Mapping[str, Any],
    destination: Path | str,
    *,
    attempts: int = DOWNLOAD_ATTEMPTS,
    timeout: int = DOWNLOAD_TIMEOUT_SECONDS,
    sleep: Callable[[float], None] | None = None,
) -> bool:
    """Download to a unique same-directory temporary file and atomically replace on verify.

    Returns ``True`` for a new download and ``False`` when an exact verified
    cache file already exists. Existing bytes are preserved on every failure.
    """
    if not _is_positive_int(entry.get("size_bytes")) or not _is_sha256(entry.get("sha256")):
        raise AssetManifestError(f"{entry.get('id', 'asset')} has no active size/hash pin")
    if not _is_positive_int(attempts):
        raise ValueError("attempts must be a positive integer")
    if sleep is None:
        sleep = time.sleep
    dest = Path(destination)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_symlink():
        raise AssetVerificationError(f"refusing to use a symlink cache path: {dest.name}")
    if dest.exists():
        if not dest.is_file():
            raise AssetVerificationError(f"cache destination is not a regular file: {dest.name}")
        if _file_matches_lock(dest, entry):
            return False

    last_error: BaseException | None = None
    for attempt_number in range(1, attempts + 1):
        temporary_name: str | None = None
        try:
            descriptor, temporary_name = tempfile.mkstemp(
                prefix=f".{dest.name}.", suffix=".part", dir=dest.parent
            )
            digest = hashlib.sha256()
            received = 0
            with os.fdopen(descriptor, "wb") as output:
                with _open_response(entry, timeout=timeout) as response:
                    final_url = response.geturl()
                    _validate_download_url(final_url, entry["allowed_hosts"])
                    content_length = response.headers.get("Content-Length")
                    if content_length is not None:
                        if not content_length.isdigit() or int(content_length) != entry["size_bytes"]:
                            raise AssetVerificationError("server Content-Length differs from the locked byte size")
                    while True:
                        chunk = response.read(DOWNLOAD_CHUNK_BYTES)
                        if not chunk:
                            break
                        received += len(chunk)
                        if received > entry["size_bytes"] or received > entry["max_bytes"]:
                            raise AssetVerificationError("download exceeded its locked byte limit")
                        digest.update(chunk)
                        output.write(chunk)
                output.flush()
                os.fsync(output.fileno())
            if received != entry["size_bytes"]:
                raise _RetryableDownloadError("response ended before the locked byte count")
            if digest.hexdigest() != entry["sha256"]:
                raise AssetVerificationError("downloaded bytes do not match the locked SHA-256")
            os.replace(temporary_name, dest)
            temporary_name = None
            _fsync_directory(dest.parent)
            return True
        except urllib.error.HTTPError as error:
            status = error.code
            error.close()
            if status in {408, 425, 429} or 500 <= status <= 599:
                last_error = _RetryableDownloadError(f"HTTP {status}")
            else:
                raise AssetError(f"asset {entry['id']} request failed with HTTP {status}") from error
        except (urllib.error.URLError, TimeoutError, ConnectionError, http.client.IncompleteRead) as error:
            last_error = _RetryableDownloadError(type(error).__name__)
        except _RetryableDownloadError as error:
            last_error = error
        finally:
            if temporary_name is not None:
                try:
                    os.unlink(temporary_name)
                except FileNotFoundError:
                    pass
        if attempt_number < attempts:
            sleep(_retry_delay(attempt_number))
    reason = str(last_error) if last_error is not None else "unknown network failure"
    raise AssetError(
        f"asset {entry['id']} download failed after {attempts} bounded attempts ({reason})"
    ) from last_error


def _fsync_directory(directory: Path) -> None:
    if os.name == "nt":
        return
    try:
        descriptor = os.open(directory, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    except OSError:
        return
    try:
        os.fsync(descriptor)
    except OSError:
        pass
    finally:
        os.close(descriptor)


def _is_windows_safe_component(component: str) -> bool:
    if (
        not component
        or component in {".", ".."}
        or component.rstrip(" .") != component
        or any(ord(char) < 32 for char in component)
        or any(char in '<>:"|?*\\' for char in component)
    ):
        return False
    stem = component.split(".", 1)[0].upper()
    return stem not in {"CON", "PRN", "AUX", "NUL"} and re.fullmatch(r"(?:COM|LPT)[1-9]", stem) is None


def _zip_members(archive: zipfile.ZipFile, entry: Mapping[str, Any]) -> list[_ZipMember]:
    infos = archive.infolist()
    if not infos or len(infos) > MAX_ZIP_MEMBERS:
        raise AssetVerificationError("Vosk ZIP has no members or exceeds the member-count limit")
    root_name = entry["model_directory"]
    records: list[_ZipMember] = []
    node_kinds: dict[str, str] = {}
    spellings: dict[str, str] = {}
    explicit_entries: set[str] = set()
    total_uncompressed = 0

    for info in infos:
        raw_name = getattr(info, "orig_filename", info.filename)
        if not isinstance(raw_name, str) or not raw_name or "\x00" in raw_name or "\\" in raw_name:
            raise AssetVerificationError("Vosk ZIP contains an invalid member path")
        is_directory = info.is_dir()
        if raw_name.startswith("/") or len(raw_name) > MAX_ZIP_PATH_LENGTH:
            raise AssetVerificationError("Vosk ZIP contains an absolute or overlong member path")
        normalized_name = raw_name[:-1] if is_directory else raw_name
        parts = tuple(normalized_name.split("/"))
        if (
            not parts
            or len(parts) > MAX_ZIP_PATH_DEPTH
            or any(not _is_windows_safe_component(part) for part in parts)
            or parts[0] != root_name
            or (len(parts) == 1 and not is_directory)
        ):
            raise AssetVerificationError("Vosk ZIP member escapes or differs from its expected model root")

        if info.flag_bits & 0x1:
            raise AssetVerificationError("encrypted Vosk ZIP members are not supported")
        if info.compress_type not in {zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED}:
            raise AssetVerificationError("Vosk ZIP uses an unsupported compression method")
        file_type = stat.S_IFMT(info.external_attr >> 16)
        if file_type not in {0, stat.S_IFREG, stat.S_IFDIR}:
            raise AssetVerificationError("Vosk ZIP contains a link or special filesystem entry")
        if is_directory and file_type not in {0, stat.S_IFDIR}:
            raise AssetVerificationError("Vosk ZIP directory has an incompatible file type")
        if not is_directory and file_type == stat.S_IFDIR:
            raise AssetVerificationError("Vosk ZIP file has a directory file type")
        if info.file_size < 0 or info.compress_size < 0:
            raise AssetVerificationError("Vosk ZIP contains invalid member sizes")
        if is_directory and (info.file_size != 0 or info.compress_size != 0):
            raise AssetVerificationError("Vosk ZIP directory entries must not contain payload bytes")
        if info.file_size > MAX_ZIP_MEMBER_BYTES:
            raise AssetVerificationError("Vosk ZIP member exceeds the per-file uncompressed limit")
        if not is_directory:
            if info.file_size and (
                info.compress_size == 0
                or info.file_size / info.compress_size > MAX_ZIP_COMPRESSION_RATIO
            ):
                raise AssetVerificationError("Vosk ZIP member exceeds the compression-ratio limit")
            total_uncompressed += info.file_size
            if total_uncompressed > MAX_ZIP_TOTAL_BYTES:
                raise AssetVerificationError("Vosk ZIP exceeds the total uncompressed-size limit")

        for index in range(1, len(parts) + 1):
            current_parts = parts[:index]
            current = "/".join(current_parts)
            key = current.casefold()
            previous_spelling = spellings.get(key)
            if previous_spelling is not None and previous_spelling != current:
                raise AssetVerificationError("Vosk ZIP has case-colliding member paths")
            spellings[key] = current
            is_leaf = index == len(parts)
            node_kind = "directory" if not is_leaf or is_directory else "file"
            previous_kind = node_kinds.get(key)
            if previous_kind == "file" and node_kind == "directory":
                raise AssetVerificationError("Vosk ZIP file is also used as a parent directory")
            if previous_kind == "directory" and node_kind == "file":
                raise AssetVerificationError("Vosk ZIP directory is also used as a file")
            node_kinds[key] = node_kind
        entry_key = "/".join(parts).casefold()
        if entry_key in explicit_entries:
            raise AssetVerificationError("Vosk ZIP contains duplicate member paths")
        explicit_entries.add(entry_key)
        records.append(_ZipMember(info=info, parts=parts, is_directory=is_directory))

    required_model = (root_name, "am", "final.mdl")
    required_info = next((record.info for record in records if not record.is_directory and record.parts == required_model), None)
    if required_info is None or required_info.file_size <= 0:
        raise AssetVerificationError("Vosk ZIP is missing a non-empty am/final.mdl")
    return records


def inspect_vosk_zip(archive_path: Path | str, entry: Mapping[str, Any]) -> list[_ZipMember]:
    """Validate ZIP structure, paths, member types, sizes, ratios, and required model files."""
    try:
        with _open_regular_file(Path(archive_path), "Vosk ZIP archive") as source:
            with zipfile.ZipFile(source, "r") as archive:
                return _zip_members(archive, entry)
    except (OSError, zipfile.BadZipFile, NotImplementedError, RuntimeError, zlib.error) as error:
        if isinstance(error, AssetVerificationError):
            raise
        raise AssetVerificationError("Vosk archive is not a readable supported ZIP") from error


def _expected_tree(records: Sequence[_ZipMember]) -> tuple[set[str], set[str]]:
    expected_directories: set[str] = set()
    expected_files: set[str] = set()
    for record in records:
        for index in range(1, len(record.parts) + 1):
            path = "/".join(record.parts[:index])
            if index < len(record.parts) or record.is_directory:
                expected_directories.add(path)
            else:
                expected_files.add(path)
    return expected_directories, expected_files


def _hash_path(path: Path) -> tuple[int, str]:
    digest = hashlib.sha256()
    size = 0
    with _open_regular_file(path, f"extracted member {path.name}") as source:
        while True:
            chunk = source.read(DOWNLOAD_CHUNK_BYTES)
            if not chunk:
                break
            size += len(chunk)
            digest.update(chunk)
    return size, digest.hexdigest()


def _verify_vosk_tree(archive_path: Path, target: Path, entry: Mapping[str, Any]) -> None:
    verify_locked_file(archive_path, entry)
    if target.is_symlink() or not target.is_dir():
        raise AssetVerificationError(f"Vosk installation directory is missing or unsafe: {target.name}")
    try:
        with zipfile.ZipFile(archive_path, "r") as archive:
            records = _zip_members(archive, entry)
            expected_directories, expected_files = _expected_tree(records)
            actual_directories: set[str] = set()
            actual_files: set[str] = set()

            def walk_error(error: OSError) -> None:
                raise error

            for current, dirnames, filenames in os.walk(target, topdown=True, followlinks=False, onerror=walk_error):
                current_path = Path(current)
                relative_current = current_path.relative_to(target)
                for name in list(dirnames):
                    path = current_path / name
                    if path.is_symlink() or not path.is_dir():
                        raise AssetVerificationError("Vosk installation contains a link or non-directory entry")
                    relative = (relative_current / name).as_posix()
                    actual_directories.add(relative)
                for name in filenames:
                    path = current_path / name
                    mode = path.lstat().st_mode
                    if not stat.S_ISREG(mode):
                        raise AssetVerificationError("Vosk installation contains a link or special file")
                    actual_files.add((relative_current / name).as_posix())
            if actual_directories != expected_directories or actual_files != expected_files:
                raise AssetVerificationError("Vosk extracted tree differs from its locked archive contents")

            for record in records:
                if record.is_directory:
                    continue
                relative = "/".join(record.parts)
                extracted_path = target.joinpath(*record.parts)
                actual_size, actual_hash = _hash_path(extracted_path)
                if actual_size != record.info.file_size:
                    raise AssetVerificationError("Vosk extracted member has an unexpected byte size")
                digest = hashlib.sha256()
                archive_size = 0
                with archive.open(record.info, "r") as member:
                    while True:
                        chunk = member.read(DOWNLOAD_CHUNK_BYTES)
                        if not chunk:
                            break
                        archive_size += len(chunk)
                        digest.update(chunk)
                if archive_size != actual_size or digest.hexdigest() != actual_hash:
                    raise AssetVerificationError(f"Vosk extracted member differs from archive: {relative}")
    except AssetError:
        raise
    except (OSError, zipfile.BadZipFile, NotImplementedError, RuntimeError, zlib.error) as error:
        raise AssetVerificationError("could not verify the Vosk archive and extracted tree") from error


def safe_extract_vosk_zip(
    archive_path: Path | str,
    destination: Path | str,
    entry: Mapping[str, Any],
) -> None:
    """Extract only validated regular ZIP members into an empty staging directory."""
    archive_path = Path(archive_path)
    destination = Path(destination)
    verify_locked_file(archive_path, entry)
    if destination.is_symlink() or not destination.is_dir() or any(destination.iterdir()):
        raise AssetVerificationError("Vosk extraction destination must be a new empty staging directory")
    try:
        with zipfile.ZipFile(archive_path, "r") as archive:
            records = _zip_members(archive, entry)
            for record in records:
                output_path = destination.joinpath(*record.parts)
                if record.is_directory:
                    output_path.mkdir(parents=True, exist_ok=True)
                    continue
                output_path.parent.mkdir(parents=True, exist_ok=True)
                count = 0
                with archive.open(record.info, "r") as member, output_path.open("xb") as output:
                    while True:
                        chunk = member.read(DOWNLOAD_CHUNK_BYTES)
                        if not chunk:
                            break
                        count += len(chunk)
                        if count > record.info.file_size or count > MAX_ZIP_MEMBER_BYTES:
                            raise AssetVerificationError("Vosk ZIP member expanded past its declared size")
                        output.write(chunk)
                    output.flush()
                    os.fsync(output.fileno())
                if count != record.info.file_size:
                    raise AssetVerificationError("Vosk ZIP member ended before its declared size")
    except AssetError:
        raise
    except (OSError, zipfile.BadZipFile, NotImplementedError, RuntimeError, zlib.error) as error:
        raise AssetVerificationError("Vosk ZIP extraction failed safely") from error
    _verify_vosk_tree(archive_path, destination, entry)


def _install_staged_directory(staged: Path, target: Path, cache_root: Path) -> None:
    if staged.parent != target.parent:
        raise AssetVerificationError("staged directory must share the install directory filesystem")
    if staged.is_symlink() or not staged.is_dir() or target.is_symlink():
        raise AssetVerificationError("refusing to install through a symlink or non-directory")
    backup: Path | None = None
    if target.exists():
        if not target.is_dir():
            raise AssetVerificationError(f"existing asset path is not a directory: {target.name}")
        backup_root = cache_root / "previous"
        backup_root.mkdir(parents=True, exist_ok=True)
        try:
            if os.stat(backup_root).st_dev != os.stat(target.parent).st_dev:
                raise AssetVerificationError("asset backup directory is not on the install filesystem")
        except OSError as error:
            raise AssetVerificationError("could not validate same-filesystem asset staging") from error
        backup = backup_root / f"{target.name}-{uuid.uuid4().hex}"
        os.replace(target, backup)
    try:
        os.replace(staged, target)
        _fsync_directory(target.parent)
    except OSError:
        if backup is not None and not target.exists():
            os.replace(backup, target)
        raise
    if backup is not None:
        print(f"  Previous asset directory retained outside the package: {backup}")


def _strict_object(data: bytes, description: str) -> Any:
    return _decode_json(data, description)


def _validate_piper_config(data: bytes, description: str) -> None:
    metadata = _strict_object(data, description)
    if not isinstance(metadata, dict):
        raise AssetVerificationError(f"{description} must contain a JSON object")
    audio = metadata.get("audio")
    espeak = metadata.get("espeak")
    phoneme_ids = metadata.get("phoneme_id_map")
    if (
        not isinstance(audio, dict)
        or type(audio.get("sample_rate")) is not int
        or audio["sample_rate"] <= 0
        or not isinstance(espeak, dict)
        or not isinstance(espeak.get("voice"), str)
        or not espeak["voice"].strip()
        or type(metadata.get("num_symbols")) is not int
        or metadata["num_symbols"] <= 0
        or type(metadata.get("num_speakers")) is not int
        or metadata["num_speakers"] <= 0
        or not isinstance(phoneme_ids, dict)
        or not phoneme_ids
    ):
        raise AssetVerificationError(f"{description} lacks required Piper voice metadata")


def _validate_piper_card(path: Path, description: str) -> None:
    try:
        content = path.read_bytes()
        text = content.decode("utf-8")
    except (OSError, UnicodeError) as error:
        raise AssetVerificationError(f"{description} is not readable UTF-8 text") from error
    if not content:
        raise AssetVerificationError(f"{description} is empty")
    for heading in ("Dataset", "Training"):
        if re.search(rf"(?im)^\s*#+\s*{heading}\s*$", text) is None:
            raise AssetVerificationError(f"{description} is missing its {heading} section")


def validate_piper_set(directory: Path | str, entries: Sequence[Mapping[str, Any]]) -> None:
    """Validate the complete flat install set: two models, configs, and untouched cards."""
    root = Path(directory)
    if root.is_symlink() or not root.is_dir():
        raise AssetVerificationError("Piper asset set is missing or is not a real directory")
    expected_names = {entry["install_filename"] for entry in entries}
    if len(expected_names) != 6:
        raise AssetVerificationError("Piper manifest must describe exactly six distinct files")
    try:
        actual_names: set[str] = set()
        for item in root.iterdir():
            mode = item.lstat().st_mode
            if not stat.S_ISREG(mode):
                raise AssetVerificationError("Piper asset set contains a link or non-file entry")
            actual_names.add(item.name)
    except OSError as error:
        raise AssetVerificationError("could not enumerate the Piper asset set") from error
    if actual_names != expected_names:
        raise AssetVerificationError("Piper install directory does not contain exactly the six locked files")

    roles_by_voice: dict[str, dict[str, Mapping[str, Any]]] = {}
    for entry in entries:
        path = root / entry["install_filename"]
        verify_locked_file(path, entry)
        roles_by_voice.setdefault(entry["voice"], {})[entry["role"]] = entry
    if set(roles_by_voice) != {"ru_RU-denis-medium", "en_US-joe-medium"}:
        raise AssetVerificationError("Piper install set does not contain the two selected voices")
    for voice, roles in roles_by_voice.items():
        if set(roles) != {"model", "config", "card"}:
            raise AssetVerificationError(f"Piper {voice} is missing a model, config, or MODEL_CARD")
        _validate_piper_config(
            (root / roles["config"]["install_filename"]).read_bytes(),
            f"Piper {voice} config",
        )
        _validate_piper_card(
            root / roles["card"]["install_filename"],
            f"Piper {voice} MODEL_CARD",
        )


def _copy_locked_file(source: Path, destination: Path, entry: Mapping[str, Any]) -> None:
    verify_locked_file(source, entry)
    digest = hashlib.sha256()
    count = 0
    try:
        with _open_regular_file(source, f"Piper cache {source.name}") as incoming, destination.open("xb") as outgoing:
            while True:
                chunk = incoming.read(DOWNLOAD_CHUNK_BYTES)
                if not chunk:
                    break
                count += len(chunk)
                if count > entry["size_bytes"] or count > entry["max_bytes"]:
                    raise AssetVerificationError("Piper cache changed or exceeded its locked size during staging")
                digest.update(chunk)
                outgoing.write(chunk)
            outgoing.flush()
            os.fsync(outgoing.fileno())
    except AssetError:
        try:
            destination.unlink()
        except FileNotFoundError:
            pass
        raise
    except OSError as error:
        try:
            destination.unlink()
        except FileNotFoundError:
            pass
        raise AssetVerificationError("could not stage a verified Piper asset") from error
    if count != entry["size_bytes"] or digest.hexdigest() != entry["sha256"]:
        destination.unlink(missing_ok=True)
        raise AssetVerificationError("staged Piper bytes do not match the asset lock")


def _verify_vosk_group(
    manifest: Mapping[str, Any], assets_root: Path, cache_root: Path
) -> None:
    for entry in _manifest_entries(manifest, "vosk_archive"):
        archive = _asset_cache_path(entry, cache_root)
        verify_locked_file(archive, entry)
        _verify_vosk_tree(archive, assets_root / entry["asset_directory"], entry)


def _verify_piper_group(
    manifest: Mapping[str, Any], assets_root: Path, cache_root: Path
) -> None:
    entries = _manifest_entries(manifest, "piper_file")
    validate_piper_set(assets_root / "piper-voices", entries)
    for entry in entries:
        cache = _asset_cache_path(entry, cache_root)
        if cache.is_symlink():
            raise AssetVerificationError(f"Piper cache path is a symlink: {cache.name}")
        if cache.exists():
            verify_locked_file(cache, entry)


def verify_assets(
    manifest_path: Path | str | None = None,
    assets_root: Path | str | None = None,
    cache_root: Path | str | None = None,
) -> None:
    """Verify every locked byte and its installed Vosk/Piper representation, offline."""
    manifest = load_manifest(manifest_path)
    _require_active(manifest)
    actual_assets_root = ASSETS_PATH if assets_root is None else Path(assets_root)
    actual_cache_root = CACHE_PATH if cache_root is None else Path(cache_root)
    _verify_vosk_group(manifest, actual_assets_root, actual_cache_root)
    _verify_piper_group(manifest, actual_assets_root, actual_cache_root)


def _verify_selected_groups(
    manifest: Mapping[str, Any],
    assets_root: Path,
    cache_root: Path,
    *,
    vosk: bool,
    piper: bool,
) -> None:
    if vosk:
        _verify_vosk_group(manifest, assets_root, cache_root)
    if piper:
        _verify_piper_group(manifest, assets_root, cache_root)


def get_vosk(
    manifest: Mapping[str, Any], assets_root: Path = ASSETS_PATH, cache_root: Path = CACHE_PATH
) -> None:
    """Download, safely extract, and staged-install both locked Vosk archives."""
    _require_active(manifest)
    assets_root.mkdir(parents=True, exist_ok=True)
    for entry in _manifest_entries(manifest, "vosk_archive"):
        archive_path = _asset_cache_path(entry, cache_root)
        print(f"  Download/verify {entry['filename']} …", flush=True)
        download_locked_file(entry, archive_path)
        target = assets_root / entry["asset_directory"]
        try:
            _verify_vosk_tree(archive_path, target, entry)
            print(f"  [ok] {entry['asset_directory']} already matches the locked archive")
            continue
        except AssetVerificationError:
            pass

        staged: Path | None = Path(
            tempfile.mkdtemp(prefix=f".{entry['asset_directory']}.stage-", dir=assets_root)
        )
        try:
            print(f"  Safely extracting {entry['filename']} …", flush=True)
            safe_extract_vosk_zip(archive_path, staged, entry)
            _install_staged_directory(staged, target, cache_root)
            staged = None  # the staged directory was moved into place
            _verify_vosk_tree(archive_path, target, entry)
        finally:
            if staged is not None and staged.exists():
                shutil.rmtree(staged)
        print(f"  [ok] {entry['asset_directory']} installed")


def get_voices(
    manifest: Mapping[str, Any], assets_root: Path = ASSETS_PATH, cache_root: Path = CACHE_PATH
) -> None:
    """Download and atomically install both Piper model/config/MODEL_CARD triplets."""
    _require_active(manifest)
    assets_root.mkdir(parents=True, exist_ok=True)
    entries = _manifest_entries(manifest, "piper_file")
    target = assets_root / "piper-voices"
    try:
        validate_piper_set(target, entries)
    except AssetVerificationError:
        pass
    else:
        # Existing cache entries are optional, but never silently accept a bad one.
        for entry in entries:
            cache = _asset_cache_path(entry, cache_root)
            if cache.is_symlink():
                raise AssetVerificationError(f"Piper cache path is a symlink: {cache.name}")
            if cache.exists():
                verify_locked_file(cache, entry)
        print("  [ok] both Piper voice sets already match the lock")
        return

    staged: Path | None = Path(tempfile.mkdtemp(prefix=".piper-voices.stage-", dir=assets_root))
    try:
        for entry in entries:
            cache = _asset_cache_path(entry, cache_root)
            print(f"  Download/verify {entry['id']} …", flush=True)
            download_locked_file(entry, cache)
            _copy_locked_file(cache, staged / entry["install_filename"], entry)
        validate_piper_set(staged, entries)
        _install_staged_directory(staged, target, cache_root)
        staged = None  # the staged directory was moved into place
    finally:
        if staged is not None and staged.exists():
            shutil.rmtree(staged)
    validate_piper_set(target, entries)
    print("  [ok] both Piper voices, configs, and MODEL_CARD files installed")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--vosk", action="store_true", help="download and verify only the two Vosk models")
    actions.add_argument("--piper", action="store_true", help="download and verify only both Piper voice sets")
    actions.add_argument("--verify", action="store_true", help="verify all cached and installed assets offline; never download")
    args = parser.parse_args(argv)

    try:
        manifest = load_manifest()
        _require_active(manifest)
        if args.verify:
            verify_assets(LOCK_PATH, ASSETS_PATH, CACHE_PATH)
            print("All locked voice assets and installed files verified offline.")
            return 0

        use_vosk = not args.piper
        use_piper = not args.vosk
        if use_vosk:
            print("== Offline speech recognition (Vosk) ==")
            get_vosk(manifest)
        if use_piper:
            print("== Speech synthesis (Piper) ==")
            get_voices(manifest)
        _verify_selected_groups(manifest, ASSETS_PATH, CACHE_PATH, vosk=use_vosk, piper=use_piper)
    except AssetError as error:
        print(f"Asset setup failed: {error}", file=sys.stderr)
        return 2
    except OSError as error:
        print(f"Asset setup failed: a filesystem operation could not be completed ({type(error).__name__})", file=sys.stderr)
        return 2
    print("\nVoice assets are ready. Run: python desktop/run.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
