"""Offline helpers for pinned Qwen3 upstream metadata and local byte identities.

This module performs no network access. Network acquisition is deliberately kept
in ``capture_qwen3_upstream_provenance.py`` so metadata parsing and identity rules
can be tested entirely with synthetic fixtures.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import stat
import struct
import unicodedata
from collections import Counter
from collections.abc import Mapping
from pathlib import Path, PurePosixPath
from typing import Any

REPOSITORY_ID = "Qwen/Qwen3-0.6B"
CANONICAL_HOST = "huggingface.co"
PINNED_REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"
METADATA_URL = (
    "https://huggingface.co/api/models/Qwen/Qwen3-0.6B/revision/"
    "c1899de289a04d12100db370d81485cdf75e47ca?blobs=true"
)
REQUIRED_FILES = (
    "config.json",
    "model.safetensors",
    "merges.txt",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
)
TOKENIZER_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
)
EXPECTED_XET_IDENTIFIERS = {
    "model.safetensors": "6f87d3bff66602a9611e541180dec950a6b6a9068ca274ee43ac8f83550f0223",
    "tokenizer.json": "6aec39639a0a2d1ca966356b8c2b8426a484f80ff80731f44fa8482040713bdf",
}
MAX_METADATA_BYTES = 16 * 1024 * 1024
MAX_SIBLING_ENTRIES = 100_000
MAX_REPOSITORY_PATH_CHARS = 1024
MAX_SAFETENSORS_HEADER_BYTES = 16 * 1024 * 1024
MAX_FILE_BYTES = 2 * 1024 * 1024 * 1024
MAX_TOTAL_DOWNLOAD_BYTES = 2 * 1024 * 1024 * 1024
DOWNLOAD_SAFETY_MARGIN_BYTES = 1024 * 1024 * 1024
MIN_DOWNLOAD_AVAILABLE_MEMORY_BYTES = 512 * 1024 * 1024
SHORT_PROMPT_TOKENS = 8
MEMORY_SAFETY_RESERVE_PERCENT = 25

_HEX40 = re.compile(r"^[0-9a-fA-F]{40}$")
_HEX64 = re.compile(r"^[0-9a-fA-F]{64}$")
_SHA256_OID = re.compile(r"^(?:sha256:)?([0-9a-fA-F]{64})$", re.IGNORECASE)
_SAFETENSORS_ELEMENT_BYTES = {
    "F64": 8,
    "I64": 8,
    "U64": 8,
    "F32": 4,
    "I32": 4,
    "U32": 4,
    "F16": 2,
    "BF16": 2,
    "I16": 2,
    "U16": 2,
    "F8_E4M3": 1,
    "F8_E4M3FN": 1,
    "F8_E5M2": 1,
    "I8": 1,
    "U8": 1,
    "BOOL": 1,
}


class ProvenanceError(ValueError):
    """Canonical metadata or local bytes did not satisfy the pinned contract."""


def strict_json_loads(data: bytes | str, description: str = "JSON") -> Any:
    """Parse strict UTF-8 JSON and reject duplicate object keys at every depth."""

    def reject_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise ProvenanceError(f"{description} contains a duplicate JSON key")
            result[key] = value
        return result

    def reject_constant(value: str) -> None:
        raise ProvenanceError(f"{description} contains a non-standard numeric constant")

    def parse_finite_float(value: str) -> float:
        parsed = float(value)
        if not math.isfinite(parsed):
            raise ProvenanceError(f"{description} contains a non-finite number")
        return parsed

    try:
        text = data.decode("utf-8", errors="strict") if isinstance(data, bytes) else data
        return json.loads(
            text,
            object_pairs_hook=reject_duplicates,
            parse_constant=reject_constant,
            parse_float=parse_finite_float,
        )
    except ProvenanceError:
        raise
    except RecursionError as error:
        raise ProvenanceError(f"{description} exceeds the JSON nesting limit") from error
    except (UnicodeError, json.JSONDecodeError, TypeError, ValueError) as error:
        raise ProvenanceError(f"{description} is not strict UTF-8 JSON") from error


def _is_positive_integer(value: Any) -> bool:
    return type(value) is int and value > 0


def _is_sha1(value: Any) -> bool:
    return isinstance(value, str) and _HEX40.fullmatch(value) is not None


def _normalize_sha256(value: Any, description: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ProvenanceError(f"{description} must be a SHA-256 string")
    match = _SHA256_OID.fullmatch(value.strip())
    if match is None:
        raise ProvenanceError(f"{description} is malformed")
    return match.group(1).lower()


def _validate_repository_path(value: Any) -> str:
    if not isinstance(value, str) or not value or len(value) > MAX_REPOSITORY_PATH_CHARS:
        raise ProvenanceError("Hub metadata contains an invalid repository path")
    if (
        "\\" in value
        or any(unicodedata.category(char).startswith("C") for char in value)
        or value.startswith("/")
    ):
        raise ProvenanceError("Hub metadata contains an unsafe repository path")
    path = PurePosixPath(value)
    if path.is_absolute() or any(part in {"", ".", ".."} for part in path.parts):
        raise ProvenanceError("Hub metadata contains an unsafe repository path")
    if path.as_posix() != value:
        raise ProvenanceError("Hub metadata contains a non-canonical repository path")
    return value


def _tree_sha(payload: Mapping[str, Any]) -> str | None:
    values: list[Any] = []
    for key in ("tree_sha", "treeSha", "tree"):
        if key in payload and payload[key] is not None:
            value = payload[key]
            if isinstance(value, dict):
                value = value.get("sha")
            values.append(value)
    if not values:
        return None
    if any(not isinstance(value, str) or not _is_sha1(value) for value in values):
        raise ProvenanceError("Hub metadata exposed a malformed Git tree identity")
    normalized = {value.lower() for value in values}
    if len(normalized) != 1:
        raise ProvenanceError("Hub metadata contains conflicting Git tree identities")
    return next(iter(normalized))


def _extract_sha256(entry: Mapping[str, Any], lfs: Mapping[str, Any] | None) -> str | None:
    candidates: list[str] = []
    for field in ("sha256", "oid"):
        if field not in entry or entry[field] is None:
            continue
        raw_value = entry[field]
        if not isinstance(raw_value, str):
            raise ProvenanceError(f"file {field} metadata must be a string")
        match = _SHA256_OID.fullmatch(raw_value.strip())
        if match:
            candidates.append(match.group(1).lower())
        elif field == "sha256" or raw_value.lower().startswith("sha256:"):
            raise ProvenanceError(f"file {field} metadata is malformed")
    if lfs is not None:
        for field in ("sha256", "oid", "sha"):
            if field not in lfs or lfs[field] is None:
                continue
            raw_value = lfs[field]
            if not isinstance(raw_value, str):
                raise ProvenanceError(f"LFS {field} metadata must be a string")
            match = _SHA256_OID.fullmatch(raw_value.strip())
            if match:
                candidates.append(match.group(1).lower())
            elif field in {"sha256", "sha"} or raw_value.lower().startswith("sha256:"):
                raise ProvenanceError(f"LFS {field} metadata is malformed")
    if len(set(candidates)) > 1:
        raise ProvenanceError("Hub metadata contains conflicting payload SHA-256 values")
    return candidates[0] if candidates else None


def _extract_xet(entry: Mapping[str, Any]) -> str | None:
    candidates: list[Any] = []
    for field in ("xetHash", "xet_hash"):
        if field in entry and entry[field] is not None:
            candidates.append(entry[field])
    nested = entry.get("xet")
    if nested is not None:
        if not isinstance(nested, dict):
            raise ProvenanceError("Hub Xet metadata must be a JSON object")
        for field in ("hash", "xetHash", "xet_hash"):
            if field in nested and nested[field] is not None:
                candidates.append(nested[field])
    normalized: set[str] = set()
    for value in candidates:
        if not isinstance(value, str) or _HEX64.fullmatch(value) is None:
            raise ProvenanceError("Hub metadata contains a malformed Xet identifier")
        normalized.add(value.lower())
    if len(normalized) > 1:
        raise ProvenanceError("Hub metadata contains conflicting Xet identifiers")
    return next(iter(normalized)) if normalized else None


def _extract_git_blob_id(entry: Mapping[str, Any], has_lfs: bool) -> str | None:
    candidates: list[Any] = []
    for field in ("blobId", "blob_id"):
        if field in entry and entry[field] is not None:
            candidates.append(entry[field])
    # Some Hub API responses expose an ordinary Git object as top-level `oid`.
    # Never interpret an LFS pointer/content OID as a Git blob ID.
    if not has_lfs and entry.get("oid") is not None:
        oid = entry["oid"]
        if _is_sha1(oid):
            candidates.append(oid)
        elif isinstance(oid, str) and _SHA256_OID.fullmatch(oid.strip()):
            pass  # Already recorded separately as a content SHA-256.
        else:
            raise ProvenanceError("Hub metadata contains a malformed file OID")
    normalized: set[str] = set()
    for value in candidates:
        if not _is_sha1(value):
            raise ProvenanceError("Hub metadata contains a malformed Git blob SHA-1")
        normalized.add(value.lower())
    if len(normalized) > 1:
        raise ProvenanceError("Hub metadata contains conflicting Git blob identities")
    return next(iter(normalized)) if normalized else None


def _parse_file_entry(entry: Mapping[str, Any], path: str) -> dict[str, Any]:
    raw_lfs = entry.get("lfs")
    if raw_lfs is not None and not isinstance(raw_lfs, dict):
        raise ProvenanceError(f"Hub LFS metadata for {path} must be an object")
    lfs = raw_lfs if isinstance(raw_lfs, dict) else None
    top_size = entry.get("size")
    lfs_size = lfs.get("size") if lfs is not None else None
    if top_size is not None and not _is_positive_integer(top_size):
        raise ProvenanceError(f"Hub metadata contains an invalid size for {path}")
    if lfs_size is not None and not _is_positive_integer(lfs_size):
        raise ProvenanceError(f"Hub LFS metadata contains an invalid size for {path}")
    if top_size is not None and lfs_size is not None and top_size != lfs_size:
        raise ProvenanceError(f"Hub metadata contains conflicting sizes for {path}")
    size_bytes = lfs_size if lfs_size is not None else top_size
    if not _is_positive_integer(size_bytes):
        raise ProvenanceError(f"Hub metadata has no positive file size for {path}")
    if size_bytes > MAX_FILE_BYTES:
        raise ProvenanceError(f"Hub metadata size exceeds the per-file safety limit for {path}")

    payload_sha256 = _extract_sha256(entry, lfs)
    xet_identifier = _extract_xet(entry)
    git_blob_sha1 = _extract_git_blob_id(entry, has_lfs=lfs is not None)
    is_storage_pointer = lfs is not None or xet_identifier is not None
    if is_storage_pointer and payload_sha256 is None:
        raise ProvenanceError(
            f"Hub metadata for pointer-backed {path} lacks a payload SHA-256"
        )
    if not is_storage_pointer and git_blob_sha1 is None and payload_sha256 is None:
        raise ProvenanceError(f"Hub metadata for {path} has no usable content identity")

    lfs_oid = None
    if lfs is not None and isinstance(lfs.get("oid"), str):
        lfs_oid = lfs["oid"]
        if len(lfs_oid) > 256 or "\r" in lfs_oid or "\n" in lfs_oid:
            raise ProvenanceError(f"Hub LFS OID metadata is invalid for {path}")

    if is_storage_pointer:
        storage_kind = "lfs+xet" if lfs is not None and xet_identifier else (
            "lfs" if lfs is not None else "xet"
        )
    else:
        storage_kind = "git_blob"
    return {
        "repo_path": path,
        "upstream_size_bytes": size_bytes,
        "upstream_git_blob_sha1": git_blob_sha1,
        "upstream_lfs_oid": lfs_oid,
        "upstream_lfs_sha256": payload_sha256 if lfs is not None else None,
        "upstream_content_sha256": payload_sha256,
        "upstream_xet_identifier": xet_identifier,
        "storage_kind": storage_kind,
        "content_identity_method": (
            "upstream_lfs_sha256"
            if lfs is not None
            else "upstream_content_sha256"
            if payload_sha256 is not None
            else "upstream_git_blob_sha1"
        ),
    }


def parse_revision_metadata(
    payload: Any,
    *,
    expected_repository: str = REPOSITORY_ID,
    expected_revision: str = PINNED_REVISION,
) -> dict[str, Any]:
    """Validate the exact pinned Hub revision and return six distinct identity rows."""
    if not isinstance(payload, dict):
        raise ProvenanceError("Hub revision metadata root must be a JSON object")
    repository_id = payload.get("id")
    if repository_id != expected_repository:
        raise ProvenanceError("Hub metadata repository identity does not match the pinned repository")
    commit = payload.get("sha")
    if not _is_sha1(commit) or commit.lower() != expected_revision.lower():
        raise ProvenanceError("Hub metadata commit SHA does not equal the pinned revision")

    siblings = payload.get("siblings")
    if not isinstance(siblings, list) or not siblings:
        raise ProvenanceError("Hub revision metadata has no sibling file listing")
    if len(siblings) > MAX_SIBLING_ENTRIES:
        raise ProvenanceError("Hub revision metadata exceeds the sibling entry limit")
    by_path: dict[str, Mapping[str, Any]] = {}
    for item in siblings:
        if not isinstance(item, dict):
            raise ProvenanceError("Hub sibling entry must be a JSON object")
        path = _validate_repository_path(item.get("rfilename"))
        if path in by_path:
            raise ProvenanceError(f"Hub revision metadata contains duplicate path {path!r}")
        by_path[path] = item

    missing = [name for name in REQUIRED_FILES if name not in by_path]
    if missing:
        raise ProvenanceError("Pinned revision is missing required files: " + ", ".join(missing))
    files = [_parse_file_entry(by_path[name], name) for name in REQUIRED_FILES]
    total_size = sum(item["upstream_size_bytes"] for item in files)
    if total_size > MAX_TOTAL_DOWNLOAD_BYTES:
        raise ProvenanceError("Pinned six-file payload exceeds the total download safety limit")
    return {
        "repository_id": repository_id,
        "requested_revision": expected_revision,
        "resolved_commit_sha": commit.lower(),
        "git_tree_sha": _tree_sha(payload),
        "total_upstream_size_bytes": total_size,
        "required_files": list(REQUIRED_FILES),
        "files": files,
    }


def load_locked_expectations(repository_root: Path) -> dict[str, dict[str, Any]]:
    """Load unchanged repository lock expectations without promoting them to evidence."""
    repository_root = Path(repository_root)
    manifest_path = repository_root / "neural_runtime" / "qwen3_checkpoint_artifacts.json"
    try:
        manifest = strict_json_loads(manifest_path.read_bytes(), "checkpoint artifact lock")
    except OSError as error:
        raise ProvenanceError("cannot read the checked-in checkpoint lock") from error
    if not isinstance(manifest, dict) or manifest.get("schema_version") != 1:
        raise ProvenanceError("checkpoint artifact lock must be a version-one JSON object")
    source = manifest.get("source")
    snapshot = manifest.get("snapshot")
    evidence = manifest.get("evidence")
    if not isinstance(source, dict) or not isinstance(snapshot, dict) or not isinstance(evidence, dict):
        raise ProvenanceError("checkpoint lock source/snapshot/evidence metadata is malformed")
    if source.get("model_id") != REPOSITORY_ID or source.get("revision") != PINNED_REVISION:
        raise ProvenanceError("checkpoint lock repository or revision differs from the fixed pin")
    if (
        snapshot.get("layout") != "single_file"
        or snapshot.get("required_files") != ["config.json", "model.safetensors"]
    ):
        raise ProvenanceError("checkpoint lock file set differs from the existing single-file contract")
    for field in (
        "canonical_revision_tree_verified",
        "weight_digest_verified_against_canonical_source",
        "official_qwen3_0_6b_checkpoint_validated",
    ):
        if evidence.get(field) is not False:
            raise ProvenanceError(f"checkpoint lock trust field {field} must remain false")
    expected_size = snapshot.get("weight_size_bytes")
    expected_sha = snapshot.get("weight_sha256")
    if not _is_positive_integer(expected_size) or not isinstance(expected_sha, str) or not _HEX64.fullmatch(expected_sha):
        raise ProvenanceError("checkpoint lock weight size/SHA-256 expectation is malformed")
    expectations = {
        "model.safetensors": {"size_bytes": expected_size, "sha256": expected_sha.lower()},
    }

    try:
        from tools.download_qwen3_tokenizer import ASSETS
    except ImportError as error:
        raise ProvenanceError("cannot import the pinned tokenizer download expectations") from error
    if tuple(ASSETS) != TOKENIZER_FILES:
        raise ProvenanceError("tokenizer allowlist differs from the existing four-file contract")
    for name, (size, digest) in ASSETS.items():
        if not _is_positive_integer(size) or not isinstance(digest, str) or not _HEX64.fullmatch(digest):
            raise ProvenanceError(f"tokenizer lock expectation for {name} is malformed")
        expectations[name] = {"size_bytes": size, "sha256": digest.lower()}

    return expectations


def compare_metadata_with_lock(
    parsed: Mapping[str, Any], expectations: Mapping[str, Mapping[str, Any]]
) -> dict[str, dict[str, str | bool | None]]:
    """Compare available upstream values with existing task expectations, without editing them."""
    outcomes: dict[str, dict[str, str | bool | None]] = {}
    by_name = {item["repo_path"]: item for item in parsed["files"]}
    if tuple(by_name) != REQUIRED_FILES:
        # Dict insertion order is part of the evidence contract and the exact download allowlist.
        raise ProvenanceError("parsed metadata file order differs from the six-file allowlist")
    for name in REQUIRED_FILES:
        row = by_name[name]
        expected = expectations.get(name)
        size_match: bool | None = None
        sha_match: bool | None = None
        xet_match: bool | None = None
        if expected is not None:
            size_match = row["upstream_size_bytes"] == expected["size_bytes"]
            if not size_match:
                raise ProvenanceError(
                    f"canonical size for {name} disagrees with the existing lock expectation"
                )
            upstream_sha = row.get("upstream_content_sha256")
            if upstream_sha is not None:
                sha_match = upstream_sha == expected["sha256"]
                if not sha_match:
                    raise ProvenanceError(
                        f"canonical payload SHA-256 for {name} disagrees with the existing lock expectation"
                    )
            else:
                sha_match = None
        expected_xet = EXPECTED_XET_IDENTIFIERS.get(name)
        if expected_xet is not None:
            observed_xet = row.get("upstream_xet_identifier")
            if observed_xet is None:
                xet_match = None
            else:
                xet_match = observed_xet == expected_xet
                if not xet_match:
                    raise ProvenanceError(
                        f"canonical Xet identifier for {name} disagrees with the existing helper expectation"
                    )
        outcomes[name] = {
            "expected_size_match": size_match,
            "expected_sha256_match": sha_match,
            "expected_xet_match": xet_match,
        }
    return outcomes


def validate_raw_metadata_is_public(payload: Any) -> None:
    """Reject credential-bearing or signed-URL-like values before raw evidence is saved."""
    sensitive_keys = {
        "access_key",
        "access_token",
        "api_key",
        "auth",
        "authorization",
        "bearer",
        "client_secret",
        "cookie",
        "credential",
        "hf_token",
        "huggingface_hub_token",
        "password",
        "private_key",
        "proxy_authorization",
        "refresh_token",
        "secret",
        "set_cookie",
        "signature",
        "token",
    }
    # These are public Hugging Face model/tokenizer schema fields, not auth tokens.
    # Keep the exception exact: arbitrary fields ending in `_token` remain rejected.
    public_model_token_fields = {
        "bos_token",
        "cls_token",
        "decoder_start_token",
        "eos_token",
        "eot_token",
        "fim_middle_token",
        "fim_prefix_token",
        "fim_suffix_token",
        "im_end_token",
        "im_sep_token",
        "im_start_token",
        "mask_token",
        "pad_token",
        "sep_token",
        "unk_token",
    }
    signed_query_markers = {
        "access_token",
        "auth",
        "authorization",
        "credential",
        "signature",
        "token",
        "x-amz-credential",
        "x-amz-security-token",
        "x-amz-signature",
        "xet-auth",
    }
    from urllib.parse import parse_qsl, urlsplit

    def walk(value: Any, path: str = "$") -> None:
        if isinstance(value, dict):
            for key, child in value.items():
                text_key = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", str(key))
                normalized_key = re.sub(r"[^a-z0-9]+", "_", text_key.casefold()).strip("_")
                if normalized_key in sensitive_keys:
                    field_class = "credential_key"
                elif normalized_key.endswith("_token") and normalized_key not in public_model_token_fields:
                    field_class = "model_token_key"
                elif normalized_key.endswith(
                    (
                        "_secret",
                        "_password",
                        "_api_key",
                        "_access_key",
                        "_private_key",
                        "_credential",
                        "_signature",
                        "_auth",
                        "_bearer",
                    )
                ):
                    field_class = "credential_suffix_key"
                elif any(
                    marker in normalized_key
                    for marker in ("authorization", "cookie", "credential", "password", "secret", "signature")
                ):
                    field_class = "credential_related_key"
                else:
                    field_class = None
                if field_class is not None:
                    raise ProvenanceError(
                        f"raw Hub metadata contains a sensitive {field_class} at {path}"
                    )
                walk(child, f"{path}.{key}")
        elif isinstance(value, list):
            for index, child in enumerate(value):
                walk(child, f"{path}[{index}]")
        elif isinstance(value, str):
            if any(0xD800 <= ord(character) <= 0xDFFF for character in value):
                raise ProvenanceError(f"raw Hub metadata contains an invalid Unicode surrogate at {path}")
            if re.search(r"(?i)\bhf_[A-Za-z0-9]{20,}\b", value):
                raise ProvenanceError(f"raw Hub metadata contains token-like data at {path}")
            if re.search(r"(?i)\bbearer\s+[A-Za-z0-9._~+/=-]{8,}", value):
                raise ProvenanceError(f"raw Hub metadata contains bearer credentials at {path}")
            if re.search(
                r"(?i)(authorization|proxy[-_ ]?authorization|cookie|token|password|secret|api[_-]?key|access[_-]?key|private[_-]?key)\s*[:=]\s*\S+",
                value,
            ):
                raise ProvenanceError(f"raw Hub metadata contains credential-like data at {path}")
            for candidate in re.findall(r"(?i)https?://[^\s\"'<>]+", value):
                candidate = candidate.rstrip(".,;)")
                parts = urlsplit(candidate)
                query_keys = {
                    key.casefold() for key, _ in parse_qsl(parts.query)
                }
                if parts.username is not None or parts.password is not None:
                    raise ProvenanceError(f"raw Hub metadata contains URL credentials at {path}")
                if parts.query or query_keys & signed_query_markers:
                    raise ProvenanceError(
                        f"raw Hub metadata contains a URL query string at {path}"
                    )

    try:
        walk(payload)
    except RecursionError as error:
        raise ProvenanceError("raw Hub metadata exceeds the nested-value safety limit") from error

def file_sha256_and_git_blob(path: Path, *, expected_size: int, max_bytes: int = MAX_FILE_BYTES) -> dict[str, Any]:
    """Stream a regular local file and independently compute SHA-256 and Git blob SHA-1."""
    path = Path(path)
    try:
        before = path.lstat()
    except OSError as error:
        raise ProvenanceError(f"cannot inspect acquired file {path.name}") from error
    if not stat.S_ISREG(before.st_mode):
        raise ProvenanceError(f"acquired file {path.name} is not a regular non-symlink file")
    if before.st_size <= 0 or before.st_size > max_bytes:
        raise ProvenanceError(f"acquired file {path.name} exceeds the local size bound")
    if before.st_size != expected_size:
        raise ProvenanceError(f"acquired file {path.name} has the wrong size")

    digest_sha256 = hashlib.sha256()
    digest_git = hashlib.sha1(usedforsecurity=False)
    digest_git.update(f"blob {before.st_size}\0".encode("ascii"))
    actual_size = 0
    try:
        with path.open("rb") as stream:
            opened = os.fstat(stream.fileno())
            if not stat.S_ISREG(opened.st_mode) or (opened.st_dev, opened.st_ino) != (before.st_dev, before.st_ino):
                raise ProvenanceError(f"acquired file {path.name} changed while opening")
            while chunk := stream.read(4 * 1024 * 1024):
                actual_size += len(chunk)
                if actual_size > expected_size:
                    raise ProvenanceError(f"acquired file {path.name} exceeds canonical size")
                digest_sha256.update(chunk)
                digest_git.update(chunk)
            after = os.fstat(stream.fileno())
    except ProvenanceError:
        raise
    except OSError as error:
        raise ProvenanceError(f"cannot hash acquired file {path.name}") from error
    if actual_size != expected_size:
        raise ProvenanceError(f"acquired file {path.name} ended before canonical size")
    if (opened.st_dev, opened.st_ino, opened.st_size, opened.st_mtime_ns) != (
        after.st_dev,
        after.st_ino,
        after.st_size,
        after.st_mtime_ns,
    ):
        raise ProvenanceError(f"acquired file {path.name} changed while hashing")
    return {
        "actual_size_bytes": actual_size,
        "actual_sha256": digest_sha256.hexdigest(),
        "actual_git_blob_sha1": digest_git.hexdigest(),
    }


def verify_local_file_identity(
    path: Path,
    upstream: Mapping[str, Any],
    expected: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Verify local bytes against canonical metadata and secondary existing expectations."""
    measured = file_sha256_and_git_blob(
        path,
        expected_size=upstream["upstream_size_bytes"],
    )
    upstream_sha = upstream.get("upstream_content_sha256")
    upstream_blob = upstream.get("upstream_git_blob_sha1")
    pointer_backed = upstream.get("storage_kind") in {"lfs", "xet", "lfs+xet"}
    if upstream_sha is not None and measured["actual_sha256"] != upstream_sha:
        raise ProvenanceError(f"local SHA-256 for {upstream['repo_path']} differs from canonical payload SHA-256")
    if not pointer_backed and upstream_blob is not None and measured["actual_git_blob_sha1"] != upstream_blob:
        raise ProvenanceError(f"local Git blob for {upstream['repo_path']} differs from canonical Git blob")
    if pointer_backed and upstream_sha is None:
        raise ProvenanceError(f"canonical payload SHA-256 is unavailable for pointer-backed {upstream['repo_path']}")
    identity_passed = upstream_sha is not None or (
        not pointer_backed and upstream_blob is not None
    )
    if not identity_passed:
        raise ProvenanceError(f"no independent canonical content identity is available for {upstream['repo_path']}")

    expected_size_match = None
    expected_sha_match = None
    if expected is not None:
        expected_size_match = measured["actual_size_bytes"] == expected["size_bytes"]
        expected_sha_match = measured["actual_sha256"] == expected["sha256"]
        if not expected_size_match or not expected_sha_match:
            raise ProvenanceError(
                f"local bytes for {upstream['repo_path']} disagree with the existing lock expectation"
            )

    return {
        **measured,
        "upstream_size_bytes": upstream["upstream_size_bytes"],
        "upstream_git_blob_sha1": upstream_blob,
        "upstream_lfs_oid": upstream.get("upstream_lfs_oid"),
        "upstream_lfs_sha256": upstream.get("upstream_lfs_sha256"),
        "upstream_xet_identifier": upstream.get("upstream_xet_identifier"),
        "content_identity_method": upstream["content_identity_method"],
        "content_identity_match": True,
        "git_blob_comparison": (
            "not_compared_lfs_pointer_identity"
            if upstream.get("storage_kind") in {"lfs", "lfs+xet"}
            else "not_compared_xet_pointer_identity"
            if upstream.get("storage_kind") == "xet"
            else "match"
            if upstream_blob is not None
            else "unavailable"
        ),
        "expected_lock_size_match": expected_size_match,
        "expected_lock_sha256_match": expected_sha_match,
    }


def read_safetensors_inventory(path: Path) -> dict[str, Any]:
    """Read bounded Safetensors header metadata for reporting; native validator remains authoritative."""
    path = Path(path)
    try:
        before = path.lstat()
        if not stat.S_ISREG(before.st_mode):
            raise ProvenanceError("Safetensors inventory requires a regular non-symlink file")
        file_size = before.st_size
        with path.open("rb") as stream:
            opened = os.fstat(stream.fileno())
            if not stat.S_ISREG(opened.st_mode) or (opened.st_dev, opened.st_ino) != (
                before.st_dev,
                before.st_ino,
            ):
                raise ProvenanceError("Safetensors file changed while opening inventory")
            prefix = stream.read(8)
            if len(prefix) != 8:
                raise ProvenanceError("Safetensors file has a truncated 8-byte header prefix")
            header_size = struct.unpack("<Q", prefix)[0]
            if header_size == 0 or header_size > MAX_SAFETENSORS_HEADER_BYTES:
                raise ProvenanceError("Safetensors header length is outside the native header bound")
            if header_size > file_size - 8:
                raise ProvenanceError("Safetensors header extends beyond the file")
            header_bytes = stream.read(header_size)
            if len(header_bytes) != header_size:
                raise ProvenanceError("Safetensors header is truncated")
            after = os.fstat(stream.fileno())
            if (opened.st_dev, opened.st_ino, opened.st_size, opened.st_mtime_ns) != (
                after.st_dev,
                after.st_ino,
                after.st_size,
                after.st_mtime_ns,
            ):
                raise ProvenanceError("Safetensors file changed while reading inventory")
    except OSError as error:
        raise ProvenanceError("cannot read Safetensors header") from error

    header = strict_json_loads(header_bytes, "Safetensors header")
    if not isinstance(header, dict):
        raise ProvenanceError("Safetensors header root must be an object")
    metadata = header.get("__metadata__", {})
    if not isinstance(metadata, dict) or any(not isinstance(k, str) or not isinstance(v, str) for k, v in metadata.items()):
        raise ProvenanceError("Safetensors __metadata__ values must be strings")

    data_size = file_size - 8 - header_size
    tensors: list[dict[str, Any]] = []
    ranges: list[tuple[int, int, str]] = []
    dtype_counts: Counter[str] = Counter()
    previous_end = 0
    materialized_bytes = 0
    for name, descriptor in header.items():
        if name == "__metadata__":
            continue
        if not isinstance(name, str) or not name or not isinstance(descriptor, dict):
            raise ProvenanceError("Safetensors header contains a malformed tensor descriptor")
        if set(descriptor) != {"dtype", "shape", "data_offsets"}:
            raise ProvenanceError(f"Safetensors descriptor {name!r} has missing/extra fields")
        dtype = descriptor["dtype"]
        shape = descriptor["shape"]
        offsets = descriptor["data_offsets"]
        if not isinstance(dtype, str) or not dtype or not isinstance(shape, list) or not isinstance(offsets, list) or len(offsets) != 2:
            raise ProvenanceError(f"Safetensors descriptor {name!r} has malformed dtype/shape/offsets")
        if any(type(dimension) is not int or dimension < 0 for dimension in shape):
            raise ProvenanceError(f"Safetensors descriptor {name!r} has invalid dimensions")
        if any(type(offset) is not int or offset < 0 for offset in offsets):
            raise ProvenanceError(f"Safetensors descriptor {name!r} has invalid offsets")
        begin, end = offsets
        if begin > end or end > data_size:
            raise ProvenanceError(f"Safetensors descriptor {name!r} has an out-of-bounds range")
        element_count = math.prod(shape) if shape else 1
        if element_count > (1 << 64) - 1:
            raise ProvenanceError(f"Safetensors descriptor {name!r} shape overflows uint64")
        item_size = _SAFETENSORS_ELEMENT_BYTES.get(dtype)
        if item_size is not None and (element_count * item_size != end - begin):
            raise ProvenanceError(f"Safetensors descriptor {name!r} shape/dtype size does not match offsets")
        if item_size is None and dtype not in {"F8_E4M3FN", "F8_E5M2", "F8_E4M3"}:
            # Preserve metadata for the native validator to reject, but keep an explicit marker.
            supported_for_accounting = False
        else:
            supported_for_accounting = True
        ranges.append((begin, end, name))
        dtype_counts[dtype] += 1
        byte_size = end - begin
        materialized_bytes += byte_size
        tensors.append({
            "name": name,
            "dtype": dtype,
            "shape": shape,
            "data_offsets": offsets,
            "data_range_bytes": byte_size,
            "native_supported_dtype": dtype in {"F32", "BF16"},
            "dtype_size_accounting_known": supported_for_accounting,
        })
    if not tensors:
        raise ProvenanceError("Safetensors header contains no tensors")
    ranges.sort()
    for begin, end, name in ranges:
        if begin != previous_end:
            relation = "overlap" if begin < previous_end else "gap"
            raise ProvenanceError(f"Safetensors tensor ranges contain a {relation} before {name!r}")
        previous_end = end
    if previous_end != data_size:
        raise ProvenanceError("Safetensors file has unreferenced trailing payload bytes")
    return {
        "file_size_bytes": file_size,
        "header_size_bytes": header_size,
        "data_section_size_bytes": data_size,
        "tensor_count": len(tensors),
        "dtype_counts": dict(sorted(dtype_counts.items())),
        "tensor_payload_bytes": materialized_bytes,
        "all_dtypes_supported_by_native": all(item["native_supported_dtype"] for item in tensors),
        "tensors": tensors,
    }


def calculate_short_prompt_memory(
    config: Mapping[str, Any],
    inventory: Mapping[str, Any],
    *,
    checkpoint_file_size: int,
    runner: Mapping[str, Any],
    batch_size: int = 1,
    prompt_tokens: int = SHORT_PROMPT_TOKENS,
) -> dict[str, Any]:
    """Estimate actual-metadata tensor payloads; never attempts model materialization."""
    dimensions = {
        key: config.get(key)
        for key in (
            "hidden_size",
            "intermediate_size",
            "num_hidden_layers",
            "num_attention_heads",
            "num_key_value_heads",
            "head_dim",
            "vocab_size",
        )
    }
    if any(type(value) is not int or value <= 0 for value in dimensions.values()):
        raise ProvenanceError("actual model config lacks positive integer memory dimensions")
    hidden = dimensions["hidden_size"]
    intermediate = dimensions["intermediate_size"]
    layers = dimensions["num_hidden_layers"]
    query_heads = dimensions["num_attention_heads"]
    kv_heads = dimensions["num_key_value_heads"]
    head_dim = dimensions["head_dim"]
    vocab = dimensions["vocab_size"]
    if query_heads % kv_heads != 0:
        raise ProvenanceError("actual Qwen3 config has incompatible Q/KV head counts")

    tied = config.get("tie_word_embeddings") is True
    tensor_rows = inventory["tensors"]
    head_row = next((item for item in tensor_rows if item["name"] == "lm_head.weight"), None)
    materialized_weight_bytes = sum(item["data_range_bytes"] for item in tensor_rows)
    if tied and head_row is not None:
        materialized_weight_bytes -= head_row["data_range_bytes"]
    metadata_bytes = max(
        128 * 1024 * 1024,
        inventory["tensor_count"] * 2048
        + sum(len(item["name"].encode("utf-8")) + 128 for item in tensor_rows),
    )
    source_mapping_and_owned_weights = checkpoint_file_size + materialized_weight_bytes
    kv_bytes = 2 * layers * batch_size * kv_heads * head_dim * prompt_tokens * 4
    logits_bytes = batch_size * prompt_tokens * vocab * 4
    # Conservative F32 live activation envelope: six hidden-width values, four
    # intermediate-width values, Q, K, V, attention output, and full logits.
    layer_activation_bytes = 4 * batch_size * prompt_tokens * (
        6 * hidden + 4 * intermediate + query_heads * head_dim + 2 * kv_heads * head_dim
    )
    activation_total = layer_activation_bytes + logits_bytes
    memory_limit = runner.get("effective_memory_limit_bytes")
    current_usage = runner.get(
        "effective_memory_used_bytes", runner.get("cgroup_memory_current_bytes")
    )
    memory_available = runner.get("effective_memory_available_bytes")
    reserve_bytes = (
        math.ceil(memory_limit * MEMORY_SAFETY_RESERVE_PERCENT / 100)
        if isinstance(memory_limit, int) and memory_limit > 0
        else None
    )
    projected_load = source_mapping_and_owned_weights + metadata_bytes
    projected_short_prompt = (
        materialized_weight_bytes + metadata_bytes + kv_bytes + activation_total
    )
    available_after_reserve = None
    if (
        isinstance(memory_limit, int)
        and isinstance(current_usage, int)
        and isinstance(memory_available, int)
        and reserve_bytes is not None
    ):
        measured_allocatable = min(
            max(0, memory_limit - current_usage),
            max(0, memory_available),
        )
        available_after_reserve = max(0, measured_allocatable - reserve_bytes)
    conservative_full_load_fits = (
        projected_load <= available_after_reserve
        if available_after_reserve is not None
        else None
    )
    return {
        "dimensions_from_actual_config": dimensions,
        "batch_size": batch_size,
        "short_prompt_tokens": prompt_tokens,
        "actual_checkpoint_file_size_bytes": checkpoint_file_size,
        "tensor_inventory_payload_bytes": inventory["tensor_payload_bytes"],
        "estimated_materialized_weight_bytes": materialized_weight_bytes,
        "tied_output_head_alias_applied": tied and head_row is not None,
        "conservative_runtime_metadata_overhead_bytes": metadata_bytes,
        "source_mapping_plus_owned_weights_bytes": source_mapping_and_owned_weights,
        "estimated_full_load_peak_bytes_before_other_process_overhead": projected_load,
        "estimated_short_prompt_kv_bytes_f32": kv_bytes,
        "estimated_short_prompt_logits_bytes_f32": logits_bytes,
        "estimated_short_prompt_layer_activation_envelope_bytes_f32": layer_activation_bytes,
        "estimated_post_load_short_prompt_tensor_bytes": projected_short_prompt,
        "effective_memory_limit_bytes": memory_limit,
        "effective_memory_used_bytes": current_usage,
        "cgroup_memory_current_bytes": runner.get("cgroup_memory_current_bytes"),
        "effective_memory_available_bytes": memory_available,
        "required_safety_reserve_bytes": reserve_bytes,
        "available_new_allocation_bytes_after_reserve": available_after_reserve,
        "conservative_full_load_fits_reserve": conservative_full_load_fits,
        "full_weight_materialization_attempted": False,
        "load_decision": (
            "not_attempted_stage_scope"
            if conservative_full_load_fits is True
            else "not_attempted_25_percent_reserve_would_not_remain"
            if conservative_full_load_fits is False
            else "not_attempted_insufficient_resource_measurements"
        ),
        "estimate_notes": [
            "Memory sizing uses actual canonical config and Safetensors ranges; no synthetic dimensions are substituted.",
            "A full source mapping plus separately owned weights and 128 MiB-or-greater metadata allowance are included.",
            "Activation and KV values are F32 payload estimates for batch one and an eight-token prompt; they are not measured RSS.",
            "No model load or inference is performed by this workflow stage, even when the conservative estimate fits.",
        ],
    }


def summarize_provenance_stage(evidence: Mapping[str, Any]) -> str:
    """Return the highest H5.4.1 milestone supported by recorded successful checks."""
    acquisition = evidence.get("acquisition", {})
    validation = evidence.get("validation", {})
    if acquisition.get("status") == "blocked_github_runner_egress":
        return "BLOCKED_GITHUB_RUNNER_EGRESS"
    if acquisition.get("status") == "failed" or acquisition.get("status") == "incomplete":
        return "VALIDATION_FAILED"
    metadata = evidence.get("metadata", {})
    if metadata.get("status") != "captured":
        return "VALIDATION_FAILED"
    files = evidence.get("files", [])
    if len(files) != len(REQUIRED_FILES) or not all(
        item.get("content_identity_match") is True for item in files
    ):
        return "CANONICAL_METADATA_CAPTURED"
    if acquisition.get("status") != "identities_verified":
        return "CANONICAL_METADATA_CAPTURED"
    required_checks = (
        "resource_preflight",
        "tokenizer_asset_verification",
        "checkpoint_python_structural_validation",
        "native_tokenizer_integration",
        "checkpoint_native_structural_validation",
    )
    if any(validation.get(key, {}).get("conclusion") != "success" for key in required_checks):
        return "CHECKPOINT_PROVENANCE_VERIFIED"
    return "STRUCTURAL_VALIDATION_PASSED"


def format_size(bytes_value: Any) -> str:
    if type(bytes_value) is not int or bytes_value < 0:
        return "unavailable"
    return f"{bytes_value:,} bytes"
