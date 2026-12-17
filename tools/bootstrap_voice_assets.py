#!/usr/bin/env python3
"""Acquire and verify the selected J.A.R.V.I.S. voice assets on a maintainer machine.

This standalone helper is deliberately separate from application startup and
``setup_assets.py``. It downloads only from the official Vosk and Hugging Face
sources, writes to a new user-selected directory outside this checkout, and
never edits ``assets/`` or ``assets.lock.json``.

Examples (PowerShell):
    python tools/bootstrap_voice_assets.py --probe
    python tools/bootstrap_voice_assets.py --download --output C:\\JARVIS-Asset-Bootstrap
    python tools/bootstrap_voice_assets.py --verify-existing --output C:\\JARVIS-Asset-Bootstrap

The report is unsigned. ``--verify-existing`` proves that the files in the
selected directory agree with the report and pass the structural checks; it
cannot authenticate who produced the report or independently prove the
historical network transfers without the raw files and trusted source access.
"""
from __future__ import annotations

import argparse
import base64
import binascii
import hashlib
import html.parser
import http.client
import json
import os
import re
import shutil
import socket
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
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

TOOL_VERSION = "1.1"
REPORT_SCHEMA_VERSION = 2
PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORT_FILENAME = "bootstrap-report.json"

VOSK_CATALOG_URL = "https://alphacephei.com/vosk/models"
VOSK_CATALOG_REVISION = "f10f63bc6d751cf5c4198a7dc88515f40f2d7020"
VOSK_CATALOG_API_URL = (
    "https://api.github.com/repos/alphacep/vosk-space/contents/models.md"
    f"?ref={VOSK_CATALOG_REVISION}"
)
VOSK_CATALOG_SNAPSHOT_URL = (
    "https://github.com/alphacep/vosk-space/blob/"
    f"{VOSK_CATALOG_REVISION}/models.md"
)
PIPER_REPOSITORY = "https://huggingface.co/rhasspy/piper-voices"
PIPER_API_URL = "https://huggingface.co/api/models/rhasspy/piper-voices?blobs=true&files_metadata=true"
PIPER_API_REVISION_URL = (
    "https://huggingface.co/api/models/rhasspy/piper-voices/revision/"
    "{commit}?blobs=true&files_metadata=true"
)
PIPER_VOICE_DOCS_URL = (
    "https://github.com/OHF-Voice/piper1-gpl/blob/"
    "f1c573e11bb793b33ad027496fb7868b992685d7/docs/VOICES.md"
)
PIPER_LICENSING_URL = (
    "https://github.com/OHF-Voice/piper1-gpl/blob/"
    "31c3011967fe18501621032937acdcd6bd358438/docs/LICENSING.md"
)
PIPER_COMMERCIAL_USE_URL = (
    "https://github.com/OHF-Voice/piper1-gpl/blob/"
    "31c3011967fe18501621032937acdcd6bd358438/docs/COMMERCIAL_USE.md"
)

OFFICIAL_DOMAINS: dict[str, tuple[str, ...]] = {
    "vosk": ("alphacephei.com",),
    "huggingface": ("huggingface.co", "hf.co"),
    "github": ("github.com",),
    "github_api": ("api.github.com",),
}

MAX_METADATA_BYTES = 16 * 1024 * 1024
MAX_CATALOG_BYTES = 4 * 1024 * 1024
MAX_DOWNLOAD_ATTEMPTS = 3
DOWNLOAD_TIMEOUT_SECONDS = 60
METADATA_TIMEOUT_SECONDS = 20
DOWNLOAD_CHUNK_BYTES = 1024 * 1024
MAX_DOWNLOAD_BYTES = 1_000_000_000
MAX_VOSK_ARCHIVE_BYTES = 200_000_000
PIPER_MAX_BYTES = {"model": 500_000_000, "config": 2_000_000, "card": 5_000_000}
MAX_ZIP_MEMBERS = 20_000
MAX_ZIP_MEMBER_BYTES = 512 * 1024 * 1024
MAX_ZIP_TOTAL_BYTES = 1024 * 1024 * 1024
MAX_ZIP_COMPRESSION_RATIO = 250
MAX_ZIP_PATH_LENGTH = 1024
MAX_ZIP_PATH_DEPTH = 32
MAX_AUDIT_TEXT_BYTES = 256 * 1024
MAX_REPORT_BYTES = 8 * 1024 * 1024
MAX_CARD_SECTION_CHARS = 20_000
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_COMMIT_RE = re.compile(r"^[0-9a-f]{40}$")

VOSK_SPECS: tuple[dict[str, Any], ...] = (
    {
        "asset_id": "vosk_ru_archive",
        "filename": "vosk-model-small-ru-0.22.zip",
        "source_url": "https://alphacephei.com/vosk/models/vosk-model-small-ru-0.22.zip",
        "version": "vosk-model-small-ru-0.22",
        "model_root": "vosk-model-small-ru-0.22",
        "max_bytes": MAX_VOSK_ARCHIVE_BYTES,
        "required_files": (
            "am/final.mdl",
            "conf/mfcc.conf",
            "conf/model.conf",
            "graph/HCLr.fst",
            "graph/Gr.fst",
            "graph/phones/word_boundary.int",
        ),
    },
    {
        "asset_id": "vosk_en_archive",
        "filename": "vosk-model-small-en-us-0.15.zip",
        "source_url": "https://alphacephei.com/vosk/models/vosk-model-small-en-us-0.15.zip",
        "version": "vosk-model-small-en-us-0.15",
        "model_root": "vosk-model-small-en-us-0.15",
        "max_bytes": MAX_VOSK_ARCHIVE_BYTES,
        "required_files": (
            "am/final.mdl",
            "conf/mfcc.conf",
            "conf/model.conf",
            "graph/HCLr.fst",
            "graph/Gr.fst",
            "graph/phones/word_boundary.int",
        ),
    },
)

PIPER_SPECS: tuple[dict[str, str], ...] = (
    {
        "asset_id": "piper_ru_model",
        "voice": "ru_RU-denis-medium",
        "role": "model",
        "repo_path": "ru/ru_RU/denis/medium/ru_RU-denis-medium.onnx",
        "filename": "ru_RU-denis-medium.onnx",
    },
    {
        "asset_id": "piper_ru_config",
        "voice": "ru_RU-denis-medium",
        "role": "config",
        "repo_path": "ru/ru_RU/denis/medium/ru_RU-denis-medium.onnx.json",
        "filename": "ru_RU-denis-medium.onnx.json",
    },
    {
        "asset_id": "piper_ru_card",
        "voice": "ru_RU-denis-medium",
        "role": "card",
        "repo_path": "ru/ru_RU/denis/medium/MODEL_CARD",
        "filename": "ru_RU-denis-medium.MODEL_CARD",
    },
    {
        "asset_id": "piper_en_model",
        "voice": "en_US-joe-medium",
        "role": "model",
        "repo_path": "en/en_US/joe/medium/en_US-joe-medium.onnx",
        "filename": "en_US-joe-medium.onnx",
    },
    {
        "asset_id": "piper_en_config",
        "voice": "en_US-joe-medium",
        "role": "config",
        "repo_path": "en/en_US/joe/medium/en_US-joe-medium.onnx.json",
        "filename": "en_US-joe-medium.onnx.json",
    },
    {
        "asset_id": "piper_en_card",
        "voice": "en_US-joe-medium",
        "role": "card",
        "repo_path": "en/en_US/joe/medium/MODEL_CARD",
        "filename": "en_US-joe-medium.MODEL_CARD",
    },
)

ALL_SPECS: tuple[dict[str, Any], ...] = (*VOSK_SPECS, *PIPER_SPECS)
SPEC_BY_ID = {spec["asset_id"]: spec for spec in ALL_SPECS}
EXPECTED_OUTPUT_FILES = {spec["filename"] for spec in ALL_SPECS} | {REPORT_FILENAME}


class BootstrapError(RuntimeError):
    """A source, transfer, report, or structural verification error."""


class BootstrapIntegrityError(BootstrapError):
    """Downloaded or transferred bytes fail integrity/structure checks."""


class HttpStatusError(BootstrapError):
    def __init__(self, status: int, *, operation: str, url: str) -> None:
        self.status = status
        try:
            host = urllib.parse.urlsplit(url).hostname or ""
        except ValueError:
            host = ""
        if not re.fullmatch(r"[a-z0-9.-]{1,253}", host):
            host = "unknown host"
        super().__init__(f"official source returned HTTP {status} during {operation} (host: {host})")


@dataclass(frozen=True)
class HttpResult:
    body: bytes
    status: int
    final_scheme: str
    final_host: str
    headers: dict[str, str]
    redirect_chain: tuple[dict[str, Any], ...]
    truncated: bool = False


@dataclass(frozen=True)
class DownloadResult:
    size_bytes: int
    sha256: str
    final_scheme: str
    final_host: str
    publisher_sha256: str | None
    redirect_chain: tuple[dict[str, Any], ...]


class _SafeRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Follow only HTTPS redirects to the official source's own domain family."""

    max_redirections = 8
    max_repeats = 5

    def __init__(self, official_domains: Sequence[str]) -> None:
        super().__init__()
        self.official_domains = tuple(official_domains)
        self.chain: list[dict[str, Any]] = []

    def redirect_request(
        self,
        request: urllib.request.Request,
        response: Any,
        code: int,
        message: str,
        headers: Any,
        new_url: str,
    ) -> urllib.request.Request | None:
        target_url = urllib.parse.urljoin(request.full_url, new_url)
        _validate_https_url(target_url, self.official_domains, "redirect")
        source = urllib.parse.urlsplit(request.full_url)
        target = urllib.parse.urlsplit(target_url)
        self.chain.append(
            {
                "status": int(code),
                "from_scheme": source.scheme,
                "from_host": (source.hostname or "").lower(),
                "to_scheme": target.scheme,
                "to_host": (target.hostname or "").lower(),
            }
        )
        return super().redirect_request(request, response, code, message, headers, target_url)


def _host_is_within(host: str, domains: Sequence[str]) -> bool:
    lowered = host.lower().rstrip(".")
    return any(lowered == domain or lowered.endswith("." + domain) for domain in domains)


def _validate_https_url(
    url: str,
    official_domains: Sequence[str],
    description: str,
    *,
    allow_query: bool = True,
) -> urllib.parse.SplitResult:
    try:
        parsed = urllib.parse.urlsplit(url)
        port = parsed.port
    except (TypeError, ValueError) as error:
        raise BootstrapIntegrityError(f"{description} URL is malformed") from error
    host = parsed.hostname.lower() if parsed.hostname else ""
    if (
        parsed.scheme.lower() != "https"
        or not host
        or not _host_is_within(host, official_domains)
        or parsed.username is not None
        or parsed.password is not None
        or port not in (None, 443)
        or parsed.fragment
        or (parsed.query and not allow_query)
        or any(ord(char) < 32 for char in url)
    ):
        raise BootstrapIntegrityError(f"{description} is not an allowed official HTTPS URL")
    return parsed


@contextmanager
def _open_http_response(
    url: str,
    *,
    method: str = "GET",
    headers: Mapping[str, str] | None = None,
    official_domains: Sequence[str],
    timeout: int,
) -> Iterator[tuple[Any, tuple[dict[str, Any], ...]]]:
    _validate_https_url(url, official_domains, "request")
    handler = _SafeRedirectHandler(official_domains)
    # Disable environment-configured proxies. The helper contacts the official
    # hosts directly and never imports credentials, cookies, or proxy settings.
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), handler)
    request_headers = {
        "User-Agent": "JARVIS-voice-asset-bootstrap/1.0",
        "Accept-Encoding": "identity",
        "Accept": "application/json, text/html, */*;q=0.1",
    }
    request_headers.update(headers or {})
    request = urllib.request.Request(url, headers=request_headers, method=method)
    response = opener.open(request, timeout=timeout)
    try:
        final = urllib.parse.urlsplit(response.geturl())
        _validate_https_url(response.geturl(), official_domains, "final response")
        yield response, tuple(handler.chain)
    finally:
        response.close()


def _request_metadata(
    url: str,
    *,
    official_domains: Sequence[str],
    method: str = "GET",
    headers: Mapping[str, str] | None = None,
    max_body_bytes: int = MAX_METADATA_BYTES,
    allow_truncated_body: bool = False,
) -> HttpResult:
    try:
        with _open_http_response(
            url,
            method=method,
            headers=headers,
            official_domains=official_domains,
            timeout=METADATA_TIMEOUT_SECONDS,
        ) as (response, redirects):
            response_headers = {key.lower(): value for key, value in response.headers.items()}
            body = b""
            truncated = False
            if method.upper() != "HEAD" and max_body_bytes >= 0:
                body = response.read(max_body_bytes + 1)
                if len(body) > max_body_bytes:
                    if not allow_truncated_body:
                        raise BootstrapIntegrityError("official metadata response exceeded its size limit")
                    body = body[:max_body_bytes]
                    truncated = True
            final = urllib.parse.urlsplit(response.geturl())
            return HttpResult(
                body=body,
                status=int(getattr(response, "status", 200)),
                final_scheme=final.scheme.lower(),
                final_host=(final.hostname or "").lower(),
                headers=response_headers,
                redirect_chain=redirects,
                truncated=truncated,
            )
    except urllib.error.HTTPError as error:
        status = int(error.code)
        error.close()
        raise HttpStatusError(status, operation=f"metadata {method}", url=error.geturl()) from None
    except BootstrapError:
        raise
    except (urllib.error.URLError, TimeoutError, ConnectionError, OSError, http.client.HTTPException) as error:
        raise BootstrapError(f"official HTTPS request failed ({type(error).__name__})") from None


def _strict_json_bytes(data: bytes, description: str) -> Any:
    def reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("duplicate key")
            result[key] = value
        return result

    try:
        return json.loads(data.decode("utf-8"), object_pairs_hook=reject_duplicate_keys)
    except (UnicodeError, json.JSONDecodeError, ValueError) as error:
        raise BootstrapIntegrityError(f"{description} is not strict UTF-8 JSON") from error


def _request_json(
    url: str,
    *,
    official_domains: Sequence[str],
    headers: Mapping[str, str] | None = None,
) -> tuple[Any, HttpResult]:
    result = _request_metadata(
        url,
        official_domains=official_domains,
        headers=headers,
        max_body_bytes=MAX_METADATA_BYTES,
    )
    return _strict_json_bytes(result.body, "official API response"), result


def _positive_int(value: Any) -> bool:
    return type(value) is int and value > 0


def _full_commit(value: Any) -> bool:
    return isinstance(value, str) and _COMMIT_RE.fullmatch(value) is not None


def _normalize_lfs_sha256(lfs: Mapping[str, Any]) -> str | None:
    candidates: list[str] = []
    for value in (lfs.get("sha256"), lfs.get("oid"), lfs.get("sha")):
        if not isinstance(value, str):
            continue
        match = re.fullmatch(r"(?:sha256:)?([0-9a-fA-F]{64})", value.strip())
        if match:
            candidates.append(match.group(1).lower())
    unique = set(candidates)
    if len(unique) > 1:
        raise BootstrapIntegrityError("Hugging Face returned conflicting SHA-256 metadata for a file")
    return next(iter(unique), None)


def parse_piper_repository_metadata(
    payload: Any,
    *,
    expected_revision: str | None = None,
) -> dict[str, Any]:
    """Parse a Hub API repository snapshot and require all six paths at one full SHA."""
    if not isinstance(payload, dict):
        raise BootstrapIntegrityError("Piper Hub API metadata must be a JSON object")
    commit = payload.get("sha")
    if not _full_commit(commit):
        raise BootstrapIntegrityError("Piper Hub API did not return a full immutable commit SHA")
    if expected_revision is not None and (not _full_commit(expected_revision) or commit != expected_revision):
        raise BootstrapIntegrityError("Piper revision metadata does not match the requested immutable commit")
    siblings = payload.get("siblings")
    if not isinstance(siblings, list):
        raise BootstrapIntegrityError("Piper Hub API metadata has no file listing")

    by_path: dict[str, Mapping[str, Any]] = {}
    for item in siblings:
        if not isinstance(item, dict) or not isinstance(item.get("rfilename"), str):
            raise BootstrapIntegrityError("Piper Hub API returned a malformed file entry")
        path = item["rfilename"]
        if path in by_path:
            raise BootstrapIntegrityError("Piper Hub API returned duplicate file paths")
        by_path[path] = item

    files: dict[str, dict[str, Any]] = {}
    missing: list[str] = []
    for spec in PIPER_SPECS:
        source = by_path.get(spec["repo_path"])
        if source is None:
            missing.append(spec["repo_path"])
            continue
        raw_size = source.get("size")
        if raw_size is not None and not _positive_int(raw_size):
            raise BootstrapIntegrityError(f"Piper API supplied an invalid size for {spec['repo_path']}")
        lfs = source.get("lfs")
        if lfs is not None and not isinstance(lfs, dict):
            raise BootstrapIntegrityError(f"Piper API supplied malformed LFS metadata for {spec['repo_path']}")
        lfs = lfs or {}
        lfs_size = lfs.get("size")
        if lfs_size is not None and not _positive_int(lfs_size):
            raise BootstrapIntegrityError(f"Piper API supplied an invalid LFS size for {spec['repo_path']}")
        if raw_size is not None and lfs_size is not None and raw_size != lfs_size:
            raise BootstrapIntegrityError(f"Piper API size metadata conflicts for {spec['repo_path']}")
        lfs_sha = _normalize_lfs_sha256(lfs)
        xet_hash = source.get("xetHash") or source.get("xet_hash")
        if xet_hash is not None and (not isinstance(xet_hash, str) or not xet_hash.strip()):
            raise BootstrapIntegrityError(f"Piper API supplied invalid Xet metadata for {spec['repo_path']}")
        blob_id = source.get("blobId") or source.get("blob_id")
        if blob_id is not None and not isinstance(blob_id, str):
            raise BootstrapIntegrityError(f"Piper API supplied invalid Git blob metadata for {spec['repo_path']}")
        if lfs:
            storage = "git-lfs"
        elif xet_hash:
            storage = "xet"
        elif blob_id:
            storage = "git-blob"
        else:
            storage = "unknown"
        last_commit = source.get("lastCommit")
        if isinstance(last_commit, dict):
            last_commit = last_commit.get("oid")
        if last_commit is not None and not isinstance(last_commit, str):
            raise BootstrapIntegrityError(f"Piper API supplied invalid file commit metadata for {spec['repo_path']}")
        files[spec["asset_id"]] = {
            "repo_path": spec["repo_path"],
            "reported_size_bytes": lfs_size if lfs_size is not None else raw_size,
            "raw_reported_size_bytes": raw_size,
            "lfs_size_bytes": lfs_size,
            "lfs_oid": lfs.get("oid") if isinstance(lfs.get("oid"), str) else None,
            "lfs_sha256": lfs_sha,
            "xet_hash": xet_hash,
            "git_blob_id": blob_id,
            "storage_kind": storage,
            "last_commit_sha": last_commit,
        }
    if missing:
        raise BootstrapIntegrityError(
            "Piper immutable revision is missing selected paths: " + ", ".join(missing)
        )
    if len(files) != len(PIPER_SPECS):
        raise BootstrapIntegrityError("Piper metadata did not resolve the exact six selected files")
    return {"commit_sha": commit, "files": files}


def discover_piper_revision() -> tuple[dict[str, Any], dict[str, Any]]:
    """Resolve Hub HEAD once, then query and validate that exact immutable revision."""
    head_payload, head_response = _request_json(PIPER_API_URL, official_domains=OFFICIAL_DOMAINS["huggingface"])
    if not isinstance(head_payload, dict) or not _full_commit(head_payload.get("sha")):
        raise BootstrapIntegrityError("Piper Hub API did not identify a full repository HEAD commit")
    commit = head_payload["sha"]
    revision_url = PIPER_API_REVISION_URL.format(commit=commit)
    revision_payload, revision_response = _request_json(
        revision_url, official_domains=OFFICIAL_DOMAINS["huggingface"]
    )
    parsed = parse_piper_repository_metadata(revision_payload, expected_revision=commit)
    sources = {
        "head_api_url": PIPER_API_URL,
        "head_api_status": head_response.status,
        "head_api_final_host": head_response.final_host,
        "head_api_final_scheme": head_response.final_scheme,
        "head_api_redirect_chain": list(head_response.redirect_chain),
        "revision_api_url": revision_url,
        "revision_api_status": revision_response.status,
        "revision_api_final_host": revision_response.final_host,
        "revision_api_final_scheme": revision_response.final_scheme,
        "revision_api_redirect_chain": list(revision_response.redirect_chain),
    }
    return parsed, sources


def _sha256_from_digest_header(value: str) -> str | None:
    for part in value.split(","):
        match = re.match(r"\s*sha-256\s*=\s*(.+?)\s*$", part, re.IGNORECASE)
        if not match:
            continue
        encoded = match.group(1).strip()
        if encoded.startswith(":") and encoded.endswith(":"):
            encoded = encoded[1:-1]
        encoded = encoded.strip('"')
        try:
            decoded = base64.b64decode(encoded, validate=True)
        except (binascii.Error, ValueError):
            continue
        if len(decoded) == 32:
            return decoded.hex()
    return None


def sha256_from_http_headers(headers: Mapping[str, str]) -> str | None:
    """Recognize explicit SHA-256 headers; never interpret a bare ETag as a digest."""
    candidates: set[str] = set()
    for key, value in headers.items():
        lowered = key.lower()
        if lowered in {"x-checksum-sha256", "x-amz-meta-sha256"}:
            candidate = value.strip().lower()
            if _SHA256_RE.fullmatch(candidate):
                candidates.add(candidate)
        elif lowered in {"digest", "content-digest"}:
            candidate = _sha256_from_digest_header(value)
            if candidate is not None:
                candidates.add(candidate)
    if len(candidates) > 1:
        raise BootstrapIntegrityError("official HTTP response contains conflicting SHA-256 headers")
    return next(iter(candidates), None)


class _CatalogParser(html.parser.HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.rows: list[dict[str, Any]] = []
        self._row: dict[str, Any] | None = None
        self._anchor_index: int | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        lowered = tag.lower()
        if lowered == "tr":
            self._row = {"text_parts": [], "links": []}
            self._anchor_index = None
        elif self._row is not None and lowered == "a":
            href = next((value for key, value in attrs if key.lower() == "href"), None)
            if href:
                self._row["links"].append({"href": href, "text_parts": []})
                self._anchor_index = len(self._row["links"]) - 1

    def handle_data(self, data: str) -> None:
        if self._row is not None:
            self._row["text_parts"].append(data)
            if self._anchor_index is not None:
                self._row["links"][self._anchor_index]["text_parts"].append(data)

    def handle_endtag(self, tag: str) -> None:
        lowered = tag.lower()
        if lowered == "a":
            self._anchor_index = None
        elif lowered == "tr" and self._row is not None:
            row = self._row
            row_text = " ".join(" ".join(row["text_parts"]).split())
            links = [
                {"href": item["href"], "text": " ".join(" ".join(item["text_parts"]).split())}
                for item in row["links"]
            ]
            self.rows.append({"text": row_text, "links": links})
            self._row = None
            self._anchor_index = None


def _catalog_rows(content: str) -> list[dict[str, Any]]:
    parser = _CatalogParser()
    parser.feed(content)
    parser.close()
    if parser.rows:
        return parser.rows
    # The pinned official catalogue is Markdown. Preserve one line per table row.
    markdown_rows: list[dict[str, Any]] = []
    for line in content.splitlines():
        if not line.strip():
            continue
        links = [
            {"href": match.group(2), "text": match.group(1)}
            for match in re.finditer(r"\[([^\]]+)\]\(([^)]+)\)", line)
        ]
        markdown_rows.append({"text": line.strip(), "links": links})
    return markdown_rows


def _catalog_entry(content: str, spec: Mapping[str, Any]) -> dict[str, Any]:
    candidates = [
        row for row in _catalog_rows(content)
        if spec["version"].lower() in row["text"].lower()
        or spec["filename"].lower() in row["text"].lower()
    ]
    if not candidates:
        raise BootstrapIntegrityError(f"official Vosk catalogue does not list {spec['version']}")
    text = candidates[0]["text"]
    digest_match = re.search(
        r"sha\s*[-_ ]?\s*256(?:sum)?\s*(?:is|:|=)?\s*([0-9a-f]{64})",
        text,
        re.IGNORECASE,
    )
    signature_links: list[str] = []
    checksum_links: list[str] = []
    for row in candidates:
        for link in row["links"]:
            href = urllib.parse.urljoin(VOSK_CATALOG_URL, link["href"])
            parsed = urllib.parse.urlsplit(href)
            marker = (link["href"] + " " + link["text"]).lower()
            if any(token in marker for token in (".asc", ".sig", ".gpg", "signature", "signed")):
                if parsed.scheme == "https" and _host_is_within(parsed.hostname or "", OFFICIAL_DOMAINS["vosk"]):
                    signature_links.append(href)
            elif any(token in marker for token in ("sha256", "sha-256", "checksum")):
                if parsed.scheme == "https" and _host_is_within(parsed.hostname or "", OFFICIAL_DOMAINS["vosk"]):
                    checksum_links.append(href)
    return {
        "entry_text": text[:4096],
        "sha256": digest_match.group(1).lower() if digest_match else None,
        "checksum_links": sorted(set(checksum_links)),
        "signature_links": sorted(set(signature_links)),
        "display_size_text": _catalog_display_size(text),
    }


def _catalog_display_size(text: str) -> str | None:
    match = re.search(r"\b\d+(?:\.\d+)?\s*(?:MB|GB|M|G)\b", text, re.IGNORECASE)
    return " ".join(match.group(0).split()) if match else None


def _parse_checksum_sidecar(body: bytes) -> str:
    try:
        text = body.decode("ascii").strip()
    except UnicodeError as error:
        raise BootstrapIntegrityError("official checksum sidecar is not ASCII text") from error
    hashes = set(re.findall(r"(?<![0-9a-fA-F])[0-9a-fA-F]{64}(?![0-9a-fA-F])", text))
    if len(hashes) != 1:
        raise BootstrapIntegrityError("official checksum sidecar did not contain exactly one SHA-256 value")
    return next(iter(hashes)).lower()


def _github_vosk_catalog() -> tuple[str, dict[str, Any]]:
    headers = {
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    result = _request_metadata(
        VOSK_CATALOG_API_URL,
        official_domains=OFFICIAL_DOMAINS["github_api"],
        headers=headers,
        max_body_bytes=MAX_CATALOG_BYTES,
    )
    payload = _strict_json_bytes(result.body, "official Vosk catalogue API response")
    if (
        not isinstance(payload, dict)
        or payload.get("encoding") != "base64"
        or not isinstance(payload.get("content"), str)
    ):
        raise BootstrapIntegrityError("official Vosk catalogue API returned an unexpected file object")
    try:
        content = base64.b64decode(payload["content"], validate=False).decode("utf-8")
    except (binascii.Error, UnicodeError) as error:
        raise BootstrapIntegrityError("official Vosk catalogue file could not be decoded") from error
    return content, {
        "url": VOSK_CATALOG_API_URL,
        "snapshot_url": VOSK_CATALOG_SNAPSHOT_URL,
        "revision": VOSK_CATALOG_REVISION,
        "file_blob_sha": payload.get("sha") if isinstance(payload.get("sha"), str) else None,
        "status": result.status,
        "final_scheme": result.final_scheme,
        "final_host": result.final_host,
        "redirect_chain": list(result.redirect_chain),
    }


def _probe_archive_endpoint(spec: Mapping[str, Any]) -> HttpResult:
    try:
        return _request_metadata(
            spec["source_url"],
            official_domains=OFFICIAL_DOMAINS["vosk"],
            method="HEAD",
            max_body_bytes=0,
        )
    except HttpStatusError as error:
        if error.status not in {405, 501}:
            raise
    return _request_metadata(
        spec["source_url"],
        official_domains=OFFICIAL_DOMAINS["vosk"],
        method="GET",
        headers={"Range": "bytes=0-0"},
        max_body_bytes=1,
        allow_truncated_body=True,
    )


def _merge_publisher_sha(candidates: Sequence[tuple[str, str | None]]) -> tuple[str | None, list[str]]:
    values: dict[str, list[str]] = {}
    for source, digest in candidates:
        if digest is not None:
            if not _SHA256_RE.fullmatch(digest):
                raise BootstrapIntegrityError("official source supplied an invalid SHA-256 value")
            values.setdefault(digest, []).append(source)
    if len(values) > 1:
        raise BootstrapIntegrityError("official Vosk sources disagree about the archive SHA-256")
    if not values:
        return None, []
    digest, sources = next(iter(values.items()))
    return digest, sorted(sources)


def _collect_vosk_source_metadata(*, require_archive_reachability: bool) -> dict[str, Any]:
    pinned_catalog, catalog_meta = _github_vosk_catalog()
    catalog_meta["catalog_url"] = VOSK_CATALOG_URL
    catalog_meta["catalog_retrieved_from_live_host"] = False

    live_catalog_meta: dict[str, Any]
    try:
        live = _request_metadata(
            VOSK_CATALOG_URL,
            official_domains=OFFICIAL_DOMAINS["vosk"],
            max_body_bytes=MAX_CATALOG_BYTES,
        )
        live_text = live.body.decode("utf-8", errors="replace")
        live_catalog_meta = {
            "reachable": True,
            "status": live.status,
            "final_scheme": live.final_scheme,
            "final_host": live.final_host,
            "redirect_chain": list(live.redirect_chain),
            "selected_rows": {},
        }
        catalog_meta["catalog_retrieved_from_live_host"] = True
    except BootstrapError as error:
        live_text = ""
        live_catalog_meta = {
            "reachable": False,
            "error_type": type(error).__name__,
            "selected_rows": {},
        }

    archives: dict[str, Any] = {}
    for spec in VOSK_SPECS:
        pinned_entry = _catalog_entry(pinned_catalog, spec)
        live_entry: dict[str, Any] | None = None
        if live_text:
            try:
                live_entry = _catalog_entry(live_text, spec)
            except BootstrapIntegrityError:
                live_entry = None
        if live_entry is not None:
            live_catalog_meta["selected_rows"][spec["asset_id"]] = live_entry["entry_text"]

        checksum_candidates: list[tuple[str, str | None]] = [
            ("pinned-official-catalogue-row", pinned_entry["sha256"]),
        ]
        signature_links = list(pinned_entry["signature_links"])
        checksum_links = list(pinned_entry["checksum_links"])
        if live_entry is not None:
            checksum_candidates.append(("live-official-catalogue-row", live_entry["sha256"]))
            signature_links.extend(live_entry["signature_links"])
            checksum_links.extend(live_entry["checksum_links"])

        sidecar_records: list[dict[str, str]] = []
        for sidecar_url in sorted(set(checksum_links)):
            sidecar = _request_metadata(
                sidecar_url,
                official_domains=OFFICIAL_DOMAINS["vosk"],
                max_body_bytes=8192,
            )
            sidecar_sha = _parse_checksum_sidecar(sidecar.body)
            checksum_candidates.append(("official-catalogue-linked-checksum-sidecar", sidecar_sha))
            sidecar_records.append({
                "url": sidecar_url,
                "sha256": sidecar_sha,
                "final_host": sidecar.final_host,
            })

        endpoint: HttpResult | None = None
        endpoint_error: BootstrapError | None = None
        try:
            endpoint = _probe_archive_endpoint(spec)
        except BootstrapError as error:
            endpoint_error = error
            if require_archive_reachability:
                raise BootstrapError(f"official Vosk endpoint unavailable for {spec['asset_id']}") from None
        endpoint_sha = sha256_from_http_headers(endpoint.headers) if endpoint else None
        if endpoint_sha is not None:
            checksum_candidates.append(("official-archive-response-digest-header", endpoint_sha))
        publisher_sha, publisher_sources = _merge_publisher_sha(checksum_candidates)

        # A discovered detached signature cannot be treated as a hash. This
        # dependency-free helper will not claim it validated a signature.
        signature_links = sorted(set(signature_links))
        archives[spec["asset_id"]] = {
            "asset_id": spec["asset_id"],
            "source_url": spec["source_url"],
            "publisher_sha256": publisher_sha,
            "publisher_sha256_sources": publisher_sources,
            "signature_links": signature_links,
            "checksum_sidecars": sidecar_records,
            "catalog_entry": pinned_entry["entry_text"],
            "catalog_display_size_text": pinned_entry["display_size_text"],
            "catalog_digest_observed": bool(pinned_entry["sha256"] or (live_entry and live_entry["sha256"])),
            "live_catalog_entry": live_entry["entry_text"] if live_entry else None,
            "endpoint_reachable": endpoint is not None,
            "endpoint_status": endpoint.status if endpoint else None,
            "endpoint_final_scheme": endpoint.final_scheme if endpoint else None,
            "endpoint_final_host": endpoint.final_host if endpoint else None,
            "endpoint_redirect_chain": list(endpoint.redirect_chain) if endpoint else [],
            "endpoint_content_length_bytes": _header_positive_int(endpoint.headers.get("content-length")) if endpoint else None,
            "endpoint_header_sha256": endpoint_sha,
            "endpoint_digest_observation": "sha256_header" if endpoint_sha else "no_sha256_header_observed",
            "endpoint_error_type": type(endpoint_error).__name__ if endpoint_error else None,
            "publisher_digest_observation": "observed" if publisher_sha else "not_observed_in_checked_official_metadata",
        }
        live_catalog_meta.setdefault("archive_checks", {})[spec["asset_id"]] = {
            "reachable": endpoint is not None,
            "final_scheme": endpoint.final_scheme if endpoint else None,
            "final_host": endpoint.final_host if endpoint else None,
            "status": endpoint.status if endpoint else None,
            "redirect_chain": list(endpoint.redirect_chain) if endpoint else [],
        }

        if signature_links and require_archive_reachability:
            # Do not create a project digest while an official detached
            # signature is advertised but unverified.
            raise BootstrapError(
                f"official Vosk signature metadata exists for {spec['asset_id']}; "
                "this standard-library helper cannot authenticate that signature"
            )

    return {
        "pinned_catalog": catalog_meta,
        "live_catalog": live_catalog_meta,
        "archives": archives,
    }


def _header_positive_int(value: str | None) -> int | None:
    if value is None or not value.isdigit():
        return None
    number = int(value)
    return number if number > 0 else None


def _allowed_output_directory(path: Path, *, must_exist: bool) -> Path:
    lexical = path.expanduser().absolute()
    if lexical.is_symlink():
        raise BootstrapError("bootstrap output path must not be a symbolic link")
    candidate = lexical.resolve(strict=False)
    root = PROJECT_ROOT.resolve(strict=False)
    if candidate == root or root in candidate.parents:
        raise BootstrapError("bootstrap output must be outside the repository checkout")
    if candidate == Path(candidate.anchor):
        raise BootstrapError("refusing to use a filesystem root as bootstrap output")
    if must_exist:
        if candidate.is_symlink() or not candidate.is_dir():
            raise BootstrapError("existing bootstrap output must be a real directory")
    elif candidate.exists() or candidate.is_symlink():
        raise BootstrapError("download output already exists; choose a new empty destination")
    return candidate


def _open_regular_file(path: Path, description: str):
    if path.is_symlink():
        raise BootstrapIntegrityError(f"{description} must not be a symbolic link")
    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(path, flags)
    except OSError as error:
        raise BootstrapIntegrityError(f"could not open regular {description}") from error
    try:
        if not stat.S_ISREG(os.fstat(descriptor).st_mode):
            raise BootstrapIntegrityError(f"{description} is not a regular file")
        return os.fdopen(descriptor, "rb")
    except Exception:
        os.close(descriptor)
        raise


def measure_file(path: Path | str, *, max_bytes: int = MAX_DOWNLOAD_BYTES) -> tuple[int, str]:
    file_path = Path(path)
    try:
        with _open_regular_file(file_path, file_path.name) as source:
            size = os.fstat(source.fileno()).st_size
            if size <= 0 or size > max_bytes:
                raise BootstrapIntegrityError(f"{file_path.name} has an invalid or excessive byte size")
            digest = hashlib.sha256()
            counted = 0
            while True:
                chunk = source.read(DOWNLOAD_CHUNK_BYTES)
                if not chunk:
                    break
                counted += len(chunk)
                if counted > max_bytes:
                    raise BootstrapIntegrityError(f"{file_path.name} exceeds its byte limit")
                digest.update(chunk)
    except BootstrapError:
        raise
    except OSError as error:
        raise BootstrapIntegrityError(f"could not read {file_path.name}") from error
    if counted != size:
        raise BootstrapIntegrityError(f"{file_path.name} changed while it was being measured")
    return size, digest.hexdigest()


def _fsync_parent(directory: Path) -> None:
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


def download_http_asset(
    url: str,
    destination: Path | str,
    *,
    official_domains: Sequence[str],
    max_bytes: int,
    expected_size: int | None = None,
    expected_sha256: str | None = None,
    attempts: int = MAX_DOWNLOAD_ATTEMPTS,
    sleep_seconds: float = 1.0,
) -> DownloadResult:
    """Stream one official file to a unique same-directory temp, verify, then atomically install."""
    target = Path(destination)
    _validate_https_url(url, official_domains, "asset source")
    if not _positive_int(max_bytes) or max_bytes > MAX_DOWNLOAD_BYTES:
        raise ValueError("download byte limit is invalid")
    if expected_size is not None and (not _positive_int(expected_size) or expected_size > max_bytes):
        raise BootstrapIntegrityError("upstream file size is outside the configured byte limit")
    if expected_sha256 is not None and not _SHA256_RE.fullmatch(expected_sha256):
        raise BootstrapIntegrityError("upstream SHA-256 metadata is malformed")
    if type(attempts) is not int or attempts < 1 or attempts > 5:
        raise ValueError("download attempts must be from one to five")
    if target.exists() or target.is_symlink():
        raise BootstrapError(f"refusing to overwrite existing output file {target.name}")
    target.parent.mkdir(parents=True, exist_ok=True)

    last_error: BootstrapError | None = None
    for attempt in range(1, attempts + 1):
        temporary_name: str | None = None
        try:
            descriptor, temporary_name = tempfile.mkstemp(
                prefix=f".{target.name}.", suffix=".part", dir=target.parent
            )
            digest = hashlib.sha256()
            received = 0
            final_host = ""
            final_scheme = ""
            redirect_chain: tuple[dict[str, Any], ...] = ()
            publisher_header_digest: str | None = None
            with os.fdopen(descriptor, "wb") as output:
                with _open_http_response(
                    url,
                    official_domains=official_domains,
                    timeout=DOWNLOAD_TIMEOUT_SECONDS,
                ) as (response, redirects):
                    final = urllib.parse.urlsplit(response.geturl())
                    final_host = (final.hostname or "").lower()
                    final_scheme = final.scheme.lower()
                    redirect_chain = redirects
                    response_headers = {key.lower(): value for key, value in response.headers.items()}
                    publisher_header_digest = sha256_from_http_headers(response_headers)
                    if publisher_header_digest and expected_sha256 and publisher_header_digest != expected_sha256:
                        raise BootstrapIntegrityError("official response SHA-256 header conflicts with upstream metadata")
                    if response_headers.get("content-length"):
                        raw_length = response_headers["content-length"]
                        if not raw_length.isdigit():
                            raise BootstrapIntegrityError("official response has an invalid Content-Length")
                        content_length = int(raw_length)
                        if content_length > max_bytes:
                            raise BootstrapIntegrityError("official response exceeds its configured byte limit")
                        if expected_size is not None and content_length != expected_size:
                            raise BootstrapIntegrityError("official Content-Length differs from upstream file metadata")
                    while True:
                        chunk = response.read(DOWNLOAD_CHUNK_BYTES)
                        if not chunk:
                            break
                        received += len(chunk)
                        if received > max_bytes or received > MAX_DOWNLOAD_BYTES:
                            raise BootstrapIntegrityError("download exceeded its configured byte limit")
                        if expected_size is not None and received > expected_size:
                            raise BootstrapIntegrityError("download exceeded upstream-reported size")
                        digest.update(chunk)
                        output.write(chunk)
                output.flush()
                os.fsync(output.fileno())
            if received <= 0:
                raise BootstrapIntegrityError("official source returned an empty asset")
            if expected_size is not None and received != expected_size:
                raise BootstrapIntegrityError("download byte count differs from upstream file metadata")
            actual_digest = digest.hexdigest()
            if expected_sha256 is not None and actual_digest != expected_sha256:
                raise BootstrapIntegrityError("downloaded SHA-256 differs from upstream content metadata")
            if publisher_header_digest is not None and actual_digest != publisher_header_digest:
                raise BootstrapIntegrityError("downloaded SHA-256 differs from the official response digest header")
            if final_scheme != "https" or not _host_is_within(final_host, official_domains):
                raise BootstrapIntegrityError("final asset response was not from an allowed official HTTPS host")
            os.replace(temporary_name, target)
            temporary_name = None
            _fsync_parent(target.parent)
            disk_size, disk_digest = measure_file(target, max_bytes=max_bytes)
            if disk_size != received or disk_digest != actual_digest:
                target.unlink(missing_ok=True)
                raise BootstrapIntegrityError("atomically written asset differs from the streamed bytes")
            return DownloadResult(
                size_bytes=disk_size,
                sha256=disk_digest,
                final_scheme=final_scheme,
                final_host=final_host,
                publisher_sha256=publisher_header_digest,
                redirect_chain=redirect_chain,
            )
        except urllib.error.HTTPError as error:
            status = int(error.code)
            error.close()
            operation = f"asset download {target.name!r}"
            failure = HttpStatusError(status, operation=operation, url=error.geturl())
            if status not in {408, 425, 429} and not 500 <= status <= 599:
                raise failure from None
            last_error = failure
        except (urllib.error.URLError, TimeoutError, ConnectionError, http.client.IncompleteRead) as error:
            last_error = BootstrapError(f"official asset transfer interrupted ({type(error).__name__})")
        except BootstrapIntegrityError:
            raise
        except BootstrapError as error:
            last_error = error
        except OSError as error:
            last_error = BootstrapError(f"asset file operation failed ({type(error).__name__})")
        finally:
            if temporary_name is not None:
                try:
                    os.unlink(temporary_name)
                except FileNotFoundError:
                    pass
        if attempt < attempts:
            time.sleep(min(sleep_seconds * attempt, 8.0))
    raise BootstrapError(
        f"asset transfer failed after {attempts} bounded attempts ({last_error if last_error else 'unknown error'})"
    ) from None


def _safe_zip_component(component: str) -> bool:
    if (
        not component
        or component in {".", ".."}
        or component.rstrip(" .") != component
        or any(ord(char) < 32 for char in component)
        or any(char in '<>:"|?*\\' for char in component)
    ):
        return False
    stem = component.split(".", 1)[0].upper()
    return (
        stem not in {"CON", "PRN", "AUX", "NUL"}
        and re.fullmatch(r"(?:COM|LPT)[1-9]", stem) is None
    )


def _is_audit_document(path: str) -> bool:
    name = path.rsplit("/", 1)[-1].lower()
    return (
        name.startswith(("license", "licence", "notice", "copying", "copyright", "attribution", "readme"))
        or Path(name).suffix in {".md", ".txt", ".rst", ".pdf"}
    )


def _read_zip_member_audit(archive: zipfile.ZipFile, info: zipfile.ZipInfo, path: str) -> dict[str, Any]:
    digest = hashlib.sha256()
    size = 0
    preview = bytearray()
    with archive.open(info, "r") as member:
        while True:
            chunk = member.read(DOWNLOAD_CHUNK_BYTES)
            if not chunk:
                break
            size += len(chunk)
            digest.update(chunk)
            if len(preview) < MAX_AUDIT_TEXT_BYTES:
                preview.extend(chunk[: MAX_AUDIT_TEXT_BYTES - len(preview)])
    if size != info.file_size:
        raise BootstrapIntegrityError(f"ZIP member size mismatch while reading {path}")
    is_text = Path(path.lower()).suffix != ".pdf"
    utf8_valid: bool | None = None
    preview_text: str | None = None
    preview_truncated = size > MAX_AUDIT_TEXT_BYTES
    if is_text:
        try:
            preview_text = bytes(preview).decode("utf-8")
            utf8_valid = not preview_truncated
        except UnicodeError:
            preview_text = bytes(preview).decode("utf-8", errors="replace")
            utf8_valid = False
        preview_text = preview_text[:MAX_CARD_SECTION_CHARS]
    return {
        "path": path,
        "size_bytes": size,
        "sha256": digest.hexdigest(),
        "utf8_valid": utf8_valid,
        "text_preview": preview_text,
        "text_truncated": preview_truncated,
    }


def inspect_vosk_archive(path: Path | str, spec: Mapping[str, Any]) -> dict[str, Any]:
    """Validate a Vosk ZIP without extracting it; record all members and embedded notices/docs."""
    archive_path = Path(path)
    size, _archive_digest = measure_file(archive_path, max_bytes=spec["max_bytes"])
    try:
        with _open_regular_file(archive_path, "Vosk archive") as source:
            with zipfile.ZipFile(source, "r") as archive:
                infos = archive.infolist()
                if not infos or len(infos) > MAX_ZIP_MEMBERS:
                    raise BootstrapIntegrityError("Vosk archive has no members or exceeds the member-count limit")
                members: list[dict[str, Any]] = []
                case_spellings: dict[str, str] = {}
                node_kinds: dict[str, str] = {}
                explicit: set[str] = set()
                file_infos: dict[str, zipfile.ZipInfo] = {}
                total_size = 0
                root_name = spec["model_root"]
                for info in infos:
                    raw = getattr(info, "orig_filename", info.filename)
                    if not isinstance(raw, str) or not raw or "\x00" in raw or "\\" in raw:
                        raise BootstrapIntegrityError("Vosk ZIP contains an invalid path")
                    directory = info.is_dir()
                    normalized = raw[:-1] if directory else raw
                    parts = tuple(normalized.split("/"))
                    if (
                        raw.startswith("/")
                        or len(raw) > MAX_ZIP_PATH_LENGTH
                        or not parts
                        or len(parts) > MAX_ZIP_PATH_DEPTH
                        or any(not _safe_zip_component(part) for part in parts)
                        or parts[0] != root_name
                        or (len(parts) == 1 and not directory)
                    ):
                        raise BootstrapIntegrityError("Vosk ZIP member escapes or differs from the expected model root")
                    if info.flag_bits & 0x1:
                        raise BootstrapIntegrityError("encrypted Vosk ZIP members are not supported")
                    if info.compress_type not in {zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED}:
                        raise BootstrapIntegrityError("Vosk ZIP uses an unsupported compression method")
                    file_type = stat.S_IFMT(info.external_attr >> 16)
                    if file_type not in {0, stat.S_IFREG, stat.S_IFDIR}:
                        raise BootstrapIntegrityError("Vosk ZIP contains a symlink or special member")
                    if directory and file_type not in {0, stat.S_IFDIR}:
                        raise BootstrapIntegrityError("Vosk ZIP directory has an incompatible member type")
                    if not directory and file_type == stat.S_IFDIR:
                        raise BootstrapIntegrityError("Vosk ZIP file has a directory member type")
                    if info.file_size < 0 or info.compress_size < 0:
                        raise BootstrapIntegrityError("Vosk ZIP contains invalid member sizes")
                    if directory and (info.file_size != 0 or info.compress_size != 0):
                        raise BootstrapIntegrityError("Vosk ZIP directory members must be empty")
                    if info.file_size > MAX_ZIP_MEMBER_BYTES:
                        raise BootstrapIntegrityError("Vosk ZIP member exceeds the per-file expansion limit")
                    if not directory:
                        if info.file_size and (
                            info.compress_size == 0
                            or info.file_size / info.compress_size > MAX_ZIP_COMPRESSION_RATIO
                        ):
                            raise BootstrapIntegrityError("Vosk ZIP member exceeds the compression-ratio limit")
                        total_size += info.file_size
                        if total_size > MAX_ZIP_TOTAL_BYTES:
                            raise BootstrapIntegrityError("Vosk ZIP exceeds the total expansion limit")
                    for index in range(1, len(parts) + 1):
                        current = "/".join(parts[:index])
                        key = current.casefold()
                        prior_spelling = case_spellings.get(key)
                        if prior_spelling is not None and prior_spelling != current:
                            raise BootstrapIntegrityError("Vosk ZIP contains case-colliding paths")
                        case_spellings[key] = current
                        leaf = index == len(parts)
                        kind = "directory" if not leaf or directory else "file"
                        prior_kind = node_kinds.get(key)
                        if prior_kind is not None and prior_kind != kind:
                            raise BootstrapIntegrityError("Vosk ZIP path is both a file and a directory")
                        node_kinds[key] = kind
                    member_key = "/".join(parts).casefold()
                    if member_key in explicit:
                        raise BootstrapIntegrityError("Vosk ZIP contains duplicate member paths")
                    explicit.add(member_key)
                    archive_path_name = "/".join(parts)
                    members.append({
                        "path": archive_path_name,
                        "type": "directory" if directory else "file",
                        "size_bytes": int(info.file_size),
                        "compressed_size_bytes": int(info.compress_size),
                    })
                    if not directory:
                        file_infos[archive_path_name] = info

                roots = {item["path"].split("/", 1)[0] for item in members}
                if roots != {root_name}:
                    raise BootstrapIntegrityError("Vosk ZIP does not have exactly the expected model root")
                missing: list[str] = []
                critical: list[dict[str, Any]] = []
                for relative in spec["required_files"]:
                    full_path = f"{root_name}/{relative}"
                    info = file_infos.get(full_path)
                    if info is None or info.file_size <= 0:
                        missing.append(full_path)
                        continue
                    audited = _read_zip_member_audit(archive, info, full_path)
                    critical.append({"path": full_path, "size_bytes": audited["size_bytes"], "sha256": audited["sha256"]})
                if missing:
                    raise BootstrapIntegrityError("Vosk ZIP is missing required non-empty files: " + ", ".join(missing))

                corrupted = archive.testzip()
                if corrupted is not None:
                    raise BootstrapIntegrityError(f"Vosk ZIP CRC check failed for {corrupted}")
                members.sort(key=lambda item: (item["path"].casefold(), item["path"]))
                documents = [
                    _read_zip_member_audit(archive, info, member_path)
                    for member_path, info in sorted(file_infos.items(), key=lambda item: (item[0].casefold(), item[0]))
                    if _is_audit_document(member_path)
                ]
                license_documents = [
                    item for item in documents
                    if Path(item["path"].lower()).name.startswith(
                        ("license", "licence", "notice", "copying", "copyright", "attribution")
                    )
                ]
                documentation_files = [
                    item for item in documents
                    if Path(item["path"].lower()).suffix in {".md", ".txt", ".rst", ".pdf"}
                ]
                return {
                    "format": "zip",
                    "valid_zip": True,
                    "crc_test_passed": True,
                    "archive_size_bytes": size,
                    "expected_model_root": root_name,
                    "member_count": len(members),
                    "members": members,
                    "required_model_files": critical,
                    "license_notice_attribution_files": license_documents,
                    "documentation_files": documentation_files,
                    "uncompressed_size_bytes": total_size,
                }
    except BootstrapError:
        raise
    except (OSError, zipfile.BadZipFile, NotImplementedError, RuntimeError, zlib.error) as error:
        raise BootstrapIntegrityError(f"Vosk archive validation failed ({type(error).__name__})") from None


def _strict_json(data: bytes, description: str) -> Any:
    return _strict_json_bytes(data, description)


def inspect_piper_config(data: bytes, voice: str) -> dict[str, Any]:
    metadata = _strict_json(data, f"Piper {voice} config")
    if not isinstance(metadata, dict):
        raise BootstrapIntegrityError(f"Piper {voice} config must be a JSON object")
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
        raise BootstrapIntegrityError(f"Piper {voice} config lacks required metadata")
    return {
        "valid_json": True,
        "sample_rate": audio["sample_rate"],
        "espeak_voice": espeak["voice"],
        "num_symbols": metadata["num_symbols"],
        "num_speakers": metadata["num_speakers"],
        "phoneme_id_count": len(phoneme_ids),
    }


def _markdown_sections(text: str) -> list[dict[str, str]]:
    headings: list[tuple[int, str, str]] = []
    for match in re.finditer(r"(?m)^\s{0,3}(#{1,6})\s+(.+?)\s*#*\s*$", text):
        headings.append((match.start(), match.group(1), match.group(2).strip()))
    sections: list[dict[str, str]] = []
    for index, (start, _level, heading) in enumerate(headings):
        body_start = text.find("\n", start)
        if body_start < 0:
            body = ""
        else:
            end = headings[index + 1][0] if index + 1 < len(headings) else len(text)
            body = text[body_start + 1:end].strip()
        sections.append({"heading": heading, "text": body})
    return sections


def inspect_piper_card(data: bytes, voice: str) -> dict[str, Any]:
    if not data:
        raise BootstrapIntegrityError(f"Piper {voice} MODEL_CARD is empty")
    try:
        text = data.decode("utf-8")
    except UnicodeError as error:
        raise BootstrapIntegrityError(f"Piper {voice} MODEL_CARD is not UTF-8") from error
    sections = _markdown_sections(text)
    normalized = [(item["heading"].strip().casefold(), item["text"].strip()) for item in sections]
    for required in ("dataset", "training"):
        if not any(heading == required or heading.endswith(" " + required) for heading, _ in normalized):
            raise BootstrapIntegrityError(f"Piper {voice} MODEL_CARD is missing a {required.title()} section")

    def section_text(predicate) -> str | None:
        for heading, body in normalized:
            if predicate(heading):
                clipped = body[:MAX_CARD_SECTION_CHARS]
                if len(body) > MAX_CARD_SECTION_CHARS:
                    clipped += "\n[section excerpt truncated; original card bytes are preserved]"
                return clipped or None
        return None

    dataset_text = section_text(lambda heading: heading == "dataset" or heading.endswith(" dataset"))
    license_text = section_text(lambda heading: "licen" in heading)
    training_text = section_text(lambda heading: heading == "training" or heading.endswith(" training"))
    base_model_text = section_text(lambda heading: "base model" in heading)
    base_license_text = section_text(lambda heading: "base" in heading and "licen" in heading)
    attribution_text = section_text(lambda heading: "attribution" in heading or "citation" in heading)
    if license_text is None and dataset_text:
        license_match = re.search(
            r"(?im)^\s*(?:[-*+]\s*)?(?:dataset\s+)?licen[cs]e\s*:\s*(.+)$",
            dataset_text,
        )
        if license_match:
            license_text = license_match.group(1).strip()
    if base_model_text is None:
        base_match = re.search(
            r"(?im)^\s*(?:[-*+]\s*)?(?:base\s+model|fine[- ]?tuned\s+from|trained\s+from)\s*:?\s+(.+)$",
            text,
        )
        if base_match:
            base_model_text = base_match.group(1).strip()[:MAX_CARD_SECTION_CHARS]
    if attribution_text is None:
        attribution_match = re.search(r"(?im)^\s*(?:required\s+)?attribution\s*:\s*(.+)$", text)
        if attribution_match:
            attribution_text = attribution_match.group(1).strip()[:MAX_CARD_SECTION_CHARS]

    return {
        "valid_utf8": True,
        "required_headings_present": ["Dataset", "Training"],
        "dataset_section": dataset_text,
        "direct_dataset_license": license_text,
        "training_lineage": training_text,
        "base_model": base_model_text,
        "base_model_dataset_license": base_license_text,
        "required_attribution": attribution_text,
    }


def _read_bounded_file(path: Path, max_bytes: int) -> bytes:
    size, _digest = measure_file(path, max_bytes=max_bytes)
    with _open_regular_file(path, path.name) as source:
        data = source.read(max_bytes + 1)
    if len(data) != size or len(data) > max_bytes:
        raise BootstrapIntegrityError(f"{path.name} changed while being read")
    return data


def _asset_source_url(commit: str, spec: Mapping[str, Any]) -> str:
    return f"{PIPER_REPOSITORY}/resolve/{commit}/{spec['repo_path']}"


def _asset_card_url(commit: str, spec: Mapping[str, Any]) -> str:
    return f"{PIPER_REPOSITORY}/blob/{commit}/{spec['repo_path']}"


def _license_references(spec: Mapping[str, Any], commit: str | None = None) -> list[str]:
    if spec["asset_id"].startswith("vosk_"):
        return [VOSK_CATALOG_SNAPSHOT_URL]
    voice_specs = [item for item in PIPER_SPECS if item["voice"] == spec["voice"] and item["role"] == "card"]
    card_url = _asset_card_url(commit, voice_specs[0]) if commit and voice_specs else PIPER_REPOSITORY
    return [card_url, PIPER_LICENSING_URL, PIPER_COMMERCIAL_USE_URL]


def _upstream_piper_metadata_url(commit: str) -> str:
    return PIPER_API_REVISION_URL.format(commit=commit)


def _piper_structure(path: Path, spec: Mapping[str, str]) -> dict[str, Any]:
    size, digest = measure_file(path, max_bytes=PIPER_MAX_BYTES[spec["role"]])
    if spec["role"] == "model":
        return {
            "role": "model",
            "voice": spec["voice"],
            "nonempty": size > 0,
            "model_parser_used": False,
            "note": "ONNX bytes are identity-checked; no model is loaded by this bootstrap helper.",
        }
    data = _read_bounded_file(path, PIPER_MAX_BYTES[spec["role"]])
    if hashlib.sha256(data).hexdigest() != digest:
        raise BootstrapIntegrityError(f"{spec['filename']} changed during validation")
    if spec["role"] == "config":
        facts = inspect_piper_config(data, spec["voice"])
        return {"role": "config", "voice": spec["voice"], "size_bytes": size, **facts}
    facts = inspect_piper_card(data, spec["voice"])
    return {"role": "card", "voice": spec["voice"], "size_bytes": size, **facts}


def _record_base(
    spec: Mapping[str, Any],
    *,
    source_url: str,
    revision: str,
    size: int,
    digest: str,
    final_scheme: str,
    final_host: str,
    upstream_digest: dict[str, str] | None,
    digest_provenance: str,
    structure: dict[str, Any],
    upstream_metadata: dict[str, Any],
    commit: str | None = None,
) -> dict[str, Any]:
    return {
        "asset_id": spec["asset_id"],
        "kind": "vosk_archive" if spec["asset_id"].startswith("vosk_") else "piper_file",
        "filename": spec["filename"],
        "source_url": source_url,
        "final_source_scheme": final_scheme,
        "final_source_host": final_host,
        "source_revision": revision,
        "size_bytes": size,
        "sha256": digest,
        "upstream_digest": upstream_digest,
        "digest_provenance": digest_provenance,
        "verification_status": "verified",
        "structure_validation": structure,
        "upstream_metadata": upstream_metadata,
        "license_metadata_references": _license_references(spec, commit),
    }


def _verify_vosk_pair_equality(
    asset_id: str,
    first: Mapping[str, Any],
    second: Mapping[str, Any],
) -> None:
    if first.get("size_bytes") != second.get("size_bytes") or first.get("sha256") != second.get("sha256"):
        raise BootstrapIntegrityError(
            f"the two independent canonical downloads differ for {asset_id}; refusing to create a project pin"
        )


def download_vosk_archive_pair(
    spec: Mapping[str, Any],
    stage_directory: Path,
    source_metadata: Mapping[str, Any],
) -> tuple[Path, dict[str, Any], dict[str, Any]]:
    """Perform two separate HTTPS transfers; remove copy one before starting copy two."""
    expected_size = source_metadata.get("endpoint_content_length_bytes")
    expected_sha = source_metadata.get("publisher_sha256")
    first_directory = Path(tempfile.mkdtemp(prefix=f".{spec['asset_id']}.first-", dir=stage_directory))
    first_path = first_directory / spec["filename"]
    try:
        first = download_http_asset(
            spec["source_url"],
            first_path,
            official_domains=OFFICIAL_DOMAINS["vosk"],
            max_bytes=spec["max_bytes"],
            expected_size=expected_size,
            expected_sha256=expected_sha,
        )
        first_record = {
            "download_number": 1,
            "source_url": spec["source_url"],
            "final_scheme": first.final_scheme,
            "final_host": first.final_host,
            "size_bytes": first.size_bytes,
            "sha256": first.sha256,
            "publisher_header_sha256": first.publisher_sha256,
            "redirect_chain": list(first.redirect_chain),
        }
    finally:
        shutil.rmtree(first_directory, ignore_errors=True)

    second_directory = Path(tempfile.mkdtemp(prefix=f".{spec['asset_id']}.second-", dir=stage_directory))
    second_path = second_directory / spec["filename"]
    try:
        second = download_http_asset(
            spec["source_url"],
            second_path,
            official_domains=OFFICIAL_DOMAINS["vosk"],
            max_bytes=spec["max_bytes"],
            expected_size=expected_size,
            expected_sha256=expected_sha,
        )
        second_record = {
            "download_number": 2,
            "source_url": spec["source_url"],
            "final_scheme": second.final_scheme,
            "final_host": second.final_host,
            "size_bytes": second.size_bytes,
            "sha256": second.sha256,
            "publisher_header_sha256": second.publisher_sha256,
            "redirect_chain": list(second.redirect_chain),
        }
        _verify_vosk_pair_equality(spec["asset_id"], first_record, second_record)
        if expected_sha is not None and second.sha256 != expected_sha:
            raise BootstrapIntegrityError(f"official publisher SHA-256 mismatch for {spec['asset_id']}")
        structure = inspect_vosk_archive(second_path, spec)
        final_path = stage_directory / spec["filename"]
        if final_path.exists():
            raise BootstrapError(f"refusing to overwrite staged file {final_path.name}")
        os.replace(second_path, final_path)
        _fsync_parent(stage_directory)
    finally:
        shutil.rmtree(second_directory, ignore_errors=True)

    publisher_sha = expected_sha or second.publisher_sha256 or first.publisher_sha256
    if publisher_sha and publisher_sha != second.sha256:
        raise BootstrapIntegrityError(f"publisher SHA-256 did not match {spec['asset_id']}")
    publisher_sources = list(source_metadata.get("publisher_sha256_sources", []))
    if second.publisher_sha256 and "official-second-transfer-digest-header" not in publisher_sources:
        publisher_sources.append("official-second-transfer-digest-header")
    if not second.publisher_sha256 and first.publisher_sha256 and "official-first-transfer-digest-header" not in publisher_sources:
        publisher_sources.append("official-first-transfer-digest-header")
    metadata_record = {
        "pinned_catalog_revision": VOSK_CATALOG_REVISION,
        "pinned_catalog_url": VOSK_CATALOG_SNAPSHOT_URL,
        "catalog_entry": source_metadata.get("catalog_entry"),
        "catalog_display_size_text": source_metadata.get("catalog_display_size_text"),
        "publisher_digest_observation": "observed_and_verified" if publisher_sha else source_metadata.get("publisher_digest_observation"),
        "publisher_sha256_sources": sorted(set(publisher_sources)),
        "publisher_signature_links": source_metadata.get("signature_links", []),
        "catalog_checksum_sidecars": source_metadata.get("checksum_sidecars", []),
        "head_content_length_bytes": expected_size,
        "head_final_scheme": source_metadata.get("endpoint_final_scheme"),
        "head_final_host": source_metadata.get("endpoint_final_host"),
        "live_catalog_reachable": source_metadata.get("live_catalog_reachable"),
    }
    record = _record_base(
        spec,
        source_url=spec["source_url"],
        revision=spec["version"],
        size=second.size_bytes,
        digest=second.sha256,
        final_scheme=second.final_scheme,
        final_host=second.final_host,
        upstream_digest=(
            {"algorithm": "sha256", "value": publisher_sha, "source": ";".join(sorted(set(publisher_sources))) or "official archive response header"}
            if publisher_sha else None
        ),
        digest_provenance=(
            "publisher_sha256_verified" if publisher_sha
            else "project_pin_from_two_independent_canonical_downloads"
        ),
        structure=structure,
        upstream_metadata=metadata_record,
    )
    return final_path, record, {
        "asset_id": spec["asset_id"],
        "transfers": [first_record, second_record],
        "identical_size_and_sha256": True,
        "comparison": "independent HTTPS transfers; copy one was deleted before copy two began",
    }


def _build_piper_asset_record(
    spec: Mapping[str, str],
    path: Path,
    revision: Mapping[str, Any],
    api_sources: Mapping[str, Any],
    result: DownloadResult,
) -> dict[str, Any]:
    metadata = revision["files"][spec["asset_id"]]
    size, digest = measure_file(path, max_bytes=PIPER_MAX_BYTES[spec["role"]])
    if size != result.size_bytes or digest != result.sha256:
        raise BootstrapIntegrityError(f"{spec['asset_id']} changed after its HTTP transfer")
    upstream_size = metadata.get("reported_size_bytes")
    if upstream_size is not None and size != upstream_size:
        raise BootstrapIntegrityError(f"{spec['asset_id']} actual size differs from Hugging Face metadata")
    upstream_sha = metadata.get("lfs_sha256")
    if upstream_sha is not None and digest != upstream_sha:
        raise BootstrapIntegrityError(f"{spec['asset_id']} SHA-256 differs from Hugging Face LFS metadata")
    if result.publisher_sha256 is not None and digest != result.publisher_sha256:
        raise BootstrapIntegrityError(f"{spec['asset_id']} SHA-256 differs from its HTTP digest header")
    upstream_digest = (
        {"algorithm": "sha256", "value": upstream_sha, "source": "Hugging Face Hub API LFS object metadata"}
        if upstream_sha else None
    )
    structure = _piper_structure(path, spec)
    return _record_base(
        spec,
        source_url=_asset_source_url(revision["commit_sha"], spec),
        revision=revision["commit_sha"],
        size=size,
        digest=digest,
        final_scheme=result.final_scheme,
        final_host=result.final_host,
        upstream_digest=upstream_digest,
        digest_provenance=(
            "project_measured_sha256_compared_with_huggingface_lfs_metadata"
            if upstream_sha else "project_measured_at_immutable_huggingface_revision"
        ),
        structure=structure,
        upstream_metadata={
            "revision_api_url": api_sources["revision_api_url"],
            "repo_path": spec["repo_path"],
            "storage_kind": metadata["storage_kind"],
            "reported_size_bytes": metadata["reported_size_bytes"],
            "raw_reported_size_bytes": metadata["raw_reported_size_bytes"],
            "lfs_size_bytes": metadata["lfs_size_bytes"],
            "lfs_oid": metadata["lfs_oid"],
            "lfs_sha256": metadata["lfs_sha256"],
            "xet_hash": metadata["xet_hash"],
            "git_blob_id": metadata["git_blob_id"],
            "last_commit_sha": metadata["last_commit_sha"],
            "download_redirect_chain": list(result.redirect_chain),
        },
        commit=revision["commit_sha"],
    )


def _piper_revision_report(revision: Mapping[str, Any], api_sources: Mapping[str, Any], records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    return {
        "repository": PIPER_REPOSITORY,
        "commit_sha": revision["commit_sha"],
        "head_api_url": api_sources["head_api_url"],
        "revision_api_url": api_sources["revision_api_url"],
        "head_api_status": api_sources["head_api_status"],
        "revision_api_status": api_sources["revision_api_status"],
        "head_api_final_host": api_sources["head_api_final_host"],
        "revision_api_final_host": api_sources["revision_api_final_host"],
        "files": [
            {
                "repo_path": item["upstream_metadata"]["repo_path"],
                "asset_id": item["asset_id"],
                "size_bytes": item["size_bytes"],
                "sha256": item["sha256"],
                "storage_kind": item["upstream_metadata"]["storage_kind"],
                "upstream_sha256": item["upstream_metadata"]["lfs_sha256"],
                "upstream_size_bytes": item["upstream_metadata"]["reported_size_bytes"],
                "xet_hash": item["upstream_metadata"]["xet_hash"],
                "git_blob_id": item["upstream_metadata"]["git_blob_id"],
            }
            for item in records
        ],
        "all_six_paths_present_at_same_revision": True,
    }


def _build_licensing_review(records: Sequence[Mapping[str, Any]], commit: str) -> dict[str, Any]:
    by_id = {item["asset_id"]: item for item in records}
    voice_rows: list[dict[str, Any]] = []
    for voice, card_id, model_id in (
        ("ru_RU-denis-medium", "piper_ru_card", "piper_ru_model"),
        ("en_US-joe-medium", "piper_en_card", "piper_en_model"),
    ):
        card = by_id[card_id]
        structure = card["structure_validation"]
        voice_rows.append({
            "voice": voice,
            "repository_commit": commit,
            "model_asset_id": model_id,
            "model_card_asset_id": card_id,
            "model_card_path": by_id[card_id]["upstream_metadata"]["repo_path"],
            "model_card_sha256": card["sha256"],
            "model_card_source_url": _asset_card_url(commit, SPEC_BY_ID[card_id]),
            "dataset": structure.get("dataset_section"),
            "direct_dataset_license": structure.get("direct_dataset_license"),
            "training_lineage": structure.get("training_lineage"),
            "base_model": structure.get("base_model"),
            "base_model_dataset_license": structure.get("base_model_dataset_license"),
            "required_attribution": structure.get("required_attribution"),
            "redistribution_status": "requires_maintainer_review",
            "distribution_approved": False,
            "guidance_references": [PIPER_LICENSING_URL, PIPER_COMMERCIAL_USE_URL],
            "review_notes": (
                "No redistribution approval is inferred from hashes or the engine license. "
                "Review the exact card, all base-model cards, dataset terms, training lineage, "
                "attribution and applicable distribution conditions before packaging."
            ),
        })
    return {
        "engine_license_reference": PIPER_LICENSING_URL,
        "engine_license_note": "The Piper engine license is separate from voice/data/model rights.",
        "voices": voice_rows,
        "release_distribution_approved": False,
        "known_upstream_guidance": [
            {
                "voice": "ru_RU-denis-medium",
                "reference": PIPER_COMMERCIAL_USE_URL,
                "note": "The pinned Piper commercial-use guidance lists this rdh-based medium voice with a CC0 dataset; verify the exact-revision MODEL_CARD and training line before any redistribution decision.",
            },
            {
                "voice": "en_US-joe-medium",
                "reference": PIPER_COMMERCIAL_USE_URL,
                "note": "The pinned Piper commercial-use guidance lists this rdh-based medium voice with a CC0 dataset; verify the exact-revision MODEL_CARD and training line before any redistribution decision.",
            },
        ],
    }


def _now_utc() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _build_bootstrap_report(
    assets: Sequence[Mapping[str, Any]],
    vosk_pairs: Sequence[Mapping[str, Any]],
    piper_revision: Mapping[str, Any],
    api_sources: Mapping[str, Any],
    vosk_metadata: Mapping[str, Any],
    *,
    acquired_at_utc: str | None = None,
) -> dict[str, Any]:
    piper_commit = piper_revision["commit_sha"]
    ordered_assets = [next(item for item in assets if item["asset_id"] == spec["asset_id"]) for spec in ALL_SPECS]
    limitations = [
        "The JSON report is unsigned; offline verification checks its consistency against the raw files but does not authenticate its author or source-server history.",
        "A project-owned Vosk digest based on two matching canonical downloads is not a publisher signature.",
        "Hugging Face Xet hashes and Git blob IDs are recorded as supplied but are not treated as SHA-256 unless the API explicitly supplies an LFS SHA-256 object ID.",
        "Piper redistribution approval is false for both voices. Exact cards are preserved, but base-model licensing and the complete training chain require maintainer review.",
        "The tool does not update assets.lock.json, populate the project assets directory, or approve redistribution.",
    ]
    if any(item["upstream_digest"] is None for item in ordered_assets if item["kind"] == "piper_file"):
        limitations.append("At least one Piper file had no upstream SHA-256 object metadata; its recorded SHA-256 is a project measurement at the immutable revision.")
    if any(item["digest_provenance"] == "project_pin_from_two_independent_canonical_downloads" for item in ordered_assets if item["kind"] == "vosk_archive"):
        limitations.append("No publisher SHA-256 was observed in the checked catalogue rows or archive response metadata for at least one Vosk archive; this is a bounded-source finding, not proof that no publisher checksum exists elsewhere.")
    return {
        "schema_version": REPORT_SCHEMA_VERSION,
        "tool_version": TOOL_VERSION,
        "acquired_at_utc": acquired_at_utc or _now_utc(),
        "repository": "https://github.com/animesao/jarvis",
        "assets": ordered_assets,
        "vosk_download_pairs": list(vosk_pairs),
        "piper_revision": _piper_revision_report(piper_revision, api_sources, [item for item in ordered_assets if item["kind"] == "piper_file"]),
        "connectivity_metadata": {
            "vosk_pinned_catalog": vosk_metadata["pinned_catalog"],
            "vosk_live_catalog": vosk_metadata["live_catalog"],
            "piper_api": dict(api_sources),
            "piper_voice_documentation_reference": PIPER_VOICE_DOCS_URL,
        },
        "licensing_review": _build_licensing_review(ordered_assets, piper_commit),
        "limitations": limitations,
    }


def _canonical_report_bytes(report: Mapping[str, Any]) -> bytes:
    try:
        text = json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2, separators=(",", ": ")) + "\n"
    except (TypeError, ValueError) as error:
        raise BootstrapIntegrityError("bootstrap report is not JSON serializable") from error
    return text.encode("utf-8")


def _write_report_atomically(path: Path, report: Mapping[str, Any]) -> str:
    if path.exists() or path.is_symlink():
        raise BootstrapError("refusing to overwrite an existing bootstrap report")
    payload = _canonical_report_bytes(report)
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{REPORT_FILENAME}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(descriptor, "wb") as output:
            output.write(payload)
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary_name, path)
        _fsync_parent(path.parent)
    finally:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
    return hashlib.sha256(payload).hexdigest()


def _read_report(path: Path) -> dict[str, Any]:
    if path.is_symlink() or not path.is_file():
        raise BootstrapIntegrityError("bootstrap-report.json is missing or is not a regular file")
    try:
        if path.stat().st_size > MAX_REPORT_BYTES:
            raise BootstrapIntegrityError("bootstrap report exceeds its size limit")
        data = path.read_bytes()
    except OSError as error:
        raise BootstrapIntegrityError("could not read bootstrap-report.json") from error
    report = _strict_json(data, "bootstrap report")
    if not isinstance(report, dict):
        raise BootstrapIntegrityError("bootstrap report root must be an object")
    return report


def _check_exact_keys(value: Any, expected: set[str], description: str) -> None:
    if not isinstance(value, dict) or set(value) != expected:
        raise BootstrapIntegrityError(f"{description} has missing or unknown fields")


def _validate_report_shape(report: Mapping[str, Any]) -> None:
    _check_exact_keys(
        report,
        {
            "schema_version", "tool_version", "acquired_at_utc", "repository", "assets",
            "vosk_download_pairs", "piper_revision", "connectivity_metadata", "licensing_review", "limitations",
        },
        "bootstrap report",
    )
    if type(report["schema_version"]) is not int or report["schema_version"] != REPORT_SCHEMA_VERSION:
        raise BootstrapIntegrityError("unsupported bootstrap report schema")
    if report["tool_version"] != TOOL_VERSION or report["repository"] != "https://github.com/animesao/jarvis":
        raise BootstrapIntegrityError("bootstrap report identifies an unexpected tool or repository")
    acquired = report["acquired_at_utc"]
    if not isinstance(acquired, str) or not acquired.endswith("Z"):
        raise BootstrapIntegrityError("bootstrap report timestamp must be UTC ISO-8601")
    try:
        datetime.fromisoformat(acquired[:-1] + "+00:00")
    except ValueError as error:
        raise BootstrapIntegrityError("bootstrap report timestamp is invalid") from error

    assets = report["assets"]
    if not isinstance(assets, list) or len(assets) != len(ALL_SPECS):
        raise BootstrapIntegrityError("bootstrap report must contain exactly eight asset records")
    records: dict[str, Mapping[str, Any]] = {}
    asset_keys = {
        "asset_id", "kind", "filename", "source_url", "final_source_scheme", "final_source_host",
        "source_revision", "size_bytes", "sha256", "upstream_digest", "digest_provenance",
        "verification_status", "structure_validation", "upstream_metadata", "license_metadata_references",
    }
    for record in assets:
        _check_exact_keys(record, asset_keys, "asset record")
        asset_id = record["asset_id"]
        spec = SPEC_BY_ID.get(asset_id) if isinstance(asset_id, str) else None
        if spec is None or asset_id in records:
            raise BootstrapIntegrityError("bootstrap report has an unknown or duplicate asset ID")
        records[asset_id] = record
        is_vosk = asset_id.startswith("vosk_")
        expected_kind = "vosk_archive" if is_vosk else "piper_file"
        if record["kind"] != expected_kind or record["filename"] != spec["filename"]:
            raise BootstrapIntegrityError(f"{asset_id} has an unexpected file identity")
        if not _positive_int(record["size_bytes"]) or record["size_bytes"] > spec.get("max_bytes", PIPER_MAX_BYTES.get(spec.get("role"), MAX_DOWNLOAD_BYTES)):
            raise BootstrapIntegrityError(f"{asset_id} has an invalid byte size")
        if not isinstance(record["sha256"], str) or not _SHA256_RE.fullmatch(record["sha256"]):
            raise BootstrapIntegrityError(f"{asset_id} has an invalid SHA-256")
        if record["final_source_scheme"] != "https" or not isinstance(record["final_source_host"], str):
            raise BootstrapIntegrityError(f"{asset_id} has an invalid final source scheme or host")
        domains = OFFICIAL_DOMAINS["vosk"] if is_vosk else OFFICIAL_DOMAINS["huggingface"]
        if not _host_is_within(record["final_source_host"], domains):
            raise BootstrapIntegrityError(f"{asset_id} final host is outside the official source domains")
        if record["verification_status"] != "verified":
            raise BootstrapIntegrityError(f"{asset_id} is not marked verified")
        if not isinstance(record["source_revision"], str) or not record["source_revision"]:
            raise BootstrapIntegrityError(f"{asset_id} has no source version/revision")
        if not isinstance(record["structure_validation"], dict) or not isinstance(record["upstream_metadata"], dict):
            raise BootstrapIntegrityError(f"{asset_id} has malformed validation metadata")
        if not isinstance(record["license_metadata_references"], list) or not all(
            isinstance(url, str) and url.startswith("https://") for url in record["license_metadata_references"]
        ):
            raise BootstrapIntegrityError(f"{asset_id} has invalid licensing references")
        if record["upstream_digest"] is not None:
            upstream = record["upstream_digest"]
            _check_exact_keys(upstream, {"algorithm", "value", "source"}, f"{asset_id} upstream digest")
            if upstream["algorithm"] != "sha256" or upstream["value"] != record["sha256"]:
                raise BootstrapIntegrityError(f"{asset_id} upstream SHA-256 does not match its measured bytes")
            if not isinstance(upstream["source"], str) or not upstream["source"]:
                raise BootstrapIntegrityError(f"{asset_id} upstream digest has no provenance")
        if is_vosk:
            if record["source_url"] != spec["source_url"] or record["source_revision"] != spec["version"]:
                raise BootstrapIntegrityError(f"{asset_id} does not use its canonical Vosk URL/version")
            if record["digest_provenance"] not in {
                "publisher_sha256_verified", "project_pin_from_two_independent_canonical_downloads"
            }:
                raise BootstrapIntegrityError(f"{asset_id} has an unsupported Vosk digest basis")
            if record["digest_provenance"] == "publisher_sha256_verified" and record["upstream_digest"] is None:
                raise BootstrapIntegrityError(f"{asset_id} claims a publisher digest without a verified SHA-256")
        else:
            if not _full_commit(record["source_revision"]):
                raise BootstrapIntegrityError(f"{asset_id} must use a full Piper repository commit")
            if record["source_url"] != _asset_source_url(record["source_revision"], spec):
                raise BootstrapIntegrityError(f"{asset_id} does not use its exact-revision canonical URL")
            allowed_basis = {
                "project_measured_sha256_compared_with_huggingface_lfs_metadata",
                "project_measured_at_immutable_huggingface_revision",
            }
            if record["digest_provenance"] not in allowed_basis:
                raise BootstrapIntegrityError(f"{asset_id} has an unsupported Piper digest basis")
            metadata = record["upstream_metadata"]
            _check_exact_keys(
                metadata,
                {
                    "revision_api_url", "repo_path", "storage_kind", "reported_size_bytes",
                    "raw_reported_size_bytes", "lfs_size_bytes", "lfs_oid", "lfs_sha256",
                    "xet_hash", "git_blob_id", "last_commit_sha", "download_redirect_chain",
                },
                f"{asset_id} upstream metadata",
            )
            if (
                metadata["revision_api_url"] != _upstream_piper_metadata_url(record["source_revision"])
                or metadata["repo_path"] != spec["repo_path"]
                or metadata["storage_kind"] not in {"git-lfs", "xet", "git-blob", "unknown"}
            ):
                raise BootstrapIntegrityError(f"{asset_id} API metadata does not identify the selected path and revision")
            upstream_sha = metadata.get("lfs_sha256")
            if upstream_sha is not None and upstream_sha != record["sha256"]:
                raise BootstrapIntegrityError(f"{asset_id} LFS metadata SHA-256 conflicts with measured bytes")
            upstream_size = metadata.get("reported_size_bytes")
            if upstream_size is not None and upstream_size != record["size_bytes"]:
                raise BootstrapIntegrityError(f"{asset_id} API size metadata conflicts with measured bytes")
            for size_key in ("reported_size_bytes", "raw_reported_size_bytes", "lfs_size_bytes"):
                value = metadata[size_key]
                if value is not None and not _positive_int(value):
                    raise BootstrapIntegrityError(f"{asset_id} has invalid upstream {size_key}")
            if metadata["lfs_size_bytes"] is not None and metadata["lfs_size_bytes"] != record["size_bytes"]:
                raise BootstrapIntegrityError(f"{asset_id} LFS size metadata conflicts with measured bytes")
            if metadata["lfs_oid"] is not None and (
                not isinstance(metadata["lfs_oid"], str)
                or re.fullmatch(r"(?:sha256:)?[0-9a-fA-F]{64}", metadata["lfs_oid"]) is None
            ):
                raise BootstrapIntegrityError(f"{asset_id} has malformed upstream LFS object metadata")
            if metadata["xet_hash"] is not None and (
                not isinstance(metadata["xet_hash"], str) or not metadata["xet_hash"].strip()
            ):
                raise BootstrapIntegrityError(f"{asset_id} has malformed upstream Xet metadata")
            if metadata["git_blob_id"] is not None and (
                not isinstance(metadata["git_blob_id"], str)
                or re.fullmatch(r"[0-9a-fA-F]{40,64}", metadata["git_blob_id"]) is None
            ):
                raise BootstrapIntegrityError(f"{asset_id} has malformed upstream Git blob metadata")
            last_commit = metadata["last_commit_sha"]
            if last_commit is not None and not _full_commit(last_commit):
                raise BootstrapIntegrityError(f"{asset_id} has malformed upstream file commit metadata")
            redirect_chain = metadata["download_redirect_chain"]
            if not isinstance(redirect_chain, list) or len(redirect_chain) > _SafeRedirectHandler.max_redirections:
                raise BootstrapIntegrityError(f"{asset_id} has malformed or excessive download redirects")
            previous_host = urllib.parse.urlsplit(record["source_url"]).hostname
            for redirect in redirect_chain:
                _check_exact_keys(
                    redirect,
                    {"status", "from_scheme", "from_host", "to_scheme", "to_host"},
                    f"{asset_id} download redirect",
                )
                if (
                    type(redirect["status"]) is not int
                    or not 300 <= redirect["status"] < 400
                    or redirect["from_scheme"] != "https"
                    or redirect["to_scheme"] != "https"
                    or redirect["from_host"] != previous_host
                    or not isinstance(redirect["to_host"], str)
                    or redirect["to_host"] != redirect["to_host"].lower()
                    or not _host_is_within(redirect["from_host"], OFFICIAL_DOMAINS["huggingface"])
                    or not _host_is_within(redirect["to_host"], OFFICIAL_DOMAINS["huggingface"])
                ):
                    raise BootstrapIntegrityError(f"{asset_id} download redirect is not a coherent official HTTPS hop")
                previous_host = redirect["to_host"]
            if previous_host != record["final_source_host"]:
                raise BootstrapIntegrityError(f"{asset_id} download redirect chain does not end at the measured final host")

    if set(records) != set(SPEC_BY_ID):
        raise BootstrapIntegrityError("bootstrap report does not contain all eight selected asset IDs")
    pairs = report["vosk_download_pairs"]
    if not isinstance(pairs, list) or len(pairs) != len(VOSK_SPECS):
        raise BootstrapIntegrityError("bootstrap report must include two Vosk independent-download comparisons")
    pair_by_id: dict[str, Mapping[str, Any]] = {}
    for pair in pairs:
        _check_exact_keys(pair, {"asset_id", "transfers", "identical_size_and_sha256", "comparison"}, "Vosk pair record")
        asset_id = pair["asset_id"]
        if asset_id not in {item["asset_id"] for item in VOSK_SPECS} or asset_id in pair_by_id:
            raise BootstrapIntegrityError("bootstrap report has an unexpected Vosk comparison ID")
        pair_by_id[asset_id] = pair
        if pair["identical_size_and_sha256"] is not True or not isinstance(pair["comparison"], str):
            raise BootstrapIntegrityError(f"{asset_id} independent downloads are not recorded as identical")
        transfers = pair["transfers"]
        if not isinstance(transfers, list) or len(transfers) != 2:
            raise BootstrapIntegrityError(f"{asset_id} must record two separate Vosk transfers")
        for index, transfer in enumerate(transfers, 1):
            _check_exact_keys(
                transfer,
                {"download_number", "source_url", "final_scheme", "final_host", "size_bytes", "sha256", "publisher_header_sha256", "redirect_chain"},
                f"{asset_id} transfer",
            )
            if transfer["download_number"] != index or transfer["source_url"] != SPEC_BY_ID[asset_id]["source_url"]:
                raise BootstrapIntegrityError(f"{asset_id} transfer is not a distinct numbered canonical request")
            if transfer["final_scheme"] != "https" or not _host_is_within(transfer["final_host"], OFFICIAL_DOMAINS["vosk"]):
                raise BootstrapIntegrityError(f"{asset_id} transfer ended outside official HTTPS")
            if transfer["size_bytes"] != records[asset_id]["size_bytes"] or transfer["sha256"] != records[asset_id]["sha256"]:
                raise BootstrapIntegrityError(f"{asset_id} Vosk transfer evidence differs from the final archive")
            if transfer["publisher_header_sha256"] is not None and transfer["publisher_header_sha256"] != transfer["sha256"]:
                raise BootstrapIntegrityError(f"{asset_id} response digest header differs from downloaded bytes")
            if not isinstance(transfer["redirect_chain"], list):
                raise BootstrapIntegrityError(f"{asset_id} transfer redirect history is malformed")
    if set(pair_by_id) != {item["asset_id"] for item in VOSK_SPECS}:
        raise BootstrapIntegrityError("bootstrap report is missing a Vosk independent-download pair")

    piper_revision = report["piper_revision"]
    _check_exact_keys(
        piper_revision,
        {"repository", "commit_sha", "head_api_url", "revision_api_url", "head_api_status", "revision_api_status", "head_api_final_host", "revision_api_final_host", "files", "all_six_paths_present_at_same_revision"},
        "Piper revision record",
    )
    commit = piper_revision["commit_sha"]
    if not _full_commit(commit) or piper_revision["repository"] != PIPER_REPOSITORY:
        raise BootstrapIntegrityError("Piper repository revision is not a full immutable official commit")
    if (
        piper_revision["head_api_url"] != PIPER_API_URL
        or piper_revision["revision_api_url"] != PIPER_API_REVISION_URL.format(commit=commit)
        or piper_revision["head_api_status"] != 200
        or piper_revision["revision_api_status"] != 200
        or not _host_is_within(piper_revision["head_api_final_host"], OFFICIAL_DOMAINS["huggingface"])
        or not _host_is_within(piper_revision["revision_api_final_host"], OFFICIAL_DOMAINS["huggingface"])
    ):
        raise BootstrapIntegrityError("Piper repository revision metadata is not from its official API endpoints")
    if piper_revision["all_six_paths_present_at_same_revision"] is not True:
        raise BootstrapIntegrityError("Piper six-file revision consistency is not verified")
    piper_records = [item for item in assets if item["kind"] == "piper_file"]
    if len(piper_records) != len(PIPER_SPECS) or any(item["source_revision"] != commit for item in piper_records):
        raise BootstrapIntegrityError("Piper asset files do not share one immutable revision")
    revision_files = piper_revision["files"]
    if not isinstance(revision_files, list) or len(revision_files) != len(PIPER_SPECS):
        raise BootstrapIntegrityError("Piper revision record must list all six exact paths")
    expected_paths = {item["repo_path"]: item for item in PIPER_SPECS}
    seen_paths: set[str] = set()
    for file_record in revision_files:
        _check_exact_keys(
            file_record,
            {"repo_path", "asset_id", "size_bytes", "sha256", "storage_kind", "upstream_sha256", "upstream_size_bytes", "xet_hash", "git_blob_id"},
            "Piper revision file",
        )
        spec = expected_paths.get(file_record["repo_path"])
        if spec is None or file_record["repo_path"] in seen_paths:
            raise BootstrapIntegrityError("Piper revision includes a missing, duplicate, or unexpected path")
        seen_paths.add(file_record["repo_path"])
        asset = records[spec["asset_id"]]
        if (
            file_record["asset_id"] != spec["asset_id"]
            or file_record["size_bytes"] != asset["size_bytes"]
            or file_record["sha256"] != asset["sha256"]
            or file_record["upstream_sha256"] != asset["upstream_metadata"].get("lfs_sha256")
            or file_record["upstream_size_bytes"] != asset["upstream_metadata"].get("reported_size_bytes")
        ):
            raise BootstrapIntegrityError("Piper revision metadata differs from the corresponding measured asset")
    if seen_paths != set(expected_paths):
        raise BootstrapIntegrityError("Piper revision record is missing one or more selected paths")

    review = report["licensing_review"]
    _check_exact_keys(
        review,
        {"engine_license_reference", "engine_license_note", "voices", "release_distribution_approved", "known_upstream_guidance"},
        "licensing review",
    )
    if review["release_distribution_approved"] is not False:
        raise BootstrapIntegrityError("bootstrap reports must never approve redistribution")
    if review["engine_license_reference"] != PIPER_LICENSING_URL:
        raise BootstrapIntegrityError("Piper engine licensing reference is unexpected")
    voice_rows = review["voices"]
    if not isinstance(voice_rows, list) or [row.get("voice") for row in voice_rows if isinstance(row, dict)] != ["ru_RU-denis-medium", "en_US-joe-medium"]:
        raise BootstrapIntegrityError("licensing review must cover the two selected voices in stable order")
    for row, card_id, model_id in zip(voice_rows, ("piper_ru_card", "piper_en_card"), ("piper_ru_model", "piper_en_model")):
        _check_exact_keys(
            row,
            {"voice", "repository_commit", "model_asset_id", "model_card_asset_id", "model_card_path", "model_card_sha256", "model_card_source_url", "dataset", "direct_dataset_license", "training_lineage", "base_model", "base_model_dataset_license", "required_attribution", "redistribution_status", "distribution_approved", "guidance_references", "review_notes"},
            "Piper voice licensing record",
        )
        if (
            row["repository_commit"] != commit
            or row["model_asset_id"] != model_id
            or row["model_card_asset_id"] != card_id
            or row["model_card_sha256"] != records[card_id]["sha256"]
            or row["redistribution_status"] != "requires_maintainer_review"
            or row["distribution_approved"] is not False
        ):
            raise BootstrapIntegrityError("Piper licensing review is not tied to the exact selected model/card")
    if not isinstance(report["limitations"], list) or not report["limitations"] or not all(
        isinstance(item, str) and item.strip() for item in report["limitations"]
    ):
        raise BootstrapIntegrityError("bootstrap report must list explicit unresolved limitations")


def _verify_asset_record(path: Path, record: Mapping[str, Any], spec: Mapping[str, Any]) -> None:
    max_bytes = spec.get("max_bytes", PIPER_MAX_BYTES.get(spec.get("role"), MAX_DOWNLOAD_BYTES))
    size, digest = measure_file(path, max_bytes=max_bytes)
    if size != record["size_bytes"] or digest != record["sha256"]:
        raise BootstrapIntegrityError(f"{record['asset_id']} actual file bytes differ from bootstrap-report.json")
    if record["kind"] == "vosk_archive":
        structure = inspect_vosk_archive(path, spec)
    else:
        structure = _piper_structure(path, spec)
    if structure != record["structure_validation"]:
        raise BootstrapIntegrityError(f"{record['asset_id']} structure metadata differs from actual file contents")
    upstream = record["upstream_digest"]
    if upstream is not None and (upstream["value"] != digest or upstream["algorithm"] != "sha256"):
        raise BootstrapIntegrityError(f"{record['asset_id']} upstream digest does not match actual bytes")


def verify_existing_output(output_directory: Path | str) -> tuple[dict[str, Any], str]:
    """Verify every report claim against all raw files without any network access or writes."""
    output = _allowed_output_directory(Path(output_directory), must_exist=True)
    try:
        children = list(output.iterdir())
    except OSError as error:
        raise BootstrapIntegrityError("could not enumerate bootstrap output directory") from error
    names = {child.name for child in children}
    if names != EXPECTED_OUTPUT_FILES:
        missing = sorted(EXPECTED_OUTPUT_FILES - names)
        extra = sorted(names - EXPECTED_OUTPUT_FILES)
        raise BootstrapIntegrityError(
            "bootstrap output directory must contain exactly the eight assets and report "
            f"(missing={missing}, extra={extra})"
        )
    for child in children:
        if child.is_symlink() or not child.is_file():
            raise BootstrapIntegrityError("bootstrap output contains a link or non-file entry")
    report_path = output / REPORT_FILENAME
    report = _read_report(report_path)
    _validate_report_shape(report)
    records = {item["asset_id"]: item for item in report["assets"]}
    for spec in ALL_SPECS:
        record = records[spec["asset_id"]]
        path = output / spec["filename"]
        _verify_asset_record(path, record, spec)

    commit = report["piper_revision"]["commit_sha"]
    for voice, card_id in (("ru_RU-denis-medium", "piper_ru_card"), ("en_US-joe-medium", "piper_en_card")):
        card_path = output / SPEC_BY_ID[card_id]["filename"]
        facts = inspect_piper_card(_read_bounded_file(card_path, PIPER_MAX_BYTES["card"]), voice)
        licensing_row = next(row for row in report["licensing_review"]["voices"] if row["voice"] == voice)
        expected_values = {
            "dataset": facts["dataset_section"],
            "direct_dataset_license": facts["direct_dataset_license"],
            "training_lineage": facts["training_lineage"],
            "base_model": facts["base_model"],
            "base_model_dataset_license": facts["base_model_dataset_license"],
            "required_attribution": facts["required_attribution"],
            "model_card_path": SPEC_BY_ID[card_id]["repo_path"],
            "model_card_source_url": _asset_card_url(commit, SPEC_BY_ID[card_id]),
        }
        if any(licensing_row[key] != value for key, value in expected_values.items()):
            raise BootstrapIntegrityError(f"{voice} licensing report does not match its exact preserved MODEL_CARD")
    report_hash = hashlib.sha256(report_path.read_bytes()).hexdigest()
    return report, report_hash


def _dns_probe(host: str) -> dict[str, Any]:
    try:
        records = socket.getaddrinfo(host, 443, type=socket.SOCK_STREAM)
        addresses = sorted({item[4][0] for item in records})
        return {"resolved": bool(addresses), "addresses": addresses}
    except OSError as error:
        return {"resolved": False, "error_type": type(error).__name__, "addresses": []}


def _probe_http(url: str, domains: Sequence[str], *, method: str = "HEAD", max_body: int = 0) -> dict[str, Any]:
    try:
        result = _request_metadata(
            url,
            official_domains=domains,
            method=method,
            max_body_bytes=max_body,
        )
        return {
            "reachable": True,
            "status": result.status,
            "final_scheme": result.final_scheme,
            "final_host": result.final_host,
            "redirect_chain": list(result.redirect_chain),
            "headers": {
                "content_length": result.headers.get("content-length"),
                "digest": result.headers.get("digest"),
                "content_digest": result.headers.get("content-digest"),
                "x_checksum_sha256": result.headers.get("x-checksum-sha256"),
                "etag_not_treated_as_digest": result.headers.get("etag"),
            },
        }
    except BootstrapError as error:
        return {"reachable": False, "error_type": type(error).__name__}


def probe_sources() -> dict[str, Any]:
    """Probe official domains and small metadata endpoints only; never fetch model payloads."""
    host_names = (
        "alphacephei.com", "huggingface.co", "github.com", "api.github.com",
    )
    result: dict[str, Any] = {
        "probe_schema_version": 1,
        "direct_connections_only": True,
        "dns": {host: _dns_probe(host) for host in host_names},
        "vosk_live_catalog": _probe_http(
            VOSK_CATALOG_URL, OFFICIAL_DOMAINS["vosk"], method="GET", max_body=MAX_CATALOG_BYTES
        ),
        "vosk_archive_endpoints": {},
        "vosk_pinned_catalog_api": {},
        "piper_voice_documentation": _probe_http(
            PIPER_VOICE_DOCS_URL, OFFICIAL_DOMAINS["github"], method="HEAD", max_body=0
        ),
        "piper_huggingface_api": {},
    }
    try:
        vosk = _collect_vosk_source_metadata(require_archive_reachability=False)
        catalog = vosk["pinned_catalog"]
        result["vosk_pinned_catalog_api"] = {
            "reachable": True,
            "url": catalog["url"],
            "snapshot_url": catalog["snapshot_url"],
            "final_scheme": catalog["final_scheme"],
            "final_host": catalog["final_host"],
            "revision": catalog["revision"],
            "status": catalog["status"],
            "git_blob_sha": catalog["file_blob_sha"],
            "assets": {
                asset_id: {
                    "catalog_entry": metadata["catalog_entry"],
                    "publisher_sha256": metadata["publisher_sha256"],
                    "publisher_sha256_sources": metadata["publisher_sha256_sources"],
                    "publisher_signature_links": metadata["signature_links"],
                    "checksum_sidecars": metadata["checksum_sidecars"],
                    "publisher_digest_observation": metadata["publisher_digest_observation"],
                }
                for asset_id, metadata in vosk["archives"].items()
            },
            "live_catalog": vosk["live_catalog"],
        }
        for asset_id, metadata in vosk["archives"].items():
            result["vosk_archive_endpoints"][asset_id] = {
                "url": metadata["source_url"],
                "reachable": metadata["endpoint_reachable"],
                "status": metadata["endpoint_status"],
                "final_scheme": metadata["endpoint_final_scheme"],
                "final_host": metadata["endpoint_final_host"],
                "redirect_chain": metadata["endpoint_redirect_chain"],
                "content_length_bytes": metadata["endpoint_content_length_bytes"],
                "publisher_sha256_metadata": metadata["publisher_sha256"],
                "publisher_sha256_sources": metadata["publisher_sha256_sources"],
                "publisher_signature_links": metadata["signature_links"],
                "etag_not_treated_as_digest": None,
                "error_type": metadata["endpoint_error_type"],
                "full_archive_downloaded": False,
            }
    except BootstrapError as error:
        result["vosk_pinned_catalog_api"] = {
            "reachable": False, "error_type": type(error).__name__,
        }
        for spec in VOSK_SPECS:
            result["vosk_archive_endpoints"].setdefault(spec["asset_id"], {
                "url": spec["source_url"], "reachable": False,
                "error_type": type(error).__name__, "full_archive_downloaded": False,
            })
    try:
        revision, sources = discover_piper_revision()
        result["piper_huggingface_api"] = {
            "reachable": True,
            **sources,
            "commit_sha": revision["commit_sha"],
            "selected_file_count": len(revision["files"]),
            "all_six_paths_exist_at_one_immutable_revision": len(revision["files"]) == 6,
            "files": [
                {
                    "asset_id": spec["asset_id"],
                    "repo_path": spec["repo_path"],
                    **revision["files"][spec["asset_id"]],
                }
                for spec in PIPER_SPECS
            ],
        }
    except BootstrapError as error:
        result["piper_huggingface_api"] = {
            "reachable": False,
            "api_url": PIPER_API_URL,
            "error_type": type(error).__name__,
            "all_six_paths_exist_at_one_immutable_revision": None,
        }
    result["required_sources_reachable"] = bool(
        result["vosk_pinned_catalog_api"].get("reachable")
        and all(item.get("reachable") for item in result["vosk_archive_endpoints"].values())
        and result["piper_huggingface_api"].get("reachable")
        and result["piper_huggingface_api"].get("all_six_paths_exist_at_one_immutable_revision")
    )
    return result


def _download_assets_to_new_directory(output_directory: Path | str) -> tuple[Path, str, dict[str, Any]]:
    output = _allowed_output_directory(Path(output_directory), must_exist=False)
    output.parent.mkdir(parents=True, exist_ok=True)

    # Complete official-metadata checks before transferring large assets.
    vosk_metadata = _collect_vosk_source_metadata(require_archive_reachability=True)
    piper_revision, api_sources = discover_piper_revision()
    if any(meta.get("signature_links") for meta in vosk_metadata["archives"].values()):
        raise BootstrapError("an advertised publisher signature must be validated before using a project digest")

    stage = Path(tempfile.mkdtemp(prefix=f".{output.name}.bootstrap-", dir=output.parent))
    stage_owned = True
    try:
        vosk_records: list[dict[str, Any]] = []
        vosk_pairs: list[dict[str, Any]] = []
        for spec in VOSK_SPECS:
            source_meta = dict(vosk_metadata["archives"][spec["asset_id"]])
            source_meta["live_catalog_reachable"] = vosk_metadata["live_catalog"].get("reachable", False)
            _archive_path, asset_record, pair_record = download_vosk_archive_pair(spec, stage, source_meta)
            vosk_records.append(asset_record)
            vosk_pairs.append(pair_record)

        piper_records: list[dict[str, Any]] = []
        for spec in PIPER_SPECS:
            metadata = piper_revision["files"][spec["asset_id"]]
            source_url = _asset_source_url(piper_revision["commit_sha"], spec)
            output_path = stage / spec["filename"]
            result = download_http_asset(
                source_url,
                output_path,
                official_domains=OFFICIAL_DOMAINS["huggingface"],
                max_bytes=PIPER_MAX_BYTES[spec["role"]],
                expected_size=metadata["reported_size_bytes"],
                expected_sha256=metadata["lfs_sha256"],
            )
            piper_records.append(_build_piper_asset_record(spec, output_path, piper_revision, api_sources, result))

        records = [*vosk_records, *piper_records]
        report = _build_bootstrap_report(
            records,
            vosk_pairs,
            piper_revision,
            api_sources,
            vosk_metadata,
        )
        report_path = stage / REPORT_FILENAME
        report_hash = _write_report_atomically(report_path, report)
        # Verify the report and all eight actual files before making the output visible.
        verified_report, verified_hash = verify_existing_output(stage)
        if verified_hash != report_hash or verified_report != report:
            raise BootstrapIntegrityError("new bootstrap report failed its own offline verification")
        if output.exists() or output.is_symlink():
            raise BootstrapError("download output appeared during acquisition; refusing to replace it")
        os.rename(stage, output)
        stage_owned = False
        _fsync_parent(output.parent)
        return output, report_hash, report
    finally:
        if stage_owned and stage.exists():
            shutil.rmtree(stage, ignore_errors=True)


def _json_stdout(value: Any) -> None:
    sys.stdout.write(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--probe", action="store_true", help="probe official hosts and small metadata endpoints; no model downloads")
    modes.add_argument("--download", action="store_true", help="download and verify all eight files into a new external directory")
    modes.add_argument("--verify-existing", action="store_true", help="verify report and all eight files offline without changing anything")
    parser.add_argument("--output", type=Path, help="new external output directory (required for --download/--verify-existing)")
    args = parser.parse_args(argv)
    if (args.download or args.verify_existing) and args.output is None:
        parser.error("--output is required with --download and --verify-existing")
    if args.probe and args.output is not None:
        parser.error("--output is not used with --probe")

    try:
        if args.probe:
            result = probe_sources()
            _json_stdout(result)
            return 0 if result["required_sources_reachable"] else 2
        if args.verify_existing:
            report, report_hash = verify_existing_output(args.output)
            sys.stdout.write(
                "Verified all eight files and bootstrap-report.json offline. "
                "The report is unsigned; source history is not independently authenticated.\n"
            )
            sys.stdout.write(f"bootstrap-report.json SHA-256: {report_hash}\n")
            return 0
        output, report_hash, _report = _download_assets_to_new_directory(args.output)
        sys.stdout.write(f"Acquired and verified all eight official voice assets in: {output}\n")
        sys.stdout.write(f"Report: {output / REPORT_FILENAME}\n")
        sys.stdout.write(f"bootstrap-report.json SHA-256: {report_hash}\n")
        sys.stdout.write(
            "Redistribution approval: false for both Piper voices; review the exact cards and training chains.\n"
        )
        return 0
    except (BootstrapError, OSError, ValueError) as error:
        # Deliberately omit exception reprs, URLs with possible signed query
        # values, environment variables, headers, credentials, and cookies.
        sys.stderr.write(f"Voice asset bootstrap failed: {error}\n")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
