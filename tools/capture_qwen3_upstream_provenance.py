"""Tokenless, bounded H5.4.1 Qwen3 provenance capture for a hosted Ubuntu runner.

The tool fetches one public, pinned Hub metadata response, validates its resolved
commit before requesting any payload, then downloads exactly the fixed six-file
allowlist into a temporary directory outside the checkout. It never promotes
production trust gates and never materializes model weights or runs inference.
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import os
import platform
import re
import shutil
import signal
import socket
import ssl
import stat
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from functools import partial
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.parse import urlsplit

from . import qwen3_provenance as provenance

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]


TOOL_VERSION = "1.0"
MAX_REDIRECTS = 5
METADATA_TIMEOUT_SECONDS = 45
FILE_TIMEOUT_SECONDS = 120
DOWNLOAD_CHUNK_BYTES = 4 * 1024 * 1024
INITIAL_MEMORY_MIN_BYTES = provenance.MIN_DOWNLOAD_AVAILABLE_MEMORY_BYTES
NATIVE_BUILD_DISK_RESERVE_BYTES = 2 * 1024 * 1024 * 1024
EVIDENCE_DISK_RESERVE_BYTES = 256 * 1024 * 1024
INITIAL_DISK_RESERVE_BYTES = (
    provenance.MAX_TOTAL_DOWNLOAD_BYTES
    + provenance.DOWNLOAD_SAFETY_MARGIN_BYTES
    + NATIVE_BUILD_DISK_RESERVE_BYTES
    + EVIDENCE_DISK_RESERVE_BYTES
)
SAFE_RESPONSE_HEADERS = (
    "content-length",
    "content-type",
    "date",
    "etag",
    "last-modified",
    "x-linked-etag",
    "x-linked-size",
    "x-repo-commit",
    "x-request-id",
)


class CaptureError(RuntimeError):
    """A bounded capture operation failed without exposing transport secrets."""

    def __init__(
        self,
        message: str,
        *,
        category: str = "capture_validation_failure",
        http_status: int | None = None,
    ) -> None:
        super().__init__(message)
        self.category = category
        self.http_status = http_status


_NETWORK_EXCEPTIONS = (
    urllib.error.URLError,
    http.client.HTTPException,
    OSError,
    ssl.SSLError,
    ValueError,
    CaptureError,
)


class HTTPSOnlyRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Allow bounded redirects only when the new destination remains HTTPS."""

    max_redirections = MAX_REDIRECTS
    max_repeats = 2

    def __init__(self) -> None:
        super().__init__()
        self.redirect_count = 0

    def redirect_request(
        self,
        request: urllib.request.Request,
        response: Any,
        code: int,
        message: str,
        headers: Any,
        new_url: str,
    ) -> urllib.request.Request:
        parsed = urlsplit(new_url)
        if (
            parsed.scheme.casefold() != "https"
            or not parsed.hostname
            or parsed.username is not None
            or parsed.password is not None
        ):
            raise CaptureError(
                "redirect rejected because it is not a credential-free HTTPS URL",
                category="unsafe_redirect",
            )
        self.redirect_count += 1
        return super().redirect_request(request, response, code, message, headers, new_url)


def _new_opener() -> tuple[urllib.request.OpenerDirector, HTTPSOnlyRedirectHandler]:
    """Use verified default TLS and inherited proxy behavior; do not add auth handlers."""
    redirect_handler = HTTPSOnlyRedirectHandler()
    tls_handler = urllib.request.HTTPSHandler(context=ssl.create_default_context())
    opener = urllib.request.build_opener(redirect_handler, tls_handler)
    return opener, redirect_handler


def _utc_now() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _read_integer(path: Path) -> int | None:
    try:
        value = path.read_text(encoding="ascii").strip()
    except (OSError, UnicodeError):
        return None
    if value == "max" or not value.isdecimal():
        return None
    try:
        return int(value)
    except ValueError:
        return None


def _physical_memory() -> tuple[int | None, int | None]:
    total_kib: int | None = None
    available_kib: int | None = None
    try:
        for line in Path("/proc/meminfo").read_text(encoding="ascii").splitlines():
            if line.startswith("MemTotal:"):
                total_kib = int(line.split()[1])
            elif line.startswith("MemAvailable:"):
                available_kib = int(line.split()[1])
    except (OSError, ValueError, IndexError):
        return None, None
    total = total_kib * 1024 if total_kib is not None else None
    available = available_kib * 1024 if available_kib is not None else None
    if total is None or available is None or total <= 0 or available < 0:
        return None, None
    return total, min(available, total)


def _cgroup_memory_paths() -> list[Path]:
    """Return the current cgroup and its ancestors for v2 or v1 memory limits."""
    try:
        lines = Path("/proc/self/cgroup").read_text(encoding="ascii").splitlines()
    except (OSError, UnicodeError):
        lines = []

    for line in lines:
        parts = line.split(":", 2)
        if len(parts) == 3 and parts[0] == "0" and parts[1] == "":
            relative = PurePosixPath(parts[2].lstrip("/"))
            if any(part in {"..", "."} for part in relative.parts):
                return []
            current = Path("/sys/fs/cgroup").joinpath(*relative.parts)
            paths: list[Path] = []
            root = Path("/sys/fs/cgroup")
            while current == root or root in current.parents:
                paths.append(current)
                if current == root:
                    break
                current = current.parent
            return paths

    for line in lines:
        parts = line.split(":", 2)
        if len(parts) == 3 and "memory" in parts[1].split(","):
            relative = PurePosixPath(parts[2].lstrip("/"))
            if any(part in {"..", "."} for part in relative.parts):
                return []
            root = Path("/sys/fs/cgroup/memory")
            current = root.joinpath(*relative.parts)
            paths = []
            while current == root or root in current.parents:
                paths.append(current)
                if current == root:
                    break
                current = current.parent
            return paths
    return []


def _cgroup_memory_limit_and_usage() -> tuple[int | None, int | None, str | None]:
    candidates: list[tuple[int, int | None, str]] = []
    for directory in _cgroup_memory_paths():
        v2_limit = _read_integer(directory / "memory.max")
        v2_current = _read_integer(directory / "memory.current")
        if v2_limit is not None and 0 < v2_limit < (1 << 60):
            candidates.append((v2_limit, v2_current, "cgroup_v2"))
            continue
        v1_limit = _read_integer(directory / "memory.limit_in_bytes")
        v1_current = _read_integer(directory / "memory.usage_in_bytes")
        if v1_limit is not None and 0 < v1_limit < (1 << 60):
            candidates.append((v1_limit, v1_current, "cgroup_v1"))
    if not candidates:
        return None, None, None
    limit, current, source = min(candidates, key=lambda item: item[0])
    return limit, current, source


def collect_runner_resources(reference_path: Path) -> dict[str, Any]:
    """Measure hosted-runner memory, cgroup, CPU, and free-disk state without dependencies."""
    reference_path = Path(reference_path)
    physical_total, physical_available = _physical_memory()
    cgroup_limit, cgroup_current, cgroup_source = _cgroup_memory_limit_and_usage()

    limits = [value for value in (physical_total, cgroup_limit) if value is not None]
    effective_limit = min(limits) if limits else None
    if effective_limit is None or physical_available is None:
        effective_available = None
        effective_used = None
    elif cgroup_limit is not None and cgroup_limit <= (physical_total or cgroup_limit):
        if cgroup_current is None:
            effective_available = None
            effective_used = None
        else:
            effective_used = min(cgroup_current, effective_limit)
            effective_available = min(
                physical_available,
                max(0, effective_limit - effective_used),
            )
    else:
        effective_available = min(physical_available, effective_limit)
        effective_used = max(0, effective_limit - effective_available)

    try:
        disk_stats = os.statvfs(reference_path)
        disk_free = disk_stats.f_bavail * (disk_stats.f_frsize or disk_stats.f_bsize)
    except (AttributeError, OSError):
        try:
            disk_free = shutil.disk_usage(reference_path).free
        except OSError:
            disk_free = None
    try:
        cpu_count = os.cpu_count()
    except NotImplementedError:
        cpu_count = None

    return {
        "sampled_at_utc": _utc_now(),
        "runner_os": platform.system(),
        "runner_architecture": platform.machine(),
        "logical_cpu_count": cpu_count,
        "physical_memory_total_bytes": physical_total,
        "physical_memory_available_bytes": physical_available,
        "cgroup_memory_limit_bytes": cgroup_limit,
        "cgroup_memory_current_bytes": cgroup_current,
        "cgroup_memory_source": cgroup_source,
        "effective_memory_limit_bytes": effective_limit,
        "effective_memory_used_bytes": effective_used,
        "effective_memory_available_bytes": effective_available,
        "available_disk_bytes": disk_free,
    }


def _safe_response_headers(headers: Any) -> dict[str, str]:
    """Retain only selected printable, nonsensitive response metadata headers."""
    result: dict[str, str] = {}
    for name in SAFE_RESPONSE_HEADERS:
        value = headers.get(name)
        if value is None:
            continue
        text = str(value).strip()
        if (
            not text
            or len(text) > 1024
            or any(ord(character) < 0x20 or ord(character) == 0x7F for character in text)
            or "?" in text
            or re.search(r"(?i)https?://|bearer\s|hf_[A-Za-z0-9]{20,}", text)
        ):
            continue
        result[name] = text
    return result


def _content_length(headers: Any, *, expected: int | None = None) -> int | None:
    raw = headers.get("content-length")
    if raw is None:
        return None
    text = str(raw).strip()
    if not text.isdecimal():
        raise CaptureError("response Content-Length is malformed", category="invalid_content_length")
    value = int(text)
    if value <= 0:
        raise CaptureError("response Content-Length is not positive", category="invalid_content_length")
    if expected is not None and value != expected:
        raise CaptureError(
            "response Content-Length differs from canonical metadata",
            category="content_length_mismatch",
        )
    return value


def _read_bounded_response(response: Any, maximum: int, *, expected_length: int | None = None) -> bytes:
    declared_length = _content_length(response.headers, expected=expected_length)
    if declared_length is not None and declared_length > maximum:
        raise CaptureError("response Content-Length exceeds the configured byte bound", category="response_too_large")
    chunks: list[bytes] = []
    total = 0
    while True:
        try:
            chunk = response.read(min(64 * 1024, maximum + 1 - total))
        except _NETWORK_EXCEPTIONS as error:
            raise _network_capture_error(error, "reading a bounded response") from None
        if not chunk:
            break
        total += len(chunk)
        if total > maximum:
            raise CaptureError("response body exceeds the configured byte bound", category="response_too_large")
        chunks.append(chunk)
    if declared_length is not None and total != declared_length:
        raise CaptureError("response body ended before declared Content-Length", category="incomplete_response")
    if expected_length is not None and total != expected_length:
        raise CaptureError("response body size differs from canonical metadata", category="size_mismatch")
    return b"".join(chunks)


def _http_error_category(status: int) -> str:
    if status in {401, 403}:
        return "http_access_denied"
    if status == 404:
        return "http_not_found"
    if status == 408:
        return "http_request_timeout"
    if status == 429:
        return "http_rate_limited"
    if 500 <= status <= 599:
        return "http_server_error"
    return "http_error"


def _network_capture_error(error: BaseException, stage: str) -> CaptureError:
    if isinstance(error, CaptureError):
        return error
    if isinstance(error, urllib.error.HTTPError):
        try:
            error.close()
        except OSError:
            pass
        return CaptureError(
            f"HTTP response status {error.code}; response body omitted",
            category=_http_error_category(error.code),
            http_status=error.code,
        )
    if isinstance(error, urllib.error.URLError):
        reason = error.reason
        if isinstance(reason, ssl.SSLError):
            category, message = "tls_verification_failure", "TLS connection failed; details omitted"
        elif isinstance(reason, (socket.timeout, TimeoutError)):
            category, message = "network_timeout", "network operation timed out"
        elif isinstance(reason, OSError):
            category, message = "network_connection_failure", "network connection failed; details omitted"
        else:
            category, message = "network_request_failure", "network request failed; details omitted"
        return CaptureError(f"{stage}: {message}", category=category)
    if isinstance(error, ssl.SSLError):
        return CaptureError(f"{stage}: TLS connection failed; details omitted", category="tls_verification_failure")
    if isinstance(error, (socket.timeout, TimeoutError)):
        return CaptureError(f"{stage}: network operation timed out", category="network_timeout")
    if isinstance(error, http.client.IncompleteRead):
        return CaptureError(f"{stage}: response ended early", category="incomplete_response")
    if isinstance(error, (ConnectionError, OSError)):
        return CaptureError(f"{stage}: network connection failed; details omitted", category="network_connection_failure")
    if isinstance(error, CaptureError):
        return error
    return CaptureError(f"{stage}: network request failed; details omitted", category="network_request_failure")


def _response_is_https(response: Any) -> None:
    final_url = response.geturl()
    if urlsplit(str(final_url)).scheme.casefold() != "https":
        raise CaptureError("final response was not delivered over HTTPS", category="unsafe_redirect")


def _metadata_endpoint_without_query() -> str:
    return provenance.METADATA_URL.partition("?")[0]


def _fetch_canonical_metadata() -> tuple[bytes, dict[str, Any], int]:
    request = urllib.request.Request(
        provenance.METADATA_URL,
        headers={
            "Accept": "application/json",
            "Accept-Encoding": "identity",
            "User-Agent": f"jarvis-qwen3-provenance/{TOOL_VERSION}",
        },
        method="GET",
    )
    opener, redirects = _new_opener()
    try:
        with opener.open(request, timeout=METADATA_TIMEOUT_SECONDS) as response:
            _response_is_https(response)
            status = int(response.getcode())
            if status != 200:
                raise CaptureError(
                    f"metadata endpoint returned HTTP status {status}",
                    category=_http_error_category(status),
                    http_status=status,
                )
            length = _content_length(response.headers)
            if length is not None and length > provenance.MAX_METADATA_BYTES:
                raise CaptureError("metadata Content-Length exceeds the byte bound", category="response_too_large")
            content_type = response.headers.get("content-type")
            if content_type is not None:
                media_type = str(content_type).split(";", 1)[0].strip().casefold()
                if media_type != "application/json" and not media_type.endswith("+json"):
                    raise CaptureError("metadata response Content-Type is not JSON", category="invalid_content_type")
            body = _read_bounded_response(response, provenance.MAX_METADATA_BYTES)
            headers = _safe_response_headers(response.headers)
    except _NETWORK_EXCEPTIONS as error:
        raise _network_capture_error(error, "fetching the single canonical metadata response") from None
    return body, {"status_code": status, "headers": headers}, redirects.redirect_count


def _asset_url(name: str) -> str:
    if name not in provenance.REQUIRED_FILES:
        raise CaptureError("refusing to construct a URL outside the six-file allowlist", category="allowlist_violation")
    return (
        f"https://{provenance.CANONICAL_HOST}/{provenance.REPOSITORY_ID}"
        f"/resolve/{provenance.PINNED_REVISION}/{name}"
    )


def _payload_path(scratch: Path, name: str) -> Path:
    if name in {"config.json", "model.safetensors"}:
        return scratch / "checkpoint" / name
    if name in provenance.TOKENIZER_FILES:
        return scratch / "tokenizer" / name
    raise CaptureError("local destination is outside the six-file allowlist", category="allowlist_violation")


def _remove_partial_files(path: Path) -> None:
    for candidate in (path.with_name(path.name + ".part"), path):
        try:
            candidate.unlink(missing_ok=True)
        except OSError:
            pass


def _download_one(
    scratch: Path,
    name: str,
    upstream: Mapping[str, Any],
    available_disk_bytes: int | None,
    *,
    on_request_attempt: Callable[[], None] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    destination = _payload_path(scratch, name)
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(destination.name + ".part")
    expected_size = upstream["upstream_size_bytes"]
    if available_disk_bytes is not None:
        needed = expected_size + provenance.DOWNLOAD_SAFETY_MARGIN_BYTES + NATIVE_BUILD_DISK_RESERVE_BYTES
        if available_disk_bytes < needed:
            raise CaptureError("free disk space is below the per-file safety reserve", category="insufficient_disk_space")

    request = urllib.request.Request(
        _asset_url(name),
        headers={
            "Accept": "application/octet-stream",
            "Accept-Encoding": "identity",
            "User-Agent": f"jarvis-qwen3-provenance/{TOOL_VERSION}",
        },
        method="GET",
    )
    opener, redirects = _new_opener()
    if on_request_attempt is not None:
        on_request_attempt()
    try:
        try:
            response = opener.open(request, timeout=FILE_TIMEOUT_SECONDS)
        except _NETWORK_EXCEPTIONS as error:
            raise _network_capture_error(error, f"downloading {name}") from None
        with response:
            _response_is_https(response)
            status = int(response.getcode())
            if status != 200:
                raise CaptureError(
                    f"download endpoint returned HTTP status {status}",
                    category=_http_error_category(status),
                    http_status=status,
                )
            _content_length(response.headers, expected=expected_size)
            response_headers = _safe_response_headers(response.headers)
            digest_sha256 = hashlib.sha256()
            digest_git = hashlib.sha1(usedforsecurity=False)
            digest_git.update(f"blob {expected_size}\0".encode("ascii"))
            actual_size = 0
            try:
                output = partial.open("xb")
            except OSError as error:
                raise CaptureError("cannot create isolated partial payload file", category="local_storage_failure") from error
            with output:
                while True:
                    try:
                        chunk = response.read(DOWNLOAD_CHUNK_BYTES)
                    except _NETWORK_EXCEPTIONS as error:
                        raise _network_capture_error(error, f"reading {name}") from None
                    if not chunk:
                        break
                    actual_size += len(chunk)
                    if actual_size > expected_size:
                        raise CaptureError("download exceeded the canonical metadata size", category="size_mismatch")
                    try:
                        output.write(chunk)
                    except OSError as error:
                        raise CaptureError("cannot write isolated payload bytes", category="local_storage_failure") from error
                    digest_sha256.update(chunk)
                    digest_git.update(chunk)
                try:
                    output.flush()
                    os.fsync(output.fileno())
                except OSError as error:
                    raise CaptureError("cannot flush isolated payload bytes to disk", category="local_storage_failure") from error
            if actual_size != expected_size:
                raise CaptureError("download ended before the canonical metadata size", category="size_mismatch")
            downloaded_digests = {
                "stream_sha256": digest_sha256.hexdigest(),
                "stream_git_blob_sha1": digest_git.hexdigest(),
            }
            try:
                os.replace(partial, destination)
            except OSError as error:
                raise CaptureError("cannot atomically install verified payload in scratch", category="local_storage_failure") from error
    except CaptureError:
        _remove_partial_files(destination)
        raise
    except Exception as error:  # noqa: BLE001 - cleanup must run for every download failure.
        _remove_partial_files(destination)
        raise _network_capture_error(error, f"downloading {name}") from None

    try:
        local = provenance.verify_local_file_identity(destination, upstream, expected=None)
        if local["actual_sha256"] != downloaded_digests["stream_sha256"]:
            raise CaptureError("independent post-download SHA-256 differs from streamed SHA-256", category="local_identity_race")
        if local["actual_git_blob_sha1"] != downloaded_digests["stream_git_blob_sha1"]:
            raise CaptureError("independent post-download Git blob identity differs from streamed identity", category="local_identity_race")
    except Exception as error:
        _remove_partial_files(destination)
        if isinstance(error, CaptureError):
            raise
        if isinstance(error, provenance.ProvenanceError):
            raise CaptureError(str(error), category="upstream_local_identity_mismatch") from error
        raise CaptureError("post-download local identity check failed", category="local_identity_failure") from error
    return local, {
        "status_code": status,
        "headers": response_headers,
        "redirect_count": redirects.redirect_count,
        "stream_sha256": downloaded_digests["stream_sha256"],
        "stream_git_blob_sha1": downloaded_digests["stream_git_blob_sha1"],
    }


def _resource_failure(resources: Mapping[str, Any], required_disk: int) -> CaptureError | None:
    available_memory = resources.get("effective_memory_available_bytes")
    available_disk = resources.get("available_disk_bytes")
    if not isinstance(available_memory, int) or available_memory < INITIAL_MEMORY_MIN_BYTES:
        return CaptureError(
            "measured available memory is missing or below the bounded-download minimum",
            category="insufficient_available_memory",
        )
    if not isinstance(available_disk, int) or available_disk < required_disk:
        return CaptureError(
            "measured free disk is missing or below the bounded-work reserve",
            category="insufficient_disk_space",
        )
    return None


def _safe_diagnostic_message(error: BaseException) -> str:
    if isinstance(error, (CaptureError, provenance.ProvenanceError)):
        text = str(error)
    else:
        text = "operation failed; untrusted exception details omitted"
    text = re.sub(r"(?i)https?://[^\s\"'<>]+", "<URL omitted>", text)
    text = re.sub(r"(?i)\bhf_[A-Za-z0-9]{20,}\b", "<credential omitted>", text)
    text = re.sub(r"(?i)\bbearer\s+\S+", "Bearer <credential omitted>", text)
    return text[:1000]


def _metadata_validation_failure_category(error: BaseException, stage: str) -> str:
    """Map parser/privacy failures to fixed safe labels, never raw Hub text."""
    message = str(error) if isinstance(error, (CaptureError, provenance.ProvenanceError)) else ""
    patterns = (
        ("duplicate JSON key", "duplicate_json_key"),
        ("non-standard numeric constant", "nonstandard_json_number"),
        ("non-finite number", "nonfinite_json_number"),
        ("nesting limit", "json_nesting_limit"),
        ("not strict UTF-8 JSON", "invalid_json"),
        ("sensitive credential_key", "credential_field_rejected"),
        ("sensitive model_token_key", "model_token_field_rejected"),
        ("sensitive credential_suffix_key", "credential_suffix_rejected"),
        ("sensitive credential_related_key", "credential_related_field_rejected"),
        ("sensitive field", "sensitive_field_rejected"),
        ("token-like data", "credential_like_value_rejected"),
        ("bearer credentials", "bearer_value_rejected"),
        ("credential-like data", "credential_like_value_rejected"),
        ("invalid Unicode surrogate", "invalid_unicode_surrogate"),
        ("URL credentials", "url_credentials_rejected"),
        ("URL query string", "url_query_rejected"),
        ("repository identity", "repository_identity_mismatch"),
        ("pinned revision", "pinned_revision_mismatch"),
        ("sibling file listing", "siblings_missing"),
        ("sibling entry limit", "sibling_limit_exceeded"),
        ("sibling entry must", "malformed_sibling_entry"),
        ("unsafe repository path", "unsafe_repository_path"),
        ("invalid repository path", "invalid_repository_path"),
        ("non-canonical repository path", "noncanonical_repository_path"),
        ("duplicate path", "duplicate_repository_path"),
        ("missing required files", "required_files_missing"),
        ("Git tree identity", "git_tree_identity_invalid"),
        ("conflicting Git tree", "git_tree_identity_conflict"),
        ("conflicting sizes", "file_size_conflict"),
        ("invalid size", "file_size_invalid"),
        ("positive file size", "file_size_missing"),
        ("per-file safety limit", "file_size_limit_exceeded"),
        ("payload SHA-256", "payload_sha256_invalid_or_missing"),
        ("Xet identifier", "xet_identifier_invalid"),
        ("Git blob SHA-1", "git_blob_identity_invalid"),
        ("usable content identity", "content_identity_missing"),
        ("pointer-backed", "pointer_identity_missing"),
    )
    reason = next((label for fragment, label in patterns if fragment in message), None)
    if reason is None:
        if stage == "strict_json_parse":
            reason = "json_parse_rejected"
        elif stage == "raw_metadata_privacy":
            reason = "privacy_rejected"
        elif stage == "evidence_privacy_revalidation":
            reason = "privacy_revalidation_failed"
        else:
            reason = "contract_rejected"
    return f"metadata_{reason}"


def _report_evidence_status(evidence: Mapping[str, Any]) -> None:
    """Emit a single sanitized classification line for hosted-runner diagnostics."""
    def safe_label(value: Any) -> str:
        text = str(value)
        return text[:80] if re.fullmatch(r"[A-Za-z0-9_.-]{1,80}", text) else "unavailable"

    acquisition = evidence.get("acquisition", {})
    diagnostics = evidence.get("diagnostics", [])
    last = diagnostics[-1] if isinstance(diagnostics, list) and diagnostics else {}
    if not isinstance(last, Mapping):
        last = {}
    print(
        "Qwen3 provenance capture summary: "
        f"conclusion={safe_label(evidence.get('conclusion'))} "
        f"stage={safe_label(evidence.get('stage'))} "
        f"acquisition={safe_label(acquisition.get('status') if isinstance(acquisition, Mapping) else None)} "
        f"metadata_substage={safe_label(evidence.get('metadata', {}).get('validation_substage'))} "
        f"diagnostic_stage={safe_label(last.get('stage'))} "
        f"failure_class={safe_label(last.get('category'))}",
        file=sys.stderr,
        flush=True,
    )


def _record_failure(
    evidence: dict[str, Any],
    stage: str,
    error: BaseException,
    *,
    file_name: str | None = None,
) -> None:
    category = getattr(error, "category", "capture_failure")
    status = getattr(error, "http_status", None)
    item: dict[str, Any] = {
        "stage": stage,
        "category": str(category),
        "exception_type": type(error).__name__,
        "message": _safe_diagnostic_message(error),
        "recorded_at_utc": _utc_now(),
    }
    if status is not None:
        item["http_status"] = int(status)
    if file_name is not None:
        item["repo_path"] = file_name
    evidence["diagnostics"].append(item)


def _sanitized_command_tail(output: str, max_lines: int = 24) -> list[str]:
    lines: list[str] = []
    for line in output.splitlines()[-max_lines:]:
        text = re.sub(r"(?i)https?://[^\s\"'<>]+", "<URL omitted>", line)
        text = re.sub(r"(?i)\bhf_[A-Za-z0-9]{20,}\b", "<credential omitted>", text)
        text = re.sub(r"(?i)\bbearer\s+\S+", "Bearer <credential omitted>", text)
        text = re.sub(
            r"(?i)(authorization|proxy[-_ ]?authorization|cookie|token|password|secret|api[_-]?key)\s*[:=]\s*\S+",
            r"\1=<redacted>",
            text,
        )
        lines.append(text[:500])
    return lines


def _run_command(
    evidence: dict[str, Any],
    key: str,
    command: list[str],
    *,
    cwd: Path,
    display_command: list[str],
    timeout_seconds: int,
    reject_output_patterns: tuple[str, ...] = (),
) -> bool:
    result: dict[str, Any] = {
        "conclusion": "in_progress",
        "command": display_command,
        "timeout_seconds": timeout_seconds,
    }
    evidence["validation"][key] = result
    try:
        completed = subprocess.run(
            command,
            cwd=cwd,
            check=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_seconds,
            env={
                **os.environ,
                "HF_TOKEN": "",
                "HUGGINGFACE_HUB_TOKEN": "",
                "HUGGING_FACE_HUB_TOKEN": "",
                "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
                "HF_HUB_DISABLE_XET": "1",
                "GIT_TERMINAL_PROMPT": "0",
            },
        )
    except subprocess.TimeoutExpired as error:
        output = error.stdout or ""
        if isinstance(output, bytes):
            output = output.decode("utf-8", errors="replace")
        result.update(
            {
                "conclusion": "failure",
                "failure_class": "command_timeout",
                "logs_tail": _sanitized_command_tail(output),
            }
        )
        return False
    except OSError as error:
        result.update(
            {
                "conclusion": "failure",
                "failure_class": "command_start_failure",
                "exception_type": type(error).__name__,
                "logs_tail": [],
            }
        )
        return False
    rejected_pattern = next(
        (
            pattern
            for pattern in reject_output_patterns
            if pattern.casefold() in completed.stdout.casefold()
        ),
        None,
    )
    passed = completed.returncode == 0 and rejected_pattern is None
    result.update(
        {
            "conclusion": "success" if passed else "failure",
            "exit_code": completed.returncode,
            "logs_tail": _sanitized_command_tail(completed.stdout),
        }
    )
    if rejected_pattern is not None:
        result["failure_class"] = "test_was_skipped_or_not_run"
    return passed


def _read_json_file(path: Path, maximum_bytes: int = provenance.MAX_METADATA_BYTES) -> Any:
    try:
        info = path.lstat()
        if not stat.S_ISREG(info.st_mode) or info.st_size <= 0 or info.st_size > maximum_bytes:
            raise CaptureError("local metadata file is not a bounded regular file", category="local_file_validation_failure")
        data = path.read_bytes()
    except OSError as error:
        raise CaptureError("cannot read local metadata file", category="local_file_read_failure") from error
    return provenance.strict_json_loads(data, path.name)


def _verify_production_gates(repository_root: Path) -> dict[str, Any]:
    application = _read_json_file(repository_root / "config.json")
    lock = _read_json_file(repository_root / "neural_runtime" / "qwen3_checkpoint_artifacts.json")
    if not isinstance(application, dict) or not isinstance(lock, dict):
        raise CaptureError("application config or checkpoint lock is not a JSON object", category="production_gate_contract_failure")
    application_backend = application.get("backend")
    if (
        application_backend != "native"
        or application.get("native_model_path") != ""
        or application.get("native_tokenizer_path") != ""
    ):
        raise CaptureError(
            "application must select the native-only backend while keeping model and tokenizer paths empty",
            category="production_gate_contract_failure",
        )
    evidence = lock.get("evidence")
    source = lock.get("source")
    if not isinstance(evidence, dict) or not isinstance(source, dict):
        raise CaptureError("checkpoint lock evidence/source is malformed", category="production_gate_contract_failure")
    if source.get("model_id") != provenance.REPOSITORY_ID or source.get("revision") != provenance.PINNED_REVISION:
        raise CaptureError("checkpoint lock source differs from the fixed pin", category="production_gate_contract_failure")
    for field in (
        "canonical_revision_tree_verified",
        "weight_digest_verified_against_canonical_source",
        "official_qwen3_0_6b_checkpoint_validated",
    ):
        if evidence.get(field) is not False:
            raise CaptureError(f"checkpoint lock trust field {field} must remain false", category="production_gate_contract_failure")
    return {
        "verified": True,
        "application_backend": application_backend,
        "native_model_path": application["native_model_path"],
        "native_tokenizer_path": application["native_tokenizer_path"],
        "tokenizer_assets_provenance_verified": False,
        "official_qwen3_0_6b_checkpoint_validated": False,
        "native_application_text_readiness_enabled": False,
        "checkpoint_lock_trust_fields": {
            field: evidence[field]
            for field in (
                "canonical_revision_tree_verified",
                "weight_digest_verified_against_canonical_source",
                "official_qwen3_0_6b_checkpoint_validated",
            )
        },
    }


def _format_size(value: Any) -> str:
    if type(value) is not int or value < 0:
        return "unavailable"
    return f"{value:,} bytes"


def _render_markdown(evidence: Mapping[str, Any]) -> str:
    metadata = evidence.get("metadata", {})
    acquisition = evidence.get("acquisition", {})
    validation = evidence.get("validation", {})
    source = evidence.get("pinned_source", {})
    lines = [
        "# Qwen3 H5.4.1 provenance evidence",
        "",
        f"- Evidence status: **{evidence.get('conclusion', 'in_progress')}**",
        f"- Capture stage: `{evidence.get('stage', 'initializing')}`",
        f"- Repository: `{source.get('repository_id', provenance.REPOSITORY_ID)}`",
        f"- Requested immutable revision: `{source.get('requested_revision', provenance.PINNED_REVISION)}`",
        f"- Resolved commit: `{metadata.get('resolved_commit_sha', 'not captured')}`",
        f"- Git tree SHA: `{metadata.get('git_tree_sha') or 'not exposed by the canonical response'}`",
        "- Acquisition: one bounded metadata GET followed by at most one GET for each allowlisted file; no retries.",
        "- Hub requests: no authorization header; default certificate verification; no proxy override; redirects must remain HTTPS.",
        "- Payload bytes are excluded from this evidence package and from the Actions artifact.",
        "",
        "## Six-file identity comparison",
        "",
        "| File | Upstream size | Git blob SHA-1 | LFS/content SHA-256 | Xet identifier | Local SHA-256 | Identity |",
        "| --- | ---: | --- | --- | --- | --- | --- |",
    ]
    files_by_name = {item.get("repo_path"): item for item in evidence.get("files", [])}
    for name in provenance.REQUIRED_FILES:
        row = files_by_name.get(name, {})
        upstream = row.get("upstream", {})
        local = row.get("local", {})
        sha_lfs = upstream.get("upstream_lfs_sha256") or upstream.get("upstream_content_sha256")
        identity = "verified" if row.get("content_identity_match") is True else "not verified"
        values = (
            name,
            _format_size(upstream.get("upstream_size_bytes")),
            upstream.get("upstream_git_blob_sha1") or "unavailable",
            sha_lfs or "unavailable",
            upstream.get("upstream_xet_identifier") or "unavailable",
            local.get("actual_sha256") or "unavailable",
            identity,
        )
        lines.append("| " + " | ".join(str(value).replace("|", "\\|") for value in values) + " |")
    lines.extend(
        [
            "",
            "## Resource and validation summary",
            "",
            f"- Acquisition status: `{acquisition.get('status', 'not_started')}`",
            f"- Metadata status: `{metadata.get('status', 'not_requested')}`",
            f"- Metadata request attempts: `{metadata.get('request_attempts', 0)}`",
            f"- Before-metadata free disk: `{_format_size(evidence.get('runner_resource_samples', {}).get('before_metadata', {}).get('available_disk_bytes'))}`",
            f"- Before-metadata available memory: `{_format_size(evidence.get('runner_resource_samples', {}).get('before_metadata', {}).get('effective_memory_available_bytes'))}`",
            f"- Config/Safetensors memory preflight: `{validation.get('resource_preflight', {}).get('conclusion', 'not_run')}`",
            f"- Offline tokenizer verification: `{validation.get('tokenizer_asset_verification', {}).get('conclusion', 'not_run')}`",
            f"- Native tokenizer integration test: `{validation.get('native_tokenizer_integration', {}).get('conclusion', 'not_run')}`",
            f"- Python checkpoint structural validator: `{validation.get('checkpoint_python_structural_validation', {}).get('conclusion', 'not_run')}`",
            f"- Native checkpoint structural validator: `{validation.get('checkpoint_native_structural_validation', {}).get('conclusion', 'not_run')}`",
            "- Full weight materialization attempted: **no**",
            "- Real-model inference or numerical validation performed: **no**",
            "",
            "## Production trust gates",
            "",
        ]
    )
    gates = evidence.get("production_trust_gates", {})
    lines.extend(
        [
            f"- Application backend: `{gates.get('application_backend', 'not inspected')}`",
            f"- `native_model_path`: `{gates.get('native_model_path', 'not inspected')}`",
            f"- `tokenizer_assets_provenance_verified`: `{gates.get('tokenizer_assets_provenance_verified', False)}`",
            f"- `official_qwen3_0_6b_checkpoint_validated`: `{gates.get('official_qwen3_0_6b_checkpoint_validated', False)}`",
            f"- Native application text readiness enabled: `{gates.get('native_application_text_readiness_enabled', False)}`",
            "",
            "The six-file allowlist and checked-in lock expectations were not changed. These structural checks do not establish full model loading, inference, numerical agreement, generation quality, or application readiness.",
            "",
            "Detailed safe raw metadata, nonsensitive response headers, runner measurements, and diagnostics are in `qwen3-provenance-evidence.json`.",
            "",
        ]
    )
    if evidence.get("diagnostics"):
        lines.extend(["## Diagnostics", ""])
        for item in evidence["diagnostics"]:
            detail = str(item.get("message", ""))
            detail = detail.replace("`", "\\`").replace("|", "\\|").replace("\n", " ")
            lines.append(f"- `{item.get('stage')}` / `{item.get('category')}`: {detail}")
        lines.append("")
    return "\n".join(lines)


def _persist_evidence(evidence: dict[str, Any], evidence_dir: Path) -> None:
    evidence["updated_at_utc"] = _utc_now()
    evidence["conclusion"] = provenance.summarize_provenance_stage(evidence)
    evidence["evidence_package"] = {
        "uploaded_files": [
            "qwen3-provenance-evidence.json",
            "qwen3-provenance-evidence.md",
        ],
        "payload_bytes_included": False,
        "artifact_contains_only_json_and_markdown": True,
    }
    provenance.validate_raw_metadata_is_public(evidence)
    serialized = json.dumps(evidence, ensure_ascii=False, allow_nan=False, indent=2, sort_keys=True) + "\n"
    json_path = evidence_dir / "qwen3-provenance-evidence.json"
    markdown_path = evidence_dir / "qwen3-provenance-evidence.md"
    for path, data in ((json_path, serialized), (markdown_path, _render_markdown(evidence))):
        temporary = path.with_name(path.name + ".tmp")
        try:
            with temporary.open("w", encoding="utf-8", newline="\n") as stream:
                stream.write(data)
                stream.flush()
                os.fsync(stream.fileno())
            os.chmod(temporary, stat.S_IRUSR | stat.S_IWUSR)
            os.replace(temporary, path)
        finally:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass


def _record_file_request_attempt(
    evidence: dict[str, Any],
    evidence_dir: Path,
    row: dict[str, Any],
    name: str,
    size_bytes: int,
) -> None:
    """Persist an exact allowlisted GET attempt immediately before opening it."""
    row["download_request_attempts"] += 1
    evidence["acquisition"]["file_get_attempts"] += 1
    _persist_evidence(evidence, evidence_dir)
    print(f"Downloading allowlisted file {name} ({size_bytes:,} bytes).", flush=True)


def _new_evidence() -> dict[str, Any]:
    return {
        "schema_version": 1,
        "tool_version": TOOL_VERSION,
        "task": "H5.4.1",
        "created_at_utc": _utc_now(),
        "updated_at_utc": _utc_now(),
        "stage": "initializing",
        "conclusion": "in_progress",
        "pinned_source": {
            "repository_id": provenance.REPOSITORY_ID,
            "requested_revision": provenance.PINNED_REVISION,
            "metadata_endpoint": _metadata_endpoint_without_query(),
            "blob_metadata_requested": True,
            "metadata_endpoint_query_string_recorded": False,
        },
        "metadata": {
            "status": "not_requested",
            "validation_substage": "not_started",
            "request_attempts": 0,
            "tls_certificate_verification_enabled": True,
            "auth_header_sent": False,
            "proxy_configuration_overridden": False,
            "response_headers": {},
            "raw_response_utf8": None,
        },
        "acquisition": {
            "status": "not_started",
            "required_file_allowlist": list(provenance.REQUIRED_FILES),
            "file_get_attempts": 0,
            "retries_permitted": False,
            "temporary_scratch_only": True,
        },
        "files": [],
        "runner_resource_samples": {},
        "validation": {
            "full_weight_materialization_attempted": False,
            "real_model_inference_performed": False,
            "resource_preflight": {"conclusion": "not_run"},
            "tokenizer_asset_verification": {"conclusion": "not_run"},
            "native_tokenizer_integration": {"conclusion": "not_run"},
            "checkpoint_python_structural_validation": {"conclusion": "not_run"},
            "checkpoint_native_structural_validation": {"conclusion": "not_run"},
        },
        "production_trust_gates": {
            "verified": False,
            "application_backend": None,
            "native_model_path": None,
            "tokenizer_assets_provenance_verified": False,
            "official_qwen3_0_6b_checkpoint_validated": False,
            "native_application_text_readiness_enabled": False,
        },
        "diagnostics": [],
    }


def _prepare_external_directories(
    repository_root: Path,
    scratch_parent: Path,
    evidence_dir: Path,
) -> None:
    root = repository_root.resolve()
    scratch_parent = Path(scratch_parent).resolve()
    evidence_dir = Path(evidence_dir).resolve()
    for path, description in ((scratch_parent, "scratch parent"), (evidence_dir, "evidence directory")):
        try:
            path.relative_to(root)
        except ValueError:
            pass
        else:
            raise CaptureError(f"{description} must be outside the tracked repository", category="unsafe_output_path")
    try:
        scratch_parent.relative_to(evidence_dir)
    except ValueError:
        pass
    else:
        raise CaptureError("scratch parent must not be inside the evidence directory", category="unsafe_output_path")

    scratch_parent.mkdir(parents=True, exist_ok=True)
    if evidence_dir.exists():
        info = evidence_dir.lstat()
        if not stat.S_ISDIR(info.st_mode) or any(evidence_dir.iterdir()):
            raise CaptureError("evidence output directory must be new or empty", category="unsafe_output_path")
    else:
        evidence_dir.mkdir(parents=True, mode=0o700)
    os.chmod(evidence_dir, stat.S_IRWXU)


def _run_resource_preflight(
    evidence: dict[str, Any],
    scratch: Path,
    local_files: Mapping[str, Path],
) -> None:
    sample = collect_runner_resources(scratch)
    evidence["runner_resource_samples"]["before_load_estimate"] = sample
    try:
        config = _read_json_file(local_files["config.json"])
        if not isinstance(config, dict):
            raise CaptureError("canonical config.json root is not an object", category="config_validation_failure")
        inventory = provenance.read_safetensors_inventory(local_files["model.safetensors"])
        estimate = provenance.calculate_short_prompt_memory(
            config,
            inventory,
            checkpoint_file_size=local_files["model.safetensors"].stat().st_size,
            runner=sample,
        )
        estimate["preflight_source"] = "actual pinned config.json and Safetensors header after identity verification"
        estimate["resource_sampled_at_utc"] = sample["sampled_at_utc"]
        estimate["full_weight_materialization_attempted"] = False
        evidence["validation"]["resource_preflight"] = {
            "conclusion": "success",
            "estimate": estimate,
            "safetensors_inventory": inventory,
            "config_dimensions": estimate["dimensions_from_actual_config"],
        }
    except (OSError, provenance.ProvenanceError, CaptureError) as error:
        evidence["validation"]["resource_preflight"] = {
            "conclusion": "failure",
            "failure_class": getattr(error, "category", "structural_metadata_failure"),
            "message": _safe_diagnostic_message(error),
            "full_weight_materialization_attempted": False,
        }
        _record_failure(evidence, "resource_preflight", error)


def _run_post_identity_validations(
    evidence: dict[str, Any],
    repository_root: Path,
    scratch: Path,
    build_dir: Path,
) -> None:
    tokenizer_dir = scratch / "tokenizer"
    checkpoint_dir = scratch / "checkpoint"
    py = sys.executable

    tokenizer_command = [
        py,
        str(repository_root / "tools" / "download_qwen3_tokenizer.py"),
        "--verify-only",
        "--output-dir",
        str(tokenizer_dir),
    ]
    _run_command(
        evidence,
        "tokenizer_asset_verification",
        tokenizer_command,
        cwd=repository_root,
        display_command=["python", "tools/download_qwen3_tokenizer.py", "--verify-only", "--output-dir", "<isolated-tokenizer-assets>"],
        timeout_seconds=120,
    )
    evidence["validation"]["tokenizer_asset_verification"]["what_it_establishes"] = "existing pinned local tokenizer size/SHA-256 checks only"

    python_checkpoint_command = [
        py,
        str(repository_root / "tools" / "verify_qwen3_checkpoint.py"),
        "--checkpoint-dir",
        str(checkpoint_dir),
    ]
    python_ok = _run_command(
        evidence,
        "checkpoint_python_structural_validation",
        python_checkpoint_command,
        cwd=repository_root,
        display_command=["python", "tools/verify_qwen3_checkpoint.py", "--checkpoint-dir", "<isolated-checkpoint>"],
        timeout_seconds=300,
    )
    if python_ok:
        evidence["validation"]["checkpoint_python_structural_validation"]["what_it_establishes"] = "existing offline config/layout/expected-lock integrity checks only"

    cmake_command = [
        "cmake",
        "-S",
        str(repository_root / "neural_runtime"),
        "-B",
        str(build_dir),
        "-DCMAKE_BUILD_TYPE=Release",
        "-DJARVIS_BUILD_TESTS=ON",
        "-DJARVIS_REQUIRE_QWEN3_TOKENIZER_ASSETS=ON",
        f"-DJARVIS_QWEN3_TOKENIZER_ASSET_DIR={tokenizer_dir}",
    ]
    cmake_ok = _run_command(
        evidence,
        "native_cmake_configure",
        cmake_command,
        cwd=repository_root,
        display_command=["cmake", "-S", "neural_runtime", "-B", "<isolated-build>", "-DCMAKE_BUILD_TYPE=Release", "-DJARVIS_REQUIRE_QWEN3_TOKENIZER_ASSETS=ON"],
        timeout_seconds=300,
    )
    if not cmake_ok:
        evidence["validation"]["native_tokenizer_integration"] = {
            "conclusion": "failure",
            "failure_class": "native_build_configuration_failed",
            "full_model_materialization_attempted": False,
        }
        evidence["validation"]["checkpoint_native_structural_validation"] = {
            "conclusion": "failure",
            "failure_class": "native_build_configuration_failed",
            "full_model_materialization_attempted": False,
        }
        return

    build_command = [
        "cmake",
        "--build",
        str(build_dir),
        "--config",
        "Release",
        "--target",
        "jarvis_qwen3_tokenizer_integration_tests",
        "jarvis_qwen3_checkpoint_validate",
        "--parallel",
        "2",
    ]
    build_ok = _run_command(
        evidence,
        "native_target_build",
        build_command,
        cwd=repository_root,
        display_command=["cmake", "--build", "<isolated-build>", "--config", "Release", "--target", "jarvis_qwen3_tokenizer_integration_tests", "jarvis_qwen3_checkpoint_validate", "--parallel", "2"],
        timeout_seconds=1800,
    )
    if not build_ok:
        evidence["validation"]["native_tokenizer_integration"] = {
            "conclusion": "failure",
            "failure_class": "native_target_build_failed",
            "full_model_materialization_attempted": False,
        }
        evidence["validation"]["checkpoint_native_structural_validation"] = {
            "conclusion": "failure",
            "failure_class": "native_target_build_failed",
            "full_model_materialization_attempted": False,
        }
        return

    ctest_command = [
        "ctest",
        "--test-dir",
        str(build_dir),
        "-C",
        "Release",
        "--output-on-failure",
        "-V",
        "-R",
        "^jarvis_qwen3_tokenizer_integration_tests$",
    ]
    tokenizer_test_ok = _run_command(
        evidence,
        "native_tokenizer_integration",
        ctest_command,
        cwd=repository_root,
        display_command=["ctest", "--test-dir", "<isolated-build>", "-C", "Release", "-R", "^jarvis_qwen3_tokenizer_integration_tests$"],
        timeout_seconds=900,
        reject_output_patterns=("***Skipped", "The following tests did not run"),
    )
    evidence["validation"]["native_tokenizer_integration"]["what_it_establishes"] = "existing native tokenizer integration/golden tests only"

    validator_executable = build_dir / "jarvis_qwen3_checkpoint_validate"
    native_checkpoint_ok = _run_command(
        evidence,
        "checkpoint_native_structural_validation",
        [str(validator_executable), str(checkpoint_dir)],
        cwd=repository_root,
        display_command=["jarvis_qwen3_checkpoint_validate", "<isolated-checkpoint>"],
        timeout_seconds=600,
    )
    if native_checkpoint_ok:
        evidence["validation"]["checkpoint_native_structural_validation"]["what_it_establishes"] = "native config/Safetensors/tensor-layout structural compatibility; no model materialization or inference"
        evidence["validation"]["checkpoint_native_structural_validation"]["official_qwen3_0_6b_checkpoint_validated"] = False
    if not tokenizer_test_ok:
        evidence["validation"]["native_tokenizer_integration"]["full_model_materialization_attempted"] = False
    if not native_checkpoint_ok:
        evidence["validation"]["checkpoint_native_structural_validation"]["full_model_materialization_attempted"] = False


def _run_capture(args: argparse.Namespace) -> int:
    repository_root = Path(args.repository_root).resolve()
    scratch_parent = Path(args.scratch_parent).resolve()
    evidence_dir = Path(args.evidence_dir).resolve()
    _prepare_external_directories(repository_root, scratch_parent, evidence_dir)
    evidence = _new_evidence()
    _persist_evidence(evidence, evidence_dir)
    try:
        evidence["stage"] = "production_gate_precheck"
        evidence["production_trust_gates"] = _verify_production_gates(repository_root)
        _persist_evidence(evidence, evidence_dir)
    except (OSError, CaptureError, provenance.ProvenanceError) as error:
        _record_failure(evidence, "production_gate_precheck", error)
        evidence["stage"] = "failed_production_gate_precheck"
        evidence["acquisition"]["status"] = "failed"
        evidence["conclusion"] = "VALIDATION_FAILED"
        _persist_evidence(evidence, evidence_dir)
        _report_evidence_status(evidence)
        return 1

    try:
        work_context = tempfile.TemporaryDirectory(prefix="qwen3-provenance-", dir=scratch_parent)
    except OSError:
        error = CaptureError("cannot create isolated acquisition scratch directory", category="local_storage_failure")
        _record_failure(evidence, "scratch_setup", error)
        evidence["acquisition"]["status"] = "failed"
        evidence["stage"] = "failed_scratch_setup"
        _persist_evidence(evidence, evidence_dir)
        _report_evidence_status(evidence)
        return 1
    scratch = Path(work_context.name).resolve()
    try:
        if scratch == evidence_dir or scratch in evidence_dir.parents or evidence_dir in scratch.parents:
            raise CaptureError("scratch and evidence output paths overlap", category="unsafe_output_path")
        evidence["stage"] = "initial_runner_resource_preflight"
        resources = collect_runner_resources(scratch)
        evidence["runner_resource_samples"]["before_metadata"] = resources
        resource_error = _resource_failure(resources, INITIAL_DISK_RESERVE_BYTES)
        if resource_error is not None:
            evidence["acquisition"]["status"] = "blocked_resource_preflight"
            _record_failure(evidence, "initial_runner_resource_preflight", resource_error)
            return 1
        _persist_evidence(evidence, evidence_dir)

        evidence["stage"] = "canonical_metadata_request"
        evidence["metadata"]["status"] = "requesting"
        evidence["metadata"]["request_attempts"] = 1
        _persist_evidence(evidence, evidence_dir)
        try:
            body, response_summary, redirect_count = _fetch_canonical_metadata()
        except CaptureError as error:
            evidence["metadata"]["status"] = "request_failed"
            _record_failure(evidence, "canonical_metadata_request", error)
            evidence["acquisition"]["status"] = (
                "blocked_github_runner_egress"
                if error.category.startswith(("network_", "tls_", "http_", "unsafe_redirect"))
                else "failed"
            )
            evidence["stage"] = "failed_canonical_metadata_request"
            return 1

        body_sha256 = hashlib.sha256(body).hexdigest()
        evidence["metadata"].update(
            {
                "status": "response_received",
                "response_status": response_summary["status_code"],
                "response_headers": response_summary["headers"],
                "response_redirect_count": redirect_count,
                "response_body_size_bytes": len(body),
                "response_body_sha256": body_sha256,
            }
        )
        metadata_validation_stage = "strict_json_parse"
        evidence["metadata"]["validation_substage"] = metadata_validation_stage
        try:
            raw_metadata = provenance.strict_json_loads(body, "canonical Hub metadata")
            metadata_validation_stage = "raw_metadata_privacy"
            evidence["metadata"]["validation_substage"] = metadata_validation_stage
            provenance.validate_raw_metadata_is_public(raw_metadata)
            raw_metadata_utf8 = body.decode("utf-8", errors="strict")
            evidence["metadata"]["raw_response_utf8"] = raw_metadata_utf8
            evidence["metadata"]["status"] = "sanitized_response_received"
            metadata_validation_stage = "evidence_privacy_revalidation"
            evidence["metadata"]["validation_substage"] = metadata_validation_stage
            _persist_evidence(evidence, evidence_dir)
            metadata_validation_stage = "pinned_revision_contract"
            evidence["metadata"]["validation_substage"] = metadata_validation_stage
            parsed = provenance.parse_revision_metadata(raw_metadata)
            evidence["metadata"]["validation_substage"] = "complete"
        except (provenance.ProvenanceError, UnicodeError, CaptureError) as error:
            if isinstance(error, UnicodeError):
                category = "metadata_invalid_utf8"
                error = CaptureError("metadata JSON is not strict UTF-8", category=category)
            else:
                category = _metadata_validation_failure_category(error, metadata_validation_stage)
                error = CaptureError("canonical metadata failed bounded validation", category=category)
            evidence["metadata"]["status"] = "validation_failed"
            evidence["metadata"]["validation_substage"] = metadata_validation_stage
            _record_failure(evidence, "canonical_metadata_validation", error)
            evidence["acquisition"]["status"] = "failed"
            evidence["stage"] = "failed_canonical_metadata_validation"
            return 1

        evidence["metadata"].update(
            {
                "status": "captured",
                "resolved_commit_sha": parsed["resolved_commit_sha"],
                "git_tree_sha": parsed["git_tree_sha"],
                "total_upstream_size_bytes": parsed["total_upstream_size_bytes"],
                "parsed_required_files": parsed["files"],
            }
        )
        evidence["acquisition"]["metadata_size_check"] = {
            "total_bytes": parsed["total_upstream_size_bytes"],
            "maximum_total_bytes": provenance.MAX_TOTAL_DOWNLOAD_BYTES,
            "maximum_per_file_bytes": provenance.MAX_FILE_BYTES,
            "passed": True,
        }
        _persist_evidence(evidence, evidence_dir)

        try:
            expectations = provenance.load_locked_expectations(repository_root)
            lock_comparison = provenance.compare_metadata_with_lock(parsed, expectations)
            evidence["metadata"]["checked_in_lock_comparison"] = lock_comparison
        except provenance.ProvenanceError as cause:
            error = CaptureError(str(cause), category="checked_in_lock_metadata_mismatch")
            evidence["acquisition"]["status"] = "failed"
            _record_failure(evidence, "canonical_metadata_lock_comparison", error)
            evidence["stage"] = "failed_canonical_metadata_lock_comparison"
            return 1
        _persist_evidence(evidence, evidence_dir)

        after_metadata_resources = collect_runner_resources(scratch)
        evidence["runner_resource_samples"]["before_download"] = after_metadata_resources
        required_disk = (
            parsed["total_upstream_size_bytes"]
            + provenance.DOWNLOAD_SAFETY_MARGIN_BYTES
            + NATIVE_BUILD_DISK_RESERVE_BYTES
            + EVIDENCE_DISK_RESERVE_BYTES
        )
        resource_error = _resource_failure(after_metadata_resources, required_disk)
        if resource_error is not None:
            evidence["acquisition"]["status"] = "blocked_resource_preflight"
            _record_failure(evidence, "post_metadata_resource_preflight", resource_error)
            evidence["stage"] = "blocked_post_metadata_resource_preflight"
            return 1
        _persist_evidence(evidence, evidence_dir)

        upstream_by_name = {item["repo_path"]: item for item in parsed["files"]}
        expected_by_name = expectations
        evidence["stage"] = "six_file_download_and_identity"
        evidence["acquisition"]["status"] = "downloading"
        for file_index, name in enumerate(provenance.REQUIRED_FILES):
            row: dict[str, Any] = {
                "repo_path": name,
                "upstream": upstream_by_name[name],
                "download_status": "in_progress",
                "download_request_attempts": 0,
                "local_storage_role": "checkpoint" if name in {"config.json", "model.safetensors"} else "tokenizer",
            }
            evidence["files"].append(row)
            _persist_evidence(evidence, evidence_dir)
            try:
                latest_resources = collect_runner_resources(scratch)
                row["disk_preflight_available_bytes"] = latest_resources["available_disk_bytes"]
                remaining_payload_bytes = sum(
                    upstream_by_name[remaining_name]["upstream_size_bytes"]
                    for remaining_name in provenance.REQUIRED_FILES[file_index:]
                )
                per_file_resource_error = _resource_failure(
                    latest_resources,
                    remaining_payload_bytes
                    + provenance.DOWNLOAD_SAFETY_MARGIN_BYTES
                    + NATIVE_BUILD_DISK_RESERVE_BYTES
                    + EVIDENCE_DISK_RESERVE_BYTES,
                )
                if per_file_resource_error is not None:
                    raise per_file_resource_error
                local_identity, response = _download_one(
                    scratch,
                    name,
                    upstream_by_name[name],
                    latest_resources["available_disk_bytes"],
                    on_request_attempt=partial(
                        _record_file_request_attempt,
                        evidence,
                        evidence_dir,
                        row,
                        name,
                        upstream_by_name[name]["upstream_size_bytes"],
                    ),
                )
                expected = expected_by_name.get(name)
                expected_size_match: bool | None = None
                expected_sha_match: bool | None = None
                if expected is not None:
                    expected_size_match = local_identity["actual_size_bytes"] == expected["size_bytes"]
                    expected_sha_match = local_identity["actual_sha256"] == expected["sha256"]
                    if not expected_size_match or not expected_sha_match:
                        _remove_partial_files(_payload_path(scratch, name))
                        raise CaptureError("local bytes disagree with the unchanged checked-in lock expectation", category="checked_in_lock_mismatch")
                row.update(
                    {
                        "download_status": "identity_verified",
                        "download_response": response,
                        "local": local_identity,
                        "checked_in_lock_size_match": expected_size_match,
                        "checked_in_lock_sha256_match": expected_sha_match,
                        "content_identity_match": True,
                    }
                )
            except Exception as error:  # noqa: BLE001 - preserve file diagnostics and remove partial bytes.
                destination = _payload_path(scratch, name)
                _remove_partial_files(destination)
                if isinstance(error, provenance.ProvenanceError):
                    error = CaptureError(str(error), category="upstream_local_identity_mismatch")
                elif not isinstance(error, CaptureError):
                    error = CaptureError("download failed; untrusted transport details omitted", category="download_failure")
                row.update(
                    {
                        "download_status": "failed",
                        "failure_class": error.category,
                        "content_identity_match": False,
                    }
                )
                if error.http_status is not None:
                    row["http_status"] = error.http_status
                _record_failure(evidence, "six_file_download", error, file_name=name)
                evidence["acquisition"]["status"] = "failed"
                evidence["stage"] = "failed_six_file_download"
                return 1
            _persist_evidence(evidence, evidence_dir)

        evidence["acquisition"]["status"] = "identities_verified"
        evidence["acquisition"]["all_six_identities_verified"] = True
        _persist_evidence(evidence, evidence_dir)
        local_files = {name: _payload_path(scratch, name) for name in provenance.REQUIRED_FILES}

        evidence["stage"] = "post_identity_validations"
        _run_resource_preflight(evidence, scratch, local_files)
        _persist_evidence(evidence, evidence_dir)
        build_dir = scratch / "native-build"
        _run_post_identity_validations(evidence, repository_root, scratch, build_dir)
        _persist_evidence(evidence, evidence_dir)
        evidence["validation"]["full_weight_materialization_attempted"] = False
        evidence["validation"]["real_model_inference_performed"] = False
        evidence["stage"] = "complete"
        summaries = (
            "resource_preflight",
            "tokenizer_asset_verification",
            "native_tokenizer_integration",
            "checkpoint_python_structural_validation",
            "checkpoint_native_structural_validation",
        )
        passed = all(evidence["validation"].get(key, {}).get("conclusion") == "success" for key in summaries)
        evidence["acquisition"]["status"] = "identities_verified"
        evidence["validation"]["overall_structural_checks_passed"] = passed
        if not passed:
            _record_failure(
                evidence,
                "post_identity_validation",
                CaptureError("one or more post-identity structural checks failed", category="structural_validation_failure"),
            )
        _persist_evidence(evidence, evidence_dir)
        return 0 if passed else 1
    except Exception as error:  # noqa: BLE001 - preserve an audit record on unexpected failures.
        if not isinstance(error, CaptureError):
            error = CaptureError(
                "unexpected capture or validation error; untrusted details omitted",
                category="capture_failure",
            )
        evidence["acquisition"]["status"] = "failed"
        evidence["stage"] = "failed_" + str(evidence.get("stage", "capture"))
        _record_failure(evidence, "capture_or_validation", error)
        return 1
    finally:
        work_context.cleanup()
        _persist_evidence(evidence, evidence_dir)
        _report_evidence_status(evidence)


def _runner_interruption_handler(_signum: int, _frame: Any) -> None:
    raise CaptureError("capture interrupted by the hosted runner", category="runner_interruption")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository-root", type=Path, default=REPOSITORY_ROOT)
    runner_temp = Path(os.environ.get("RUNNER_TEMP", tempfile.gettempdir()))
    parser.add_argument("--scratch-parent", type=Path, default=runner_temp)
    parser.add_argument(
        "--evidence-dir",
        type=Path,
        default=runner_temp / "qwen3-provenance-evidence",
    )
    args = parser.parse_args()
    watched_signals = (signal.SIGINT, signal.SIGTERM)
    previous_handlers = {signum: signal.getsignal(signum) for signum in watched_signals}
    for signum in watched_signals:
        signal.signal(signum, _runner_interruption_handler)
    try:
        return _run_capture(args)
    except Exception as error:  # noqa: BLE001 - top-level boundary keeps untrusted details out of logs.
        print(
            f"Qwen3 provenance capture failed ({getattr(error, 'category', 'capture_failure')}); details omitted.",
            file=sys.stderr,
        )
        return 1
    finally:
        for signum, handler in previous_handlers.items():
            signal.signal(signum, handler)


if __name__ == "__main__":
    raise SystemExit(main())
