#!/usr/bin/env python3
"""Verify a GitHub Actions voice-provenance artifact on a hosted runner.

The sandbox may not be able to reach GitHub's short-lived artifact-storage
redirect host. This verifier runs inside GitHub Actions, compares the archive
bytes to the digest in GitHub's artifact API, safely reads the single report,
and validates it with the same strict schema used by the capture tool.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import os
import re
import stat
import sys
import urllib.error
import urllib.parse
import urllib.request
import zipfile
import zlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools import bootstrap_voice_assets as bootstrap  # noqa: E402

EXPECTED_REPOSITORY = "animesao/jarvis"
EXPECTED_WORKFLOW_ID = 457842599
EXPECTED_WORKFLOW_NAME = "Voice asset provenance capture"
EXPECTED_WORKFLOW_PATH = ".github/workflows/voice-assets-provenance.yml"
EXPECTED_ARTIFACT_NAME = "voice-assets-bootstrap-report"
EXPECTED_MAIN_BRANCH = "main"
MAX_ARCHIVE_BYTES = 32 * 1024 * 1024
MAX_REPORT_BYTES = bootstrap.MAX_REPORT_BYTES
# GitHub truncates check-run annotation messages at 4 KiB; leave room for its
# UTF-8/command metadata handling when transporting the base64 evidence payload.
MAX_ANNOTATION_CHUNK_CHARS = 3_000
MAX_ANNOTATION_CHUNKS = 8
ARTIFACT_ID_RE = re.compile(r"[1-9][0-9]{0,19}\Z")
RUN_ID_RE = ARTIFACT_ID_RE
_SHA256_RE = re.compile(r"sha256:([0-9a-f]{64})\Z")


class ArtifactVerificationError(RuntimeError):
    """The artifact metadata, archive, or report failed closed validation."""


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Prevent an authenticated GitHub API request from forwarding its token."""

    def redirect_request(self, request, response, code, message, headers, new_url):
        return None


def _validate_positive_id(value: str, label: str, pattern: re.Pattern[str]) -> int:
    if not isinstance(value, str) or not pattern.fullmatch(value):
        raise ArtifactVerificationError(f"{label} must be a positive decimal ID")
    return int(value)


def _api_json(url: str, token: str) -> dict[str, Any]:
    request = urllib.request.Request(
        url,
        headers={
            "Accept": "application/vnd.github+json",
            "Authorization": f"Bearer {token}",
            "User-Agent": "JARVIS-voice-asset-report-verifier",
            "X-GitHub-Api-Version": "2022-11-28",
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            if response.status != 200:
                raise ArtifactVerificationError("GitHub API returned an unexpected status")
            payload = response.read(2 * 1024 * 1024 + 1)
    except (urllib.error.URLError, TimeoutError, OSError) as error:
        raise ArtifactVerificationError("could not read GitHub artifact metadata") from error
    if len(payload) > 2 * 1024 * 1024:
        raise ArtifactVerificationError("GitHub artifact metadata exceeds the size limit")
    try:
        value = json.loads(payload.decode("utf-8"))
    except (UnicodeError, json.JSONDecodeError) as error:
        raise ArtifactVerificationError("GitHub artifact metadata is not valid JSON") from error
    if not isinstance(value, dict):
        raise ArtifactVerificationError("GitHub artifact metadata root is not an object")
    return value


def _get_archive_redirect(url: str, token: str) -> str:
    request = urllib.request.Request(
        url,
        headers={
            "Accept": "application/vnd.github+json",
            "Authorization": f"Bearer {token}",
            "User-Agent": "JARVIS-voice-asset-report-verifier",
            "X-GitHub-Api-Version": "2022-11-28",
        },
    )
    opener = urllib.request.build_opener(_NoRedirect)
    try:
        with opener.open(request, timeout=30) as response:
            raise ArtifactVerificationError("artifact archive endpoint did not redirect")
    except urllib.error.HTTPError as error:
        if error.code not in {301, 302, 303, 307, 308}:
            raise ArtifactVerificationError("GitHub did not provide an artifact archive") from None
        location = error.headers.get("Location")
    except (urllib.error.URLError, TimeoutError, OSError) as error:
        raise ArtifactVerificationError("could not request the artifact archive") from error
    if not isinstance(location, str):
        raise ArtifactVerificationError("GitHub artifact response omitted its download location")
    try:
        parsed = urllib.parse.urlsplit(location)
        host = parsed.hostname.lower() if parsed.hostname else ""
    except ValueError as error:
        raise ArtifactVerificationError("GitHub returned a malformed artifact location") from error
    if (
        parsed.scheme != "https"
        or parsed.username is not None
        or parsed.password is not None
        or not host.endswith(".blob.core.windows.net")
    ):
        raise ArtifactVerificationError("GitHub returned an unexpected artifact-storage host")
    return location


def _download_archive(location: str, expected_size: int) -> bytes:
    if expected_size <= 0 or expected_size > MAX_ARCHIVE_BYTES:
        raise ArtifactVerificationError("artifact archive size is outside the allowed bound")
    request = urllib.request.Request(
        location,
        headers={"User-Agent": "JARVIS-voice-asset-report-verifier"},
    )
    body = bytearray()
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            if response.status != 200:
                raise ArtifactVerificationError("artifact storage returned an unexpected status")
            length_header = response.headers.get("Content-Length")
            if length_header is not None:
                try:
                    content_length = int(length_header)
                except ValueError as error:
                    raise ArtifactVerificationError("artifact storage returned an invalid content length") from error
                if content_length != expected_size:
                    raise ArtifactVerificationError("artifact content length differs from GitHub metadata")
            while True:
                chunk = response.read(64 * 1024)
                if not chunk:
                    break
                body.extend(chunk)
                if len(body) > min(MAX_ARCHIVE_BYTES, expected_size):
                    raise ArtifactVerificationError("artifact archive exceeds its declared size")
    except ArtifactVerificationError:
        raise
    except (urllib.error.URLError, TimeoutError, OSError) as error:
        raise ArtifactVerificationError("could not download artifact archive") from error
    if len(body) != expected_size:
        raise ArtifactVerificationError("downloaded artifact size differs from GitHub metadata")
    return bytes(body)


def _verify_archive_digest(archive_bytes: bytes, expected_digest: str, expected_size: int) -> str:
    if len(archive_bytes) != expected_size:
        raise ArtifactVerificationError("downloaded artifact size differs from GitHub metadata")
    actual = hashlib.sha256(archive_bytes).hexdigest()
    if actual != expected_digest:
        raise ArtifactVerificationError("downloaded archive SHA-256 differs from GitHub artifact metadata")
    return actual


def _report_from_archive(archive_bytes: bytes) -> tuple[dict[str, Any], bytes, str]:
    archive_digest = hashlib.sha256(archive_bytes).hexdigest()
    try:
        archive = zipfile.ZipFile(io.BytesIO(archive_bytes))
    except (zipfile.BadZipFile, OSError) as error:
        raise ArtifactVerificationError("artifact is not a valid ZIP archive") from error
    with archive:
        members = archive.infolist()
        if len(members) != 1:
            raise ArtifactVerificationError("artifact must contain exactly one report file")
        member = members[0]
        if (
            member.filename != bootstrap.REPORT_FILENAME
            or member.is_dir()
            or member.flag_bits & 0x1
            or stat.S_ISLNK(member.external_attr >> 16)
            or member.file_size <= 0
            or member.file_size > MAX_REPORT_BYTES
            or member.compress_size > MAX_ARCHIVE_BYTES
        ):
            raise ArtifactVerificationError("artifact contains an unsafe or unexpected report entry")
        try:
            with archive.open(member, "r") as source:
                report_bytes = source.read(MAX_REPORT_BYTES + 1)
        except (OSError, RuntimeError, zipfile.BadZipFile) as error:
            raise ArtifactVerificationError("could not read the report from the artifact") from error
    if len(report_bytes) != member.file_size or len(report_bytes) > MAX_REPORT_BYTES:
        raise ArtifactVerificationError("report bytes do not match the ZIP entry metadata")
    try:
        report = bootstrap._strict_json(report_bytes, "bootstrap report")
        if not isinstance(report, dict):
            raise ArtifactVerificationError("bootstrap report root must be an object")
        bootstrap._validate_report_shape(report)
        canonical = bootstrap._canonical_report_bytes(report)
    except bootstrap.BootstrapError as error:
        raise ArtifactVerificationError(f"bootstrap report validation failed: {error}") from error
    if canonical != report_bytes:
        raise ArtifactVerificationError("bootstrap report is not in the canonical serialized form")
    return report, report_bytes, archive_digest


def decode_report_evidence_payload(encoded: str) -> bytes:
    """Safely decode the compressed base64 payload emitted as check annotations."""
    if not isinstance(encoded, str) or len(encoded) > MAX_ANNOTATION_CHUNKS * MAX_ANNOTATION_CHUNK_CHARS:
        raise ArtifactVerificationError("encoded report evidence exceeds its size bound")
    try:
        compressed = base64.b64decode(encoded, validate=True)
        inflater = zlib.decompressobj()
        report_bytes = inflater.decompress(compressed, MAX_REPORT_BYTES + 1)
        if len(report_bytes) > MAX_REPORT_BYTES or inflater.unconsumed_tail:
            raise ArtifactVerificationError("decoded report exceeds its size bound")
        report_bytes += inflater.flush(MAX_REPORT_BYTES + 1 - len(report_bytes))
    except (ValueError, zlib.error) as error:
        raise ArtifactVerificationError("encoded report evidence is malformed") from error
    if (
        len(report_bytes) > MAX_REPORT_BYTES
        or not inflater.eof
        or inflater.unused_data
        or inflater.unconsumed_tail
    ):
        raise ArtifactVerificationError("encoded report evidence is truncated or has trailing data")
    try:
        report = bootstrap._strict_json(report_bytes, "bootstrap report")
        if not isinstance(report, dict):
            raise ArtifactVerificationError("bootstrap report root must be an object")
        bootstrap._validate_report_shape(report)
    except bootstrap.BootstrapError as error:
        raise ArtifactVerificationError(f"bootstrap report validation failed: {error}") from error
    if bootstrap._canonical_report_bytes(report) != report_bytes:
        raise ArtifactVerificationError("bootstrap report evidence is not canonical")
    return report_bytes


def _parse_utc(value: Any, label: str) -> datetime:
    if not isinstance(value, str):
        raise ArtifactVerificationError(f"{label} is missing")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as error:
        raise ArtifactVerificationError(f"{label} is malformed") from error
    if parsed.tzinfo is None:
        raise ArtifactVerificationError(f"{label} must include a UTC timezone")
    return parsed.astimezone(timezone.utc)


def _verify_run_and_artifact(
    *, api_url: str, repository: str, run_id: int, artifact_id: int, token: str
) -> tuple[dict[str, Any], dict[str, Any]]:
    api_base = api_url.rstrip("/")
    run = _api_json(f"{api_base}/repos/{repository}/actions/runs/{run_id}", token)
    head_repository = run.get("head_repository")
    if (
        run.get("id") != run_id
        or run.get("workflow_id") != EXPECTED_WORKFLOW_ID
        or run.get("name") != EXPECTED_WORKFLOW_NAME
        or run.get("path") != EXPECTED_WORKFLOW_PATH
        or run.get("head_branch") != EXPECTED_MAIN_BRANCH
        or run.get("event") not in {"push", "workflow_dispatch"}
        or run.get("status") != "completed"
        or run.get("conclusion") != "success"
        or not isinstance(run.get("head_sha"), str)
        or re.fullmatch(r"[0-9a-f]{40}", run["head_sha"]) is None
        or not isinstance(head_repository, dict)
        or head_repository.get("full_name") != repository
    ):
        raise ArtifactVerificationError("source run is not a successful main-branch voice provenance run")

    artifact = _api_json(f"{api_base}/repos/{repository}/actions/artifacts/{artifact_id}", token)
    workflow_run = artifact.get("workflow_run")
    if not isinstance(workflow_run, dict):
        raise ArtifactVerificationError("artifact metadata does not identify its source workflow run")
    digest_match = _SHA256_RE.fullmatch(artifact.get("digest", ""))
    if (
        artifact.get("id") != artifact_id
        or artifact.get("name") != EXPECTED_ARTIFACT_NAME
        or artifact.get("expired") is not False
        or workflow_run.get("id") != run_id
        or workflow_run.get("head_sha") != run.get("head_sha")
        or not digest_match
    ):
        raise ArtifactVerificationError("artifact metadata does not match the expected report and source run")
    size = artifact.get("size_in_bytes")
    if type(size) is not int or size <= 0 or size > MAX_ARCHIVE_BYTES:
        raise ArtifactVerificationError("artifact metadata has an invalid archive size")
    expected_download_url = f"{api_base}/repos/{repository}/actions/artifacts/{artifact_id}/zip"
    if artifact.get("archive_download_url") != expected_download_url:
        raise ArtifactVerificationError("artifact metadata has an unexpected archive endpoint")
    return run, {**artifact, "_sha256": digest_match.group(1)}


def verify_artifact(
    *, repository: str, run_id: str, artifact_id: str, token: str,
    api_url: str = "https://api.github.com",
) -> dict[str, Any]:
    run_number = _validate_positive_id(run_id, "source run ID", RUN_ID_RE)
    artifact_number = _validate_positive_id(artifact_id, "artifact ID", ARTIFACT_ID_RE)
    if repository != EXPECTED_REPOSITORY:
        raise ArtifactVerificationError("verifier is restricted to the configured repository")
    if not token:
        raise ArtifactVerificationError("GitHub API token is required")
    parsed_api = urllib.parse.urlsplit(api_url)
    if parsed_api.scheme != "https" or parsed_api.hostname not in {"api.github.com"}:
        raise ArtifactVerificationError("only the official GitHub API host is supported")

    run, artifact = _verify_run_and_artifact(
        api_url=api_url,
        repository=repository,
        run_id=run_number,
        artifact_id=artifact_number,
        token=token,
    )
    archive_url = _get_archive_redirect(artifact["archive_download_url"], token)
    archive_bytes = _download_archive(archive_url, artifact["size_in_bytes"])
    archive_digest = _verify_archive_digest(
        archive_bytes, artifact["_sha256"], artifact["size_in_bytes"]
    )
    report, report_bytes, _ = _report_from_archive(archive_bytes)

    acquired = _parse_utc(report["acquired_at_utc"], "report acquisition timestamp")
    created = _parse_utc(run.get("created_at"), "source run creation timestamp")
    updated = _parse_utc(run.get("updated_at"), "source run completion timestamp")
    margin_seconds = 120
    if not (created.timestamp() - margin_seconds <= acquired.timestamp() <= updated.timestamp() + margin_seconds):
        raise ArtifactVerificationError("report timestamp does not fall within the source run window")

    assets = []
    for item in report["assets"]:
        assets.append({
            "id": item["asset_id"],
            "size_bytes": item["size_bytes"],
            "sha256": item["sha256"],
            "pin_basis": item["digest_provenance"],
            "source_revision": item["source_revision"],
            "source_url": item["source_url"],
            "final_source_host": item["final_source_host"],
            "upstream_digest": item["upstream_digest"],
            "upstream_metadata": item["upstream_metadata"],
        })
    result = {
        "repository": repository,
        "source_run": {
            "id": run_number,
            "head_branch": run["head_branch"],
            "head_sha": run["head_sha"],
            "workflow_name": run["name"],
            "workflow_path": run["path"],
            "status": run["status"],
            "conclusion": run["conclusion"],
            "created_at": run["created_at"],
            "updated_at": run["updated_at"],
        },
        "artifact": {
            "id": artifact_number,
            "name": artifact["name"],
            "archive_size_bytes": artifact["size_in_bytes"],
            "archive_sha256": artifact["_sha256"],
        },
        "report": {
            "schema_version": report["schema_version"],
            "tool_version": report["tool_version"],
            "acquired_at_utc": report["acquired_at_utc"],
            "sha256": hashlib.sha256(report_bytes).hexdigest(),
            "encoding": "zlib+base64",
            "zlib_base64": base64.b64encode(zlib.compress(report_bytes, level=9)).decode("ascii"),
        },
        "assets": assets,
        "piper_repository_commit": report["piper_revision"]["commit_sha"],
        "licensing_review": report["licensing_review"],
    }
    return result


def _write_summary(result: Mapping[str, Any], summary_path: Path) -> None:
    artifact = result["artifact"]
    report = result["report"]
    lines = [
        "## Voice provenance artifact validation",
        "",
        f"- Source run: `{result['source_run']['id']}` ({result['source_run']['head_sha']})",
        f"- Artifact: `{artifact['id']}` / `{artifact['name']}`",
        f"- Archive: `{artifact['archive_size_bytes']}` bytes; SHA-256 `{artifact['archive_sha256']}` (matches GitHub API metadata)",
        f"- Report schema: `{report['schema_version']}`; JSON SHA-256 `{report['sha256']}`; canonical form validated",
        f"- Piper revision: `{result['piper_repository_commit']}`",
        "",
        "| Asset | Bytes | SHA-256 | Pin basis |",
        "| --- | ---: | --- | --- |",
    ]
    for asset in result["assets"]:
        lines.append(
            f"| `{asset['id']}` | {asset['size_bytes']} | `{asset['sha256']}` | `{asset['pin_basis']}` |"
        )
    summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository", default=os.environ.get("GITHUB_REPOSITORY", ""))
    parser.add_argument("--run-id", default=os.environ.get("SOURCE_RUN_ID", ""))
    parser.add_argument("--artifact-id", default=os.environ.get("SOURCE_ARTIFACT_ID", ""))
    parser.add_argument("--api-url", default=os.environ.get("GITHUB_API_URL", "https://api.github.com"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--summary", type=Path, default=None)
    args = parser.parse_args(argv)
    token = os.environ.get("GITHUB_TOKEN", "")
    try:
        result = verify_artifact(
            repository=args.repository,
            run_id=args.run_id,
            artifact_id=args.artifact_id,
            token=token,
            api_url=args.api_url,
        )
        output = args.output.resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, sort_keys=True, separators=(",", ":")) + "\n", encoding="utf-8")
        if args.summary is not None:
            _write_summary(result, args.summary)
        encoded = result["report"]["zlib_base64"]
        chunks = [
            encoded[index:index + MAX_ANNOTATION_CHUNK_CHARS]
            for index in range(0, len(encoded), MAX_ANNOTATION_CHUNK_CHARS)
        ]
        if not chunks or len(chunks) > MAX_ANNOTATION_CHUNKS:
            raise ArtifactVerificationError("compressed report is too large for bounded check-run evidence annotations")
        # Base64 uses no workflow-command delimiters; no raw report text is emitted as a command.
        for index, chunk in enumerate(chunks, 1):
            title = f"Validated voice report zlib+base64 {index}/{len(chunks)}"
            print(
                f"::notice file=docs/ASSET_PROVENANCE.md,line={index},title={title}::{chunk}"
            )
        print(
            "::notice file=docs/ASSET_PROVENANCE.md,line=99,title=Validated report digests::"
            f"run={result['source_run']['id']}; artifact={result['artifact']['id']}; "
            f"archive_sha256={result['artifact']['archive_sha256']}; "
            f"report_sha256={result['report']['sha256']}; chunks={len(chunks)}"
        )
    except (ArtifactVerificationError, OSError, ValueError, KeyError, TypeError) as error:
        # Never print token-bearing URLs, signed query strings, or response bodies.
        safe_error = re.sub(r"[^\x20-\x7e]", "?", str(error))[:1000]
        escaped_error = (
            safe_error.replace("%", "%25").replace("\r", "%0D")
            .replace("\n", "%0A").replace(":", "%3A").replace(",", "%2C")
        )
        print(f"Voice provenance artifact validation failed: {safe_error}", file=sys.stderr)
        print(f"::error title=Voice provenance artifact validation::{escaped_error}")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
