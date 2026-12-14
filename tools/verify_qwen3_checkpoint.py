#!/usr/bin/env python3
"""Offline integrity preflight for the pinned single-file Qwen3-0.6B checkpoint.

This tool never downloads artifacts and never changes either native trust flag.
A matching local digest is only a comparison to the checked-in expected value;
it is not independent proof of Hugging Face provenance or real-model inference.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import stat
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
APPLICATION_CONFIG = REPOSITORY_ROOT / "config.json"
DEFAULT_CHECKPOINT_DIR = REPOSITORY_ROOT / "models" / "qwen3" / "checkpoint"
PINNED_MODEL_ID = "Qwen/Qwen3-0.6B"
PINNED_REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"
EXPECTED_CONFIG_FILE = "config.json"
EXPECTED_WEIGHT_FILE = "model.safetensors"
MAX_CONFIG_BYTES = 16 * 1024 * 1024
HASH_CHUNK_BYTES = 4 * 1024 * 1024


class CheckpointIntakeError(ValueError):
    """A local artifact did not satisfy the pinned offline intake contract."""


@dataclass(frozen=True)
class ArtifactPin:
    model_id: str
    revision: str
    required_files: tuple[str, ...]
    config_file: str
    weight_file: str
    weight_size_bytes: int
    weight_sha256: str
    manifest_path: Path


@dataclass(frozen=True)
class IntakeResult:
    model_id: str
    revision: str
    weight_file: str
    weight_size_bytes: int
    weight_sha256: str
    configuration_precheck: str
    local_file_integrity_matches_declared_pin: bool = True
    native_loader_compatibility_validated: bool = False
    official_qwen3_0_6b_checkpoint_validated: bool = False


def _read_json(path: Path, description: str) -> dict[str, Any]:
    try:
        with path.open("r", encoding="utf-8") as stream:
            value = json.load(stream)
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise CheckpointIntakeError(f"cannot read {description} '{path}': {error}") from error
    if not isinstance(value, dict):
        raise CheckpointIntakeError(f"{description} '{path}' must contain a JSON object")
    return value


def load_artifact_pin(app_config_path: Path = APPLICATION_CONFIG) -> ArtifactPin:
    """Load the checkpoint pin referenced by app config and enforce the fixed source."""
    app_config_path = Path(app_config_path)
    app_root = app_config_path.resolve().parent
    application = _read_json(app_config_path, "application config")
    model_id = application.get("native_model_id")
    if model_id != PINNED_MODEL_ID:
        raise CheckpointIntakeError(
            f"native_model_id must remain {PINNED_MODEL_ID!r}, got {model_id!r}"
        )

    manifest_relative = application.get("native_checkpoint_artifact_manifest")
    if not isinstance(manifest_relative, str) or not manifest_relative:
        raise CheckpointIntakeError(
            "application config is missing native_checkpoint_artifact_manifest"
        )
    relative_path = Path(manifest_relative)
    if relative_path.is_absolute():
        raise CheckpointIntakeError("checkpoint artifact manifest path must be relative")
    manifest_path = (app_root / relative_path).resolve()
    try:
        manifest_path.relative_to(app_root)
    except ValueError as error:
        raise CheckpointIntakeError(
            "checkpoint artifact manifest must resolve inside the repository"
        ) from error

    manifest = _read_json(manifest_path, "checkpoint artifact manifest")
    if manifest.get("schema_version") != 1:
        raise CheckpointIntakeError("unsupported checkpoint artifact manifest schema")

    source = manifest.get("source")
    if not isinstance(source, dict):
        raise CheckpointIntakeError("checkpoint manifest source must be a JSON object")
    if source.get("model_id") != model_id:
        raise CheckpointIntakeError(
            "checkpoint manifest model_id differs from application native_model_id"
        )
    revision = source.get("revision")
    if revision != PINNED_REVISION or not isinstance(revision, str):
        raise CheckpointIntakeError(
            f"checkpoint manifest must pin {PINNED_MODEL_ID}@{PINNED_REVISION}"
        )

    snapshot = manifest.get("snapshot")
    if not isinstance(snapshot, dict):
        raise CheckpointIntakeError("checkpoint manifest snapshot must be a JSON object")
    required_files = snapshot.get("required_files")
    if required_files != [EXPECTED_CONFIG_FILE, EXPECTED_WEIGHT_FILE]:
        raise CheckpointIntakeError(
            "checkpoint manifest must require exactly config.json and model.safetensors"
        )
    if snapshot.get("layout") != "single_file":
        raise CheckpointIntakeError("checkpoint manifest must declare the single-file layout")
    if snapshot.get("config_file") != EXPECTED_CONFIG_FILE:
        raise CheckpointIntakeError("checkpoint manifest config filename is not supported")
    if snapshot.get("weight_file") != EXPECTED_WEIGHT_FILE:
        raise CheckpointIntakeError("checkpoint manifest weight filename is not supported")

    weight_size = snapshot.get("weight_size_bytes")
    if isinstance(weight_size, bool) or not isinstance(weight_size, int) or weight_size <= 0:
        raise CheckpointIntakeError("checkpoint manifest weight_size_bytes must be positive")
    weight_sha256 = snapshot.get("weight_sha256")
    if not isinstance(weight_sha256, str) or re.fullmatch(r"[0-9a-f]{64}", weight_sha256) is None:
        raise CheckpointIntakeError("checkpoint manifest weight_sha256 must be lowercase SHA-256")

    evidence = manifest.get("evidence")
    if not isinstance(evidence, dict):
        raise CheckpointIntakeError("checkpoint manifest evidence must be a JSON object")
    for key in (
        "canonical_revision_tree_verified",
        "weight_digest_verified_against_canonical_source",
        "official_qwen3_0_6b_checkpoint_validated",
    ):
        if evidence.get(key) is not False:
            raise CheckpointIntakeError(
                f"local intake cannot promote manifest evidence field {key!r}"
            )

    return ArtifactPin(
        model_id=model_id,
        revision=revision,
        required_files=tuple(required_files),
        config_file=EXPECTED_CONFIG_FILE,
        weight_file=EXPECTED_WEIGHT_FILE,
        weight_size_bytes=weight_size,
        weight_sha256=weight_sha256,
        manifest_path=manifest_path,
    )


def _require_regular_file(path: Path, description: str) -> os.stat_result:
    try:
        file_stat = path.lstat()
    except OSError as error:
        raise CheckpointIntakeError(f"cannot inspect {description} '{path}': {error}") from error
    if not stat.S_ISREG(file_stat.st_mode):
        raise CheckpointIntakeError(f"{description} must be a regular, non-symlink file: '{path}'")
    return file_stat


def _same_file_identity(left: os.stat_result, right: os.stat_result) -> bool:
    identity_fields = ("st_dev", "st_ino")
    for field in identity_fields:
        left_value = getattr(left, field, 0)
        right_value = getattr(right, field, 0)
        if left_value and right_value and left_value != right_value:
            return False
    return True


def _sha256_file(path: Path, expected_size: int) -> str:
    path_stat = _require_regular_file(path, "checkpoint weight file")
    if path_stat.st_size != expected_size:
        raise CheckpointIntakeError(
            f"{path.name}: expected {expected_size} bytes, got {path_stat.st_size}"
        )

    digest = hashlib.sha256()
    actual_size = 0
    try:
        with path.open("rb") as stream:
            opened_stat = os.fstat(stream.fileno())
            if not stat.S_ISREG(opened_stat.st_mode) or not _same_file_identity(
                path_stat, opened_stat
            ):
                raise CheckpointIntakeError(
                    f"{path.name}: file identity changed while opening for verification"
                )
            while chunk := stream.read(HASH_CHUNK_BYTES):
                actual_size += len(chunk)
                if actual_size > expected_size:
                    raise CheckpointIntakeError(
                        f"{path.name}: read more than the pinned {expected_size} bytes"
                    )
                digest.update(chunk)
            after_stat = os.fstat(stream.fileno())
    except CheckpointIntakeError:
        raise
    except OSError as error:
        raise CheckpointIntakeError(
            f"cannot hash checkpoint weight file '{path}': {error}"
        ) from error

    if actual_size != expected_size:
        raise CheckpointIntakeError(
            f"{path.name}: expected {expected_size} bytes while reading, got {actual_size}"
        )
    if (
        after_stat.st_size != opened_stat.st_size
        or after_stat.st_mtime_ns != opened_stat.st_mtime_ns
        or after_stat.st_ctime_ns != opened_stat.st_ctime_ns
    ):
        raise CheckpointIntakeError(f"{path.name}: changed during verification")
    if not _same_file_identity(opened_stat, _require_regular_file(path, "checkpoint weight file")):
        raise CheckpointIntakeError(f"{path.name}: path identity changed during verification")
    return digest.hexdigest()


def verify_checkpoint_directory(directory: Path, pin: ArtifactPin) -> IntakeResult:
    """Check local layout, config identity fields, and the pinned weight digest only."""
    directory = Path(directory)
    if not directory.is_dir():
        raise CheckpointIntakeError(f"checkpoint directory is missing or unreadable: '{directory}'")

    try:
        entries = list(directory.iterdir())
    except OSError as error:
        raise CheckpointIntakeError(
            f"cannot list checkpoint directory '{directory}': {error}"
        ) from error
    names = {entry.name for entry in entries}
    expected_names = set(pin.required_files)
    missing = sorted(expected_names - names)
    unexpected = sorted(names - expected_names)
    if missing or unexpected:
        details: list[str] = []
        if missing:
            details.append("missing: " + ", ".join(missing))
        if unexpected:
            details.append("unexpected: " + ", ".join(unexpected))
        raise CheckpointIntakeError(
            "checkpoint directory must contain exactly config.json and model.safetensors ("
            + "; ".join(details)
            + ")"
        )

    config_path = directory / pin.config_file
    config_stat = _require_regular_file(config_path, "checkpoint config")
    if config_stat.st_size == 0 or config_stat.st_size > MAX_CONFIG_BYTES:
        raise CheckpointIntakeError(
            f"{pin.config_file}: expected 1..{MAX_CONFIG_BYTES} bytes, got {config_stat.st_size}"
        )
    model_config = _read_json(config_path, "checkpoint config")
    if model_config.get("model_type") != "qwen3":
        raise CheckpointIntakeError("checkpoint config model_type must be 'qwen3'")
    architectures = model_config.get("architectures")
    if not isinstance(architectures, list) or "Qwen3ForCausalLM" not in architectures:
        raise CheckpointIntakeError(
            "checkpoint config architectures must include 'Qwen3ForCausalLM'"
        )

    actual_sha256 = _sha256_file(directory / pin.weight_file, pin.weight_size_bytes)
    if actual_sha256 != pin.weight_sha256:
        raise CheckpointIntakeError(
            f"{pin.weight_file}: SHA-256 mismatch: expected {pin.weight_sha256}, "
            f"got {actual_sha256}"
        )

    return IntakeResult(
        model_id=pin.model_id,
        revision=pin.revision,
        weight_file=pin.weight_file,
        weight_size_bytes=pin.weight_size_bytes,
        weight_sha256=actual_sha256,
        configuration_precheck="qwen3/Qwen3ForCausalLM JSON identity fields matched",
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=DEFAULT_CHECKPOINT_DIR,
        help="local directory containing exactly config.json and model.safetensors",
    )
    args = parser.parse_args()

    try:
        pin = load_artifact_pin()
        result = verify_checkpoint_directory(args.checkpoint_dir, pin)
    except CheckpointIntakeError as error:
        print(f"Qwen3 checkpoint intake error: {error}", file=sys.stderr)
        return 1

    print(
        json.dumps(
            {
                "model_id": result.model_id,
                "revision": result.revision,
                "local_file_integrity_matches_declared_pin": (
                    result.local_file_integrity_matches_declared_pin
                ),
                "weight_file": result.weight_file,
                "weight_size_bytes": result.weight_size_bytes,
                "weight_sha256": result.weight_sha256,
                "configuration_precheck": result.configuration_precheck,
                "native_loader_compatibility_validated": (
                    result.native_loader_compatibility_validated
                ),
                "official_qwen3_0_6b_checkpoint_validated": (
                    result.official_qwen3_0_6b_checkpoint_validated
                ),
                "note": (
                    "Local integrity matching a checked-in expected digest does not establish "
                    "canonical upstream provenance. Run the native structural validator; "
                    "real-weight inference and both trust gates remain separate."
                ),
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
