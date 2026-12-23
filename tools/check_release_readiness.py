#!/usr/bin/env python3
"""Report whether a release can be built from this checkout.

This is a diagnostic, not a gate override: it reads the same lock and
manifest files the build uses and lists every blocker. It never flips
a provenance flag or relaxes a gate — a green report only means the
inputs are present and consistent; the maintainer still owns the
provenance/licensing decisions documented in docs/ASSET_PROVENANCE.md.

Exit code 0 = no blockers found, 1 = at least one blocker.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load_json(path: Path) -> dict | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def check_assets_lock(path: Path) -> list[str]:
    data = _load_json(path)
    if data is None:
        return [f"assets lock is missing or invalid: {path}"]
    blockers: list[str] = []
    if data.get("state") != "active":
        blockers.append(
            f"assets.lock.json state is {data.get('state')!r} (must be 'active')"
        )
    for asset in data.get("assets", []):
        if not asset.get("sha256") or not asset.get("size_bytes"):
            blockers.append(f"asset {asset.get('id')!r} has no sha256/size pin")
    policies = data.get("redistribution_policy", {})
    for voice, policy in policies.items():
        if not policy.get("distribution_approved"):
            blockers.append(f"redistribution of {voice} is not approved")
        if not policy.get("review_record"):
            blockers.append(f"redistribution of {voice} has no review record")
    return blockers


def check_qwen_manifest(path: Path) -> list[str]:
    data = _load_json(path)
    if data is None:
        return [f"Qwen3 checkpoint manifest is missing or invalid: {path}"]
    evidence = data.get("evidence", {})
    blockers: list[str] = []
    if not evidence.get("canonical_revision_tree_verified"):
        blockers.append("Qwen3 canonical revision tree is not verified")
    if not evidence.get("weight_digest_verified_against_canonical_source"):
        blockers.append("Qwen3 weight digest is not verified against the canonical source")
    if not evidence.get("official_qwen3_0_6b_checkpoint_validated"):
        blockers.append("official Qwen3-0.6B checkpoint is not validated")
    return blockers


def check_version(root: Path) -> list[str]:
    version_file = root / "VERSION"
    changelog = root / "CHANGELOG.md"
    try:
        version = version_file.read_text(encoding="utf-8").strip()
    except OSError:
        return ["VERSION file is missing"]
    try:
        text = changelog.read_text(encoding="utf-8")
    except OSError:
        return ["CHANGELOG.md is missing"]
    if f"## [{version}]" not in text:
        return [f"CHANGELOG.md has no section for version {version}"]
    return []


def check_config(root: Path) -> list[str]:
    data = _load_json(root / "config.json")
    if data is None:
        return ["config.json is missing or invalid"]
    blockers: list[str] = []
    if data.get("backend") != "native":
        blockers.append("config backend must be 'native'")
    if not data.get("native_model_path"):
        blockers.append("config native_model_path is empty (no local checkpoint)")
    if not data.get("native_tokenizer_path"):
        blockers.append("config native_tokenizer_path is empty (no local tokenizer)")
    return blockers


def collect_blockers(root: Path = ROOT) -> list[str]:
    blockers: list[str] = []
    blockers.extend(check_assets_lock(root / "assets.lock.json"))
    blockers.extend(check_qwen_manifest(root / "neural_runtime" / "qwen3_checkpoint_artifacts.json"))
    blockers.extend(check_version(root))
    blockers.extend(check_config(root))
    return blockers


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args(argv)
    blockers = collect_blockers(args.root)
    if not blockers:
        print("Release readiness: OK — no blockers found.")
        return 0
    print(f"Release readiness: BLOCKED ({len(blockers)} blocker(s)):")
    for blocker in blockers:
        print(f"  - {blocker}")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
