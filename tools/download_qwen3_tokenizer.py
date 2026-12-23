#!/usr/bin/env python3
"""Download the four pinned Qwen3-0.6B tokenizer assets with size/hash checks.

Only the public Hugging Face files at the fixed revision below are accepted.
The assets are written under models/qwen3/tokenizer/, which is git-ignored.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

MODEL_ID = "Qwen/Qwen3-0.6B"
REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"
BASE_URL = f"https://huggingface.co/{MODEL_ID}/resolve/{REVISION}"
ASSETS = {
    "tokenizer.json": (11_422_654, "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"),
    "tokenizer_config.json": (9_732, "d5d09f07b48c3086c508b30d1c9114bd1189145b74e982a265350c923acd8101"),
    "vocab.json": (2_776_833, "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910"),
    "merges.txt": (1_671_853, "8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5"),
}


def verify_file(path: Path, expected_size: int, expected_sha256: str) -> None:
    digest = hashlib.sha256()
    actual_size = 0
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            actual_size += len(chunk)
            if actual_size > expected_size:
                raise ValueError(f"{path}: larger than pinned size {expected_size}")
            digest.update(chunk)
    if actual_size != expected_size:
        raise ValueError(f"{path}: expected {expected_size} bytes, got {actual_size}")
    actual_sha256 = digest.hexdigest()
    if actual_sha256 != expected_sha256:
        raise ValueError(
            f"{path}: pinned SHA-256 mismatch: expected {expected_sha256}, "
            f"got {actual_sha256}"
        )


def download_one(directory: Path, name: str, size: int, sha256: str, force: bool, *, attempts: int = 3) -> None:
    """Download one pinned asset, retrying transient network errors."""
    last_error: Exception | None = None
    for attempt in range(attempts):
        try:
            _download_once(directory, name, size, sha256, force)
            return
        except (urllib.error.URLError, TimeoutError, OSError) as error:
            # Hash/size mismatches (ValueError) are deterministic and are
            # not retried; only transport failures get another attempt.
            last_error = error
            if attempt + 1 < attempts:
                time.sleep(2 ** attempt)
    raise last_error  # type: ignore[misc]


def _download_once(directory: Path, name: str, size: int, sha256: str, force: bool) -> None:
    destination = directory / name
    if destination.exists() and not force:
        verify_file(destination, size, sha256)
        print(f"verified existing {destination} ({size} bytes)")
        return

    partial = destination.with_name(destination.name + ".part")
    url = f"{BASE_URL}/{name}"
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "jarvis-qwen3-tokenizer-downloader/1.0"},
        method="GET",
    )
    digest = hashlib.sha256()
    actual_size = 0
    try:
        with urllib.request.urlopen(request, timeout=60) as response, partial.open("wb") as output:
            content_length = response.headers.get("Content-Length")
            if content_length is not None and int(content_length) != size:
                raise ValueError(
                    f"{name}: server Content-Length {content_length} differs from pinned {size}"
                )
            while chunk := response.read(1024 * 1024):
                actual_size += len(chunk)
                if actual_size > size:
                    raise ValueError(f"{name}: download exceeds pinned size {size}")
                digest.update(chunk)
                output.write(chunk)
            output.flush()
            os.fsync(output.fileno())
        actual_sha256 = digest.hexdigest()
        if actual_size != size or actual_sha256 != sha256:
            raise ValueError(
                f"{name}: downloaded {actual_size} bytes with SHA-256 {actual_sha256}; "
                f"expected {size} bytes and {sha256}"
            )
        os.replace(partial, destination)
        print(f"downloaded and verified {destination} ({size} bytes)")
    except Exception:
        try:
            partial.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--revision",
        default=REVISION,
        help="must be the pinned model revision (other revisions are rejected)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("models/qwen3/tokenizer"),
        help="local ignored asset directory (default: models/qwen3/tokenizer)",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="verify local files and do not access the network",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="replace existing files by atomically downloading the pinned revision",
    )
    args = parser.parse_args()

    if args.revision != REVISION:
        parser.error(f"only {MODEL_ID}@{REVISION} is supported; refusing {args.revision!r}")
    if args.verify_only and args.force:
        parser.error("--verify-only and --force cannot be used together")

    try:
        if not args.verify_only:
            args.output_dir.mkdir(parents=True, exist_ok=True)
        for name, (size, sha256) in ASSETS.items():
            path = args.output_dir / name
            if args.verify_only:
                if not path.is_file():
                    raise FileNotFoundError(f"required asset is missing: {path}")
                verify_file(path, size, sha256)
                print(f"verified {path} ({size} bytes)")
            else:
                download_one(args.output_dir, name, size, sha256, args.force)
    except (OSError, urllib.error.URLError, ValueError) as error:
        print(f"Qwen3 tokenizer asset error: {error}", file=sys.stderr)
        return 1
    print(f"All assets match {MODEL_ID}@{REVISION}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
