#!/usr/bin/env bash
# Smoke-test the macOS release artifact: verify the checksum, unpack the
# zip, and run the packaged self-test. This does not launch the GUI or use
# audio hardware.
set -euo pipefail

VERSION="${VERSION:?VERSION must be set}"
ARTIFACT_DIR="${ARTIFACT_DIR:-release-artifacts}"
smoke_root="$(mktemp -d)"
trap 'rm -rf "$smoke_root"' EXIT

package_name="JARVIS-${VERSION}-macos-arm64.zip"
package_path="${ARTIFACT_DIR}/${package_name}"
checksum_path="${package_name}.sha256"

test -s "$package_path"
test -s "${ARTIFACT_DIR}/${checksum_path}"
(cd "$ARTIFACT_DIR" && shasum -a 256 -c "$checksum_path")

mkdir -p "$smoke_root/unpacked"
unzip -q "$package_path" -d "$smoke_root/unpacked"
app="$smoke_root/unpacked/JARVIS.app"
executable="$app/Contents/MacOS/JARVIS"
test -x "$executable"

report_path="$smoke_root/self-test.json"
# macOS has no GNU `timeout`; perl's alarm provides the same 120s bound.
if ! perl -e 'alarm 120; exec @ARGV' "$executable" --self-test-json "$report_path"; then
  echo 'Installed self-test returned a failure or exceeded the two-minute timeout.' >&2
  exit 1
fi
python3 - "$report_path" "$VERSION" <<'PY'
import json
import sys

required = {
    "app.resources",
    "app.version",
    "config.packaged",
    "assets.vosk.ru",
    "assets.vosk.en",
    "assets.piper.ru",
    "assets.piper.en",
    "runtime.portaudio",
    "runtime.native_library",
    "runtime.modules",
    "runtime.onnx_cpu",
}
try:
    with open(sys.argv[1], encoding="utf-8") as report_file:
        report = json.load(report_file)
    checks = report["checks"]
    valid = isinstance(checks, list) and all(
        isinstance(check, dict) for check in checks
    )
    by_id = {check["id"]: check for check in checks} if valid else {}
    valid = (
        valid
        and report["schema_version"] == 1
        and report.get("status") == "pass"
        and report.get("version") == sys.argv[2]
        and len(checks) == len(required)
        and all(
            isinstance(check.get("id"), str)
            and isinstance(check.get("required"), bool)
            and isinstance(check.get("status"), str)
            and isinstance(check.get("detail"), str)
            for check in checks
        )
        and len(by_id) == len(checks)
        and set(by_id) == required
        and all(
            check["required"] is True and check["status"] == "pass"
            for check in checks
        )
    )
except Exception:
    valid = False
if not valid:
    print("Installed self-test report is missing required passing checks.", file=sys.stderr)
    raise SystemExit(1)
PY

printf '::notice title=macOS smoke test::Verified exact artifact %s (version %s); checksum, unpacked .app, and installed self-test passed.\n' \
  "$package_name" "$VERSION"
