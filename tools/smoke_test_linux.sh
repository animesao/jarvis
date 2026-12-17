#!/usr/bin/env bash
set -Eeuo pipefail

artifact_directory="$PWD/release-artifacts"
installer_name="JARVIS-${VERSION}-linux-x64.deb"
installer_path="$artifact_directory/$installer_name"
checksum_path="$installer_path.sha256"
installer_size='unknown'
installer_hash='unknown'
checksum_status='not-run'
install_status='not-run'
assets_status='not-run'
self_test_status='not-run'
uninstall_status='not-run'
user_data_status='not-run'
phase='checksum'
failure_phase=''
install_attempted=0
portaudio_preexisting=0
portaudio_installed_by_smoke=0
portaudio_cleanup_status='not-needed'
smoke_root="$(mktemp -d /tmp/jarvis-installer-smoke.XXXXXX)"
smoke_home="$smoke_root/home"
config_home="$smoke_home/.config"
user_config="$config_home/JARVIS/config.json"
unrelated_data="$smoke_home/unrelated-user-data.txt"
report_path="$smoke_root/self-test.json"
user_config_hash_before=''
unrelated_hash_before=''

package_is_installed() {
  dpkg-query -W -f='${db:Status-Abbrev}' "$1" 2>/dev/null | grep -q '^ii'
}

write_summary_and_cleanup() {
  local exit_code=$?
  trap - EXIT
  set +e
  if (( exit_code != 0 )) && [[ -z "$failure_phase" ]]; then
    failure_phase="$phase"
  fi

  if (( install_attempted )) && package_is_installed jarvis; then
    phase='uninstall'
    if sudo apt-get remove --yes jarvis >/dev/null 2>&1 && ! package_is_installed jarvis; then
      uninstall_status='passed'
    else
      uninstall_status='failed'
      [[ -n "$failure_phase" ]] || failure_phase='uninstall'
    fi
  elif (( install_attempted )) && [[ "$install_status" == 'passed' ]]; then
    uninstall_status='failed'
    [[ -n "$failure_phase" ]] || failure_phase='uninstall'
  elif (( install_attempted )); then
    uninstall_status='passed'
  fi

  if [[ -e /opt/jarvis || -e /usr/bin/jarvis || -e /usr/share/applications/jarvis.desktop ]]; then
    uninstall_status='failed'
    [[ -n "$failure_phase" ]] || failure_phase='uninstall-removal-check'
  fi

  if (( portaudio_preexisting )); then
    portaudio_cleanup_status='pre-existing; preserved'
  elif (( portaudio_installed_by_smoke )) && package_is_installed libportaudio2; then
    if sudo apt-get remove --yes libportaudio2 >/dev/null 2>&1 && ! package_is_installed libportaudio2; then
      portaudio_cleanup_status='removed test-installed runtime library'
    else
      portaudio_cleanup_status='failed'
      [[ -n "$failure_phase" ]] || failure_phase='runtime-dependency-cleanup'
    fi
  fi

  if [[ -n "$user_config_hash_before" && -n "$unrelated_hash_before" &&
        -f "$user_config" && -f "$unrelated_data" ]]; then
    if [[ "$(sha256sum "$user_config" | awk '{print $1}')" == "$user_config_hash_before" &&
          "$(sha256sum "$unrelated_data" | awk '{print $1}')" == "$unrelated_hash_before" ]]; then
      user_data_status='passed'
    else
      user_data_status='failed'
      [[ -n "$failure_phase" ]] || failure_phase='user-data-preservation'
    fi
  elif [[ -n "$user_config_hash_before" || -n "$unrelated_hash_before" ]]; then
    user_data_status='failed'
    [[ -n "$failure_phase" ]] || failure_phase='user-data-preservation'
  fi

  local os_label='Ubuntu 22.04 x86-64 (ubuntu-22.04)'
  {
    echo '## Linux installer smoke test'
    echo
    echo "- Commit: \`$GITHUB_SHA\`"
    echo "- Version: \`$VERSION\`"
    echo "- OS: \`$os_label\` (runner \`$RUNNER_OS\`)"
    echo "- Installer: \`$installer_name\` (${installer_size} bytes)"
    echo "- SHA-256: \`${installer_hash}\` (checksum: \`${checksum_status}\`)"
    echo "- Install: \`${install_status}\`"
    echo "- Installed files and bundled assets: \`${assets_status}\`"
    echo "- Installed self-test (all required checks): \`${self_test_status}\`"
    echo "- Uninstall and package-file removal: \`${uninstall_status}\`"
    echo "- PortAudio runtime dependency cleanup: \`${portaudio_cleanup_status}\`"
    echo "- User-data and unrelated-data preservation: \`${user_data_status}\`"
  } >> "$GITHUB_STEP_SUMMARY"

  rm -rf -- "$smoke_root"
  if [[ "$checksum_status" != 'passed' || "$install_status" != 'passed' ||
        "$assets_status" != 'passed' || "$self_test_status" != 'passed' ||
        "$uninstall_status" != 'passed' || "$user_data_status" != 'passed' ||
        "$portaudio_cleanup_status" == 'failed' ]]; then
    (( exit_code != 0 )) || exit_code=1
    [[ -n "$failure_phase" ]] || failure_phase='result-validation'
  fi
  if (( exit_code != 0 )); then
    echo "Linux installer smoke test failed during ${failure_phase}." >&2
    printf '::error title=Linux installer smoke test::Failed during %s (checksum=%s install=%s assets=%s self-test=%s uninstall=%s user-data=%s PortAudio-cleanup=%s).\n' \
      "$failure_phase" "$checksum_status" "$install_status" "$assets_status" \
      "$self_test_status" "$uninstall_status" "$user_data_status" "$portaudio_cleanup_status"
  else
    printf '::notice title=Linux installer smoke test::Verified exact artifact %s (version %s, SHA-256 %s, checksum %s); Debian package installation %s; bundled Vosk/Piper/neural_runtime assets %s; installed self-test with schema 1 and all eleven required diagnostic IDs %s; package/file removal %s; user-data preservation %s; PortAudio cleanup %s.\n' \
      "$installer_name" "$VERSION" "$installer_hash" "$checksum_status" \
      "$install_status" "$assets_status" "$self_test_status" \
      "$uninstall_status" "$user_data_status" "$portaudio_cleanup_status"
  fi
  exit "$exit_code"
}
trap write_summary_and_cleanup EXIT

if [[ ! -s "$installer_path" || ! -s "$checksum_path" ]]; then
  echo 'Linux installer artifact or checksum is missing.' >&2
  exit 1
fi
mapfile -t artifact_names < <(
  find "$artifact_directory" -mindepth 1 -maxdepth 1 -type f -printf '%f\n' | sort
)
expected_artifact_names="$(printf '%s\n' "$installer_name" "$installer_name.sha256" | sort)"
actual_artifact_names="$(printf '%s\n' "${artifact_names[@]}")"
if [[ "$(find "$artifact_directory" -mindepth 1 -maxdepth 1 ! -type f -print -quit)" ||
      "$actual_artifact_names" != "$expected_artifact_names" ]]; then
  echo 'Downloaded Linux artifact contains an unexpected file set.' >&2
  exit 1
fi
installer_size="$(stat -c '%s' "$installer_path")"
installer_hash="$(sha256sum "$installer_path" | awk '{print $1}')"
if [[ "$(wc -l < "$checksum_path")" -ne 1 ]]; then
  echo 'Linux installer checksum file has an unexpected format.' >&2
  exit 1
fi
read -r declared_hash declared_name extra < "$checksum_path"
if [[ -n "${extra:-}" || "$declared_name" != "$installer_name" ||
      ! "$declared_hash" =~ ^[[:xdigit:]]{64}$ ||
      "${declared_hash,,}" != "$installer_hash" ]]; then
  echo 'Linux installer checksum file does not match the downloaded artifact.' >&2
  exit 1
fi
(
  cd "$artifact_directory"
  sha256sum --check "${installer_name}.sha256"
)
checksum_status='passed'

phase='install'
if [[ -e /opt/jarvis || -e /usr/bin/jarvis || -e /usr/share/applications/jarvis.desktop ]]; then
  echo 'The clean-runner installation paths already exist.' >&2
  exit 1
fi
if package_is_installed jarvis; then
  echo 'Clean-runner precondition failed: J.A.R.V.I.S. is already installed.' >&2
  exit 1
fi
if package_is_installed libportaudio2; then
  portaudio_preexisting=1
fi
sudo apt-get update
if (( ! portaudio_preexisting )); then
  # Mark before invoking apt so the EXIT trap can remove a package installed by
  # a partially failed apt operation as well as by a successful one.
  portaudio_installed_by_smoke=1
  sudo apt-get install --yes --no-install-recommends libportaudio2
  if ! package_is_installed libportaudio2; then
    echo 'PortAudio runtime dependency installation failed.' >&2
    exit 1
  fi
fi
install_attempted=1
sudo apt-get install --yes --no-install-recommends "$installer_path"
install_status='passed'

phase='installed-assets'
[[ -x /opt/jarvis/JARVIS ]]
[[ -x /usr/bin/jarvis ]]
[[ -f /usr/share/applications/jarvis.desktop ]]
[[ "$(dpkg-query -W -f='${Version}' jarvis)" == "$VERSION" ]]
resource_root='/opt/jarvis/_internal'
if [[ ! -f "$resource_root/config.json" || ! -f "$resource_root/VERSION" ]]; then
  resource_root='/opt/jarvis'
fi
[[ -f "$resource_root/config.json" ]]
[[ "$(tr -d '\r\n' < "$resource_root/VERSION")" == "$VERSION" ]]
for notice in PROJECT-LICENSE.txt Vosk-COPYING THIRD_PARTY_NOTICES.md CORRESPONDING-SOURCE.md; do
  [[ -s "$resource_root/third_party_licenses/$notice" ]]
done
asset_root="$resource_root/assets"
for language in ru en; do
  vosk_root="$asset_root/vosk-$language"
  model_found=0
  for model_dir in "$vosk_root"/vosk-model*/; do
    if [[ -s "$model_dir/am/final.mdl" ]]; then
      model_found=1
      break
    fi
  done
  [[ "$model_found" -eq 1 ]]
done
for voice in ru_RU-denis-medium en_US-joe-medium; do
  [[ -s "$asset_root/piper-voices/$voice.onnx" ]]
  [[ -s "$asset_root/piper-voices/$voice.onnx.json" ]]
  [[ -s "$asset_root/piper-voices/$voice.MODEL_CARD" ]]
done
assets_status='passed'

phase='self-test'
mkdir -p "$config_home/JARVIS"
sentinel="installer-smoke-$(date +%s)-$$"
# Deliberately invalid JSON makes any accidental user-config load fail.
printf 'installer-smoke-user-config:%s\n' "$sentinel" > "$user_config"
printf '%s\n' "$sentinel" > "$unrelated_data"
user_config_hash_before="$(sha256sum "$user_config" | awk '{print $1}')"
unrelated_hash_before="$(sha256sum "$unrelated_data" | awk '{print $1}')"
if ! timeout --kill-after=5s 120s env HOME="$smoke_home" XDG_CONFIG_HOME="$config_home" \
    /usr/bin/jarvis --self-test-json "$report_path"; then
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
        and isinstance(report["status"], str)
        and report["status"] == "pass"
        and isinstance(report["version"], str)
        and report["version"] == sys.argv[2]
        and len(checks) == len(required)
        and all(
            isinstance(check.get("id"), str)
            and isinstance(check.get("required"), bool)
            and isinstance(check.get("status"), str)
            and isinstance(check.get("detail"), str)
            for check in checks
        )
        and len(by_id) == len(checks)
        and by_id.keys() == required
        and all(
            check["required"] is True
            and check["status"] == "pass"
            and isinstance(check["detail"], str)
            for check in checks
        )
    )
except Exception:
    valid = False
if not valid:
    print("Installed self-test report is missing required passing checks.", file=sys.stderr)
    raise SystemExit(1)
PY
self_test_status='passed'
phase='user-data-preservation'
[[ "$(sha256sum "$user_config" | awk '{print $1}')" == "$user_config_hash_before" ]]
[[ "$(sha256sum "$unrelated_data" | awk '{print $1}')" == "$unrelated_hash_before" ]]
user_data_status='passed'
