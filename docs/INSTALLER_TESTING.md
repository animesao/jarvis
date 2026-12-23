# Installer and runtime testing

## Automated installer smoke tests

The `Release installers` workflow builds all three platform packages first, then gives each
smoke-test job the matching artifact from that same workflow run. The Windows
job verifies the SHA-256 sidecar, silently installs on a clean Windows runner
to Inno Setup's default per-user Local AppData directory, verifies the HKCU-only
uninstall registration, checks the installed executable and bundled
resources, runs the installed application's `--self-test-json` mode with a
timeout, silently uninstalls, and
checks that application files were removed while isolated user-config and
unrelated-data fixtures stayed unchanged. The Ubuntu 22.04 job performs the
equivalent checksum, `.deb` installation, resource/self-test, removal, and data
preservation checks. The macOS job verifies the zip checksum, unpacks
`JARVIS.app`, and runs the installed `--self-test-json` mode. The macOS
package is unsigned and not notarized; on first launch macOS Gatekeeper
may require approving the app in System Settings.

The self-test accepts an **absolute report path**, for example:

```text
JARVIS.exe --self-test-json "C:\Users\you\AppData\Local\Temp\jarvis-self-test.json"
```

```bash
python desktop/run.py --self-test-json /tmp/jarvis-source-self-test.json
/usr/bin/jarvis --self-test-json /tmp/jarvis-self-test.json
```

The report marks each check `required: true`; all eleven checks are mandatory
for the packaged desktop runtime. IDs are stable:

| Check ID | What it validates |
| --- | --- |
| `app.resources` | Entry point (source or frozen executable), packaged defaults, version file, and asset root |
| `app.version` | Semantic `MAJOR.MINOR.PATCH` version |
| `config.packaged` | Shape and required fields of the packaged default config only |
| `assets.vosk.ru`, `assets.vosk.en` | Non-empty Vosk acoustic model `am/final.mdl` for each language |
| `assets.piper.ru`, `assets.piper.en` | Non-empty ONNX voice file, parseable Piper metadata, and the preserved non-empty `MODEL_CARD` with Dataset and Training sections |
| `runtime.portaudio` | Compatible 64-bit library load and architecture without audio initialization/device access |
| `runtime.native_library` | Packaged `neural_runtime` shared library loads and reports compatible runtime/inference C ABI versions without opening a model |
| `runtime.modules` | Safe imports plus presence-only checks for side-effectful audio/UI modules |
| `runtime.onnx_cpu` | ONNX Runtime's `CPUExecutionProvider` for local speech synthesis |

The app has no Ollama, Transformers, cloud, or other external inference route.
The self-test loads the packaged native runtime but does not load model/tokenizer
assets; free-form chat readiness remains separately gated on verified local
artifacts and provenance.

It writes a sanitized JSON report atomically and exits nonzero if a required
check fails. It does not load user configuration, start the assistant or tray,
query/open audio devices, make network requests, download assets, load a model or
tokenizer, or create an ONNX inference session. Runtime modules without startup side
effects are imported; the sounddevice and tray packages are only checked for
presence so their import-time audio/UI initialization is avoided. PortAudio is
loaded only to verify the native library and process architecture; that does
not establish that a real microphone or speaker works.

**Hosted CI cannot establish physical microphone/speaker functionality.** Its
self-test and install/uninstall checks validate packaging and runtime loading
only. Complete the appropriate physical checklist below on real hardware before
claiming end-to-end audio works.

## Physical Windows 11 checklist

Use a clean Windows 11 x64 or x64-compatible system and a standard user account.
The installer is intended to install per-user under Local AppData and should
not request administrator elevation.

- [ ] Verify the downloaded setup executable against its published SHA-256
      checksum before running it.
- [ ] Install per-user; confirm the Start menu shortcut appears and the app
      starts. Confirm the packaged `neural_runtime` library is present and no
      Ollama service, Transformers stack, or external chat model was installed.
- [ ] Grant microphone permission if Windows requests it. Check Windows input
      privacy settings, select a working microphone, and confirm the input
      meter reacts to speech. Check the selected output device and speaker
      volume.
- [ ] With network access disabled, start J.A.R.V.I.S. and test the wake word
      (“Джарвис” or “Jarvis”), Vosk recognition, and a local command such as
      “Который час?” / “What time is it?”. Confirm the reply is audible through
      Piper and the expected Russian/English voice is selected.
- [ ] While active, say the configured stop word (for example, “хватит” or
      “stop”). Confirm the active conversation ends and the assistant returns
      to waiting for its wake word.
- [ ] Keep Ollama and external inference services absent during the checks.
      Confirm the packaged `neural_runtime` library passes its ABI smoke check.
      A general chat request must not fall back to Ollama or Transformers; it
      remains unavailable until official checkpoint and tokenizer artifacts
      have been provisioned and all provenance/readiness gates are independently
      verified. Local time/date skills should still work offline.
- [ ] With network access restored and a newer stable release available, start
      the app and verify that the update notice identifies the newer version,
      opens the official GitHub release page, and can be dismissed. Confirm it
      does not silently download or install an update. If no newer release is
      available, record this check as blocked rather than forcing an update.
- [ ] Exit the app and uninstall it through Windows Apps/Installed apps or its
      uninstaller. Verify the application files and Start menu entry are gone.
      Verify any existing J.A.R.V.I.S. user configuration and unrelated files
      remain intact.

## Physical Ubuntu 22.04 checklist

Use a clean x86-64 Ubuntu 22.04 machine with a working desktop session, real
microphone, and speakers/headphones.

- [ ] Verify the downloaded `.deb` against its published SHA-256 checksum.
- [ ] Install with `sudo apt install ./JARVIS-<version>-linux-x64.deb`. Confirm
      `/usr/bin/jarvis` and the J.A.R.V.I.S. desktop entry are present, the
      `neural_runtime` library is packaged, and no external chat service or
      model has been installed.
- [ ] Check the desktop's microphone permission/input selection and level. Set
      a working output device and audible volume; confirm the microphone and
      speakers independently before launching the assistant.
- [ ] With network disconnected, launch J.A.R.V.I.S. and test the wake word,
      Vosk recognition, and a local command such as “Который час?” / “What time
      is it?”. Confirm the reply is synthesized by Piper and audible through
      the selected output device.
- [ ] Say the configured stop word (for example, “хватит” or “stop”) during an
      active exchange. Confirm the assistant stops the exchange and waits for
      its wake word again.
- [ ] Keep Ollama and external inference services absent during the checks.
      Confirm the packaged `neural_runtime` library passes its ABI smoke check.
      A general chat request must not fall back to Ollama or Transformers; it
      remains unavailable until official checkpoint and tokenizer artifacts
      have been provisioned and all provenance/readiness gates are independently
      verified. Local time/date skills should still work offline.
- [ ] Restore network access and, when a newer stable release is available,
      verify the startup update notice identifies it and opens the official
      GitHub release page. Dismiss the notice and confirm no automatic update
      installation occurs. If no newer release is available, record the check
      as blocked.
- [ ] Uninstall with `sudo apt remove jarvis`. Confirm `/opt/jarvis`,
      `/usr/bin/jarvis`, and the desktop entry are removed. Verify user config
      under `~/.config/JARVIS` and unrelated home-directory files remain intact.

## Asset reproducibility and provenance

`assets.lock.json` is a strict, schema-versioned lock outside the ignored
`assets/` directory. Release jobs download assets only through
`setup_assets.py`, then run `python setup_assets.py --verify` before freezing;
`tools/build_desktop.py` repeats the offline verification. Vosk archives are
size/hash checked before bounded ZIP inspection and staged extraction. The two
Piper model/config/MODEL_CARD triplets are validated together and installed as
a verified directory set. The packaged diagnostic and both installer smoke
tests require each voice's card.

The successful metadata-only [provenance run](https://github.com/animesao/jarvis/actions/runs/50049165539)
reported candidate hashes and one immutable Piper revision, but its artifact
payload has not been independently downloaded and validated in this workspace.
The checked-in lock therefore remains `bootstrap-blocked` with null pins; neither
`setup_assets.py` nor release packaging can proceed from those reported values.
`assets/` and `.asset-cache/` are ignored, and `--verify` is offline. Separate
redistribution reviews are also pending for both Piper voices and the Vosk
model bundle; the exact Piper training-chain review is incomplete and the Vosk
archives contain no recognized license/notice files. The Release installers
workflow requires an active lock plus the combined approval gate before fetching
model payloads; the desktop build repeats the gate. See
[`ASSET_PROVENANCE.md`](ASSET_PROVENANCE.md) for the report digest, candidate
metadata, review gaps, and remaining release blockers. Regular CI uses small
synthetic fixtures and does not fetch models. Those fixtures validate code
paths only; they are not evidence of official asset identity, licensing, or
successful installer packaging.

Do not infer or report an upstream asset hash from an installer hash. Each
workflow run separately records and verifies the SHA-256 of the installer it
produced; that identifies those installer bytes for that run and does not prove
which voice bytes were included or grant rights to redistribute them. Integrity
pins establish byte identity, not legal permission. Review the exact voice
cards and full training chain before publishing an installer.

### License and source release gate

The desktop freeze stages `third_party_licenses/` after the asset approval and
integrity checks. Installer smoke tests check that the installed resource root
contains nonempty project, Vosk, third-party and source notices. Windows also
stages the PortAudio license under `third_party_licenses/vendor/portaudio/`.
The `srt==3.5.3` fallback is the unchanged LICENSE from the PyPI sdist
(SHA-256 `4884315043a4f0740fd1f878ed6caa376ac06d70e135f306a6dc44632eed0cc0`).

For audit only, run `python -m tools.build_corresponding_source --version
<version> --output-dir <audit-directory>` in the Linux release virtualenv.
It archives the committed `HEAD` (not working-tree edits), pinned upstream
sdists, and selected files from installed packages and writes a checksum.
This is a **candidate**, not a verified complete Corresponding Source release.
Before publication, reconcile both platform bundles against their actual
wheel/native-library inventories, verify the sources and build/install scripts
for bundled binaries (including Piper's native dependencies), and review LGPL
replacement/relinking requirements. Only then wire the reviewed archive into
release publication and verify the installer notice URL resolves to that exact
archive. The current workflow does not publish this candidate. Keep the asset
lock blocked until provenance and redistribution approvals are independently
recorded; a checksum, a source notice, or an engine license is not approval
for voice weights.

Both tagged releases and manual installer dry runs now check the voice asset
lock in a shared release preflight. If the lock is blocked or redistribution
is not approved, the workflow reports the reason in the preflight log and
skips both installer builders before package installation. Release CI tests
still run independently. A manual dry run is not a way to bypass the gate.
