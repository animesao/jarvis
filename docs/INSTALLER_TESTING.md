# Installer and runtime testing

## Automated installer smoke tests

The `Release installers` workflow builds both installers first, then gives each
smoke-test job the matching artifact from that same workflow run. The Windows
job verifies the SHA-256 sidecar, silently installs on a clean Windows runner
to Inno Setup's default per-user Local AppData directory, verifies the HKCU-only
uninstall registration, checks the installed executable and bundled
resources, runs the installed application's `--self-test-json` mode with a
timeout, silently uninstalls, and
checks that application files were removed while isolated user-config and
unrelated-data fixtures stayed unchanged. The Ubuntu 22.04 job performs the
equivalent checksum, `.deb` installation, resource/self-test, removal, and data
preservation checks.

The self-test accepts an **absolute report path**, for example:

```text
JARVIS.exe --self-test-json "C:\Users\you\AppData\Local\Temp\jarvis-self-test.json"
```

```bash
python desktop/run.py --self-test-json /tmp/jarvis-source-self-test.json
/usr/bin/jarvis --self-test-json /tmp/jarvis-self-test.json
```

The report marks each check `required: true`; all ten checks are mandatory for
the packaged desktop runtime. IDs are stable:

| Check ID | What it validates |
| --- | --- |
| `app.resources` | Entry point (source or frozen executable), packaged defaults, version file, and asset root |
| `app.version` | Semantic `MAJOR.MINOR.PATCH` version |
| `config.packaged` | Shape and required fields of the packaged default config only |
| `assets.vosk.ru`, `assets.vosk.en` | Non-empty Vosk acoustic model `am/final.mdl` for each language |
| `assets.piper.ru`, `assets.piper.en` | Non-empty ONNX voice file and parseable Piper metadata with required model fields |
| `runtime.portaudio` | Compatible 64-bit library load and architecture without audio initialization/device access |
| `runtime.modules` | Safe imports plus presence-only checks for side-effectful audio/UI modules |
| `runtime.onnx_cpu` | ONNX Runtime's `CPUExecutionProvider` |

Ollama and Transformers chat backends are outside these package checks: the
self-test neither requires nor contacts them.

It writes a sanitized JSON report atomically and exits nonzero if a required
check fails. It does not load user configuration, start the assistant or tray,
query/open audio devices, make network requests, contact Ollama, download assets,
or create an ONNX inference session. Runtime modules without startup side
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
      starts. Confirm no Ollama service, Ollama executable, or chat model was
      installed by J.A.R.V.I.S.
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
- [ ] Keep Ollama absent or stopped during the local voice checks. Confirm
      speech recognition and Piper do not require Ollama. Chat replies to
      general questions are not an offline packaging test: chat inference
      still requires separately installed Ollama and a separately downloaded
      model (by default `qwen3:0.6b`) until native inference is complete. The
      existing Transformers fallback is retained, but the installer does not
      bundle its model either.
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
      `/usr/bin/jarvis` and the J.A.R.V.I.S. desktop entry are present, and that
      installing the package does not install Ollama or a chat model.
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
- [ ] Keep Ollama absent or stopped during the local voice checks. Confirm
      recognition and Piper work without it. Chat inference still requires a
      separately installed Ollama service and separately downloaded model
      (default `qwen3:0.6b`) until native inference is complete. The retained
      Transformers fallback also needs its model separately; neither is part
      of the Debian package.
- [ ] Restore network access and, when a newer stable release is available,
      verify the startup update notice identifies it and opens the official
      GitHub release page. Dismiss the notice and confirm no automatic update
      installation occurs. If no newer release is available, record the check
      as blocked.
- [ ] Uninstall with `sudo apt remove jarvis`. Confirm `/opt/jarvis`,
      `/usr/bin/jarvis`, and the desktop entry are removed. Verify user config
      under `~/.config/JARVIS` and unrelated home-directory files remain intact.

## Asset reproducibility note

The installer build downloads Vosk model archives and Piper voice/model files
from upstream URLs that are mutable; those assets currently have no verified
hash manifest in the repository. Consequently, two builds from the same source
commit are not guaranteed to contain identical Vosk/Piper bytes. Do not infer
or report an upstream asset hash from an installer hash. Each workflow run
records and verifies the SHA-256 of the exact installer artifact it produced;
that verifies the artifact bytes for that run, not the long-term identity of
its upstream assets.
