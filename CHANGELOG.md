# Changelog

Release notes published on GitHub are extracted from the matching version section below.

## [Unreleased]

### Added
- Read-only Git tools (`desktop/git_tools.py`: status/log/branch
  allowlist), local reminders and timers (`desktop/reminders.py`,
  spoken on fire), weather by city, a `repeat` intent, a spoken
  greeting on mic start, and browser voice input (`SpeechRecognition`)
  in the web UI. Intent model retrained: 1,524 examples, 57 intents,
  held-out accuracy 0.8833.
- Jarvis robot-voice profile (`config.json`: `voice.profile`/`auto_speak`):
  low pitch and measured pace on espeak/`say`/SAPI, British voice when
  available; desktop assistant speaks every answer, and the web UI speaks
  replies via browser `speechSynthesis` behind a toggle.
- Voice generation fallback chain (`desktop/tts.py`): Piper (preferred)
  → espeak-ng/espeak → macOS `say` → Windows SAPI, with `speak_text`
  ("озвучь …") and `voice_status` intents. No asset downloads needed;
  text mode remains the fail-closed fallback. Intent model retrained:
  1,436 examples, 51 intents, held-out accuracy 0.885.
- Coding-agent tools (`desktop/code_tools.py`): sandboxed file
  read/search/write/patch and allowlisted `python -m unittest` runs
  confined to the project root, wired to six new intent commands
  (`run_tests`, `show_file`, `search_code`, `list_files`, `create_file`,
  `patch_file`). Intent model retrained: 1,395 examples, 49 intents,
  held-out accuracy 0.8961. Offline knowledge base expanded to 143
  facts, including programming topics (errors, tests, Git, Python
  tooling).
- Open-project documentation: `CONTRIBUTING.md`, `SECURITY.md`,
  `docs/STATUS.md` (single source of truth for what works and what is
  blocked), issue/PR templates, and `.editorconfig`.
- Native text-generation sampling (temperature/top-k/top-p/seed) through
  the additive C ABI extension and the Python bridge; the application
  default remains deterministic greedy decoding and all readiness gates
  are unchanged.

### Added
- macOS release builds (arm64/x86-64): `tools/build_desktop.py` now freezes a
  `JARVIS.app` bundle on macOS, `tools/package_macos_app.py` packs it as a
  zip with a SHA-256 sidecar, and the Release workflow builds, smoke-tests,
  and publishes it alongside the Windows `.exe` and Linux `.deb`. macOS also
  joins the regular CI matrix (Python tests and native C++ build/ctest).
  The macOS app is unsigned and not notarized.

### Added
- Local intent model (`assistant_model/`): TF-IDF centroid classifier
  trained on 1,241 hand-written RU/EN utterances across 39 intents
  (held-out accuracy 0.8933), shipped as `assistant_model/model.json`
  and wired into `desktop/skills.py`. Handles short commands offline
  (math, percentages, unit conversions, jokes, coin flips, …) without
  touching the neural_runtime readiness gates.

### Added
- Reasoning layer: compound requests are decomposed into verified
  atomic steps (`assistant_model/reasoning.py`), a 78-fact offline
  knowledge base (`assistant_model/knowledge.py`), and an online
  fallback limited to short factual questions. Works fully offline
  otherwise; no new dependencies, no GPU or cloud.

### Changed
- Web UI binds to `127.0.0.1` by default; non-loopback binding requires
  an explicit `JARVIS_WEB_HOST` or second positional argument and prints
  a warning. Security headers are sent on all responses.
- Removed the legacy `ai_backends/python_backend.py` (Ollama/Transformers
  adapter). There is no second inference path in the tree.

### Fixed
- Web server argument parsing no longer mistakes a test runner's flags
  for a bind host.

## [0.1.0]

> Not yet published. The installer code below exists, but the release is
> blocked by the `bootstrap-blocked` asset lock (see
> `docs/ASSET_PROVENANCE.md` and `docs/STATUS.md`); no installer or
> GitHub release for 0.1.0 has been built from this checkout.

### Added
- GitHub Actions checks for Python tests and the native C++20 build on Linux and Windows, including the pinned Qwen3 tokenizer integration tests.
- Installable Windows x64 setup executable and Ubuntu 22.04+ x86-64 Debian package, with SHA-256 checksum files.
- A background startup check for the latest stable GitHub release. When a newer version is available, J.A.R.V.I.S. displays a centered full-screen notice with release-page and dismiss controls.
- Bundled Vosk speech-recognition models and Piper voices in desktop release builds; the Windows build also includes a PortAudio DLL built from a checksum-pinned upstream source archive and its license.

### Release notes
- The Windows installer is `JARVIS-0.1.0-windows-x64-setup.exe`; install it per-user and use the Start menu shortcut.
- The Linux package is `JARVIS-0.1.0-linux-x64.deb`; install it with `sudo apt install ./JARVIS-0.1.0-linux-x64.deb` on Ubuntu 22.04 or a compatible x86-64 distribution.
- Free-form AI chat uses the native `neural_runtime` path but remains unavailable until separately managed local LLM weights and tokenizer pass the documented provenance/readiness gates. The installer does not bundle model weights or tokenizer assets and does not require Ollama.
- Update notices open the GitHub release page; updates are reviewed and installed by the user, not applied silently.
