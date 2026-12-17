# Changelog

Release notes published on GitHub are extracted from the matching version section below.

## [0.1.0]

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
