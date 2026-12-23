# Security policy

## Supported versions

Only the current `main` branch is supported. There is no published stable
release yet (see `docs/STATUS.md`): installers are blocked by the
`bootstrap-blocked` asset lock until provenance and licensing reviews are
recorded.

## Reporting a vulnerability

Please do **not** open a public issue for security reports.

Use GitHub's private vulnerability reporting for this repository
(**Security → Report a vulnerability**) or, if that is unavailable, open a
minimal public issue that says only "security report — please contact me
privately" without any details.

Include: affected component and version/commit, reproduction steps, and
impact. Reports are acknowledged and fixed before any public disclosure.

## Security model (what to assume)

- **Web UI is local-only by default.** `webapp/server.py` binds to
  `127.0.0.1` and has no authentication. Binding to a non-loopback host
  (`JARVIS_WEB_HOST=0.0.0.0`) is an explicit, warned-about opt-in for
  trusted networks only.
- **No inference fallback.** Free-form chat runs only through the local
  C++ `neural_runtime`; external providers are rejected in configuration.
  When readiness gates fail, chat fails closed instead of calling another
  service.
- **Web fetch is read-only and guarded.** `web_search`/`web_fetch` accept
  only public HTTPS targets; page content is treated as untrusted data and
  never as instructions.
- **Assets are pinned and fail-closed.** `assets.lock.json` stays
  `bootstrap-blocked` until hash/size pins and redistribution reviews are
  independently recorded. `setup_assets.py` refuses to download in that
  state. Model/tokenizer paths are local and absolute; the app never
  downloads weights.
- **No secrets in the repo.** Runtime paths live in the user config
  (`~/.config/JARVIS/config.json` on Linux), not in `config.json`.

## Out of scope

- Compromised local machine, malicious local user, or network attackers on
  a deliberately exposed non-loopback Web UI.
- Quality of third-party models/voices (Vosk, Piper, Qwen3) themselves;
  report upstream model issues to their maintainers.
