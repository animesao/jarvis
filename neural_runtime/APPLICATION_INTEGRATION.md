# Application Integration Status

This document records the current Desktop/Web integration of `neural_runtime` and keeps three claims separate: packaged C++ library, local model/tokenizer intake, and real application text inference.

## Shared native-only backend

`brain.JarvisBrain` is the shared orchestrator for Desktop and Web. It validates the same `config.json`, constructs only `NativeBackendAdapter`, forwards `reply(messages, language)`, publishes `BackendStatus`, and closes Native resources. `backend` must be `native`; `python`, `ollama`, `transformers`, and `auto` are rejected. No inference fallback is present. The old provider implementation in `ai_backends/python_backend.py` is retained only for isolated legacy regression tests and is no longer imported by `brain.py`.

The app configuration separates three local inputs:

- `native_library`: empty means packaged library or the source build staging location; explicit `native_library`/`JARVIS_NATIVE_LIBRARY` is available to developers.
- `native_model_path`: absolute directory containing the configured local Qwen3 checkpoint.
- `native_tokenizer_path`: absolute directory containing the pinned local tokenizer assets.

There is no download-on-demand. Model and tokenizer paths remain empty in the checked-in config. Release builds compile and package `jarvis_native` beside the bridge; that package smoke test loads only the runtime/ABI and intentionally opens no model.

## Gated chat path

`NativeBackendAdapter.generate_reply()` now provides the application text path: it verifies readiness, loads the configured local tokenizer and model, prepends the shared J.A.R.V.I.S. system prompt, filters client-supplied system messages, renders the pinned Qwen3 chat template, streams UTF-8 text from the native API, and releases each generation handle. Optional `native_stop_sequences` are matched natively across decoded chunks, suppressed from output, and stop generation early. The path has bounded output, cancellation/close handling and no alternate backend. Desktop and Web call this same path for free-form messages; their deterministic skills run before AI inference and remain usable if the model is unavailable.

Readiness remains fail-closed. `text_generation_ready` requires a loaded model and tokenizer, native API capability, independently reviewed tokenizer provenance, and official Qwen3-0.6B checkpoint validation. The C ABI currently reports `text_generation_api=true` but `text_generation=false`, `tokenizer_assets_provenance_verified=false`, and `official_qwen3_0_6b_checkpoint_validated=false`. The checked-in app config has empty paths; no model/tokenizer files were found in this checkout. Consequently, the production gates cannot pass, and neither a successful real-model response nor an end-to-end inference result is claimed. Mock-generation tests verify wiring only.

The artifact lock names `Qwen/Qwen3-0.6B@c1899de289a04d12100db370d81485cdf75e47ca` and a supplied expected size/digest. That pin has not been independently confirmed against the canonical upstream tree. `tools/verify_qwen3_checkpoint.py` is an offline local-integrity preflight; a matching digest does not prove provenance or compatibility. Do not set trust flags or use synthetic fixtures as production inputs.

## Preserved application behavior

The shared J.A.R.V.I.S. prompt retains the short RU/EN spoken style. Desktop still acknowledges “Джарвис” with “Слушаю вас, сэр”; local quick skills remain separate from model readiness. Both clients dispatch local date/time/day, internet-backed weather, public read-only web search and HTTPS page reading; Desktop also has a fixed website allowlist. Web search/fetch behavior remains in `agent_tools.py`, including public-address and HTTPS restrictions. Web chat remains RU/EN and mobile-adaptive; Web health and Desktop status report Native readiness without claiming a local skill was an AI reply.

## Build and distribution

`tools/build_desktop.py` configures CMake 3.20+, builds `jarvis_native` in Release, smoke-tests its ABI/runtime without model weights, stages a platform-named library, and adds it beside `neural_runtime/bridge.py` in the PyInstaller bundle. `--native-only` runs the compile/smoke stage. Inno Setup copies the full frozen directory; the Linux `.deb` stages the same directory. Neither package fetches or includes LLM weights/tokenizer files. Desktop self-test now checks whether the packaged native shared library loads; this is only a library/ABI check, not inference readiness.

For source builds, run `python tools/build_desktop.py --native-only` and leave `native_library` empty to use `build/native-runtime-package/`, or set `JARVIS_NATIVE_LIBRARY`/`native_library` explicitly. The regular CMake unit/regression suite continues to use synthetic fixtures in isolated test directories.

## Validation boundary and remaining acceptance work

Historical H5/H5.1/H5.2 CTest, bridge and Python test results documented below apply to those earlier baselines; they do not establish current application production readiness. Current Python mock tests cover native-only selection, gate preservation, resource cleanup, cancellation and chat-template handoff. The current environment has `g++`, `c++` and `make` but no `cmake`, so no fresh C++ build or ABI smoke test was possible in this update.

Completion still requires: independently reviewed tokenizer provenance; official pinned checkpoint acquisition/integrity and real-weight/native validation; a successful end-to-end request using real weights through the shared Native path; verified model memory/runtime bounds; and Windows/Linux package validation proving the included library loads without an external inference runtime. Until all these are complete, free-form text generation remains unavailable by design.

## Historical H5 validation notes

H5 implemented the tokenizer/template C ABI and UTF-8 incremental text stream. H5.1/H5.2 runs reported strict-asset Debug/Release CTest, ASan/UBSan and Python suite passes, and local tokenizer hash/reference checks. Those assets/tests did not independently verify immutable upstream provenance; the canonical tree/digest comparison remained unresolved and no official checkpoint was loaded. The earlier records are retained as engineering history only, not as acceptance evidence for the current integration. See [`BUILD.md`](BUILD.md), [`TOKENIZER_IMPLEMENTATION.md`](TOKENIZER_IMPLEMENTATION.md), and [`QWEN3_MODEL.md`](QWEN3_MODEL.md) for detailed historical commands and boundaries.
