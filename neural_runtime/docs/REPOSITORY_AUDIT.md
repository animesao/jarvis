# Stage A — Repository Audit

Audit date: 2026-12-11. Scope: all tracked application files, configuration, dependencies, entry points, and repository state at the initial Stage A baseline. The checkout initially contained only the Python application; there was no native code, CMake project, test suite, bundled model, or tokenizer data. Later implementation status is recorded in the stage updates below.

## Existing layout and runtime flow

- `brain.py` owns a process-global `JarvisBrain` returned by `get_brain()`. The web server and desktop assistant both use this shared singleton.
- `desktop/run.py` loads `config.json`, starts a background model warm-up, and creates `JarvisAssistant`.
- `desktop/assistant.py` is the voice state machine. Vosk output is handled in its worker thread; local skills run first, then messages are sent to `JarvisBrain.reply()`.
- `desktop/skills.py` implements time/date/site-opening and weather lookup. Weather is an internet request, so the application as a whole is not strictly offline for every skill.
- `desktop/stt.py` wraps Vosk and wake/stop-word matching. `desktop/tts.py` invokes Piper as a separate speech-synthesis process; neither is an LLM inference engine.
- `webapp/server.py` runs a `ThreadingHTTPServer`, exposes `/api/health` and `/api/chat`, and uses the same brain singleton. The browser sends complete message history; the endpoint runs the last user message through a local skill before LLM reply.
- `setup_assets.py` downloads voice assets. It does not download an LLM checkpoint.
- `.gitignore` excludes voice assets; there was no `models/` convention or native build ignore rule.

## Current LLM behavior and discrepancies

1. `config.json` remains a flat configuration with `backend: auto` and `python_provider: auto` as defaults, `model: qwen3:0.6b`, and `hf_model: HuggingFaceTB/SmolLM2-135M-Instruct`; blank Native library/model-path fields are opt-in settings, not readiness evidence.
2. The default Python adapter's `auto` provider first makes HTTP requests to a local Ollama API, then imports PyTorch and Hugging Face Transformers and calls `from_pretrained()`. The latter may fetch weights from the network. Neither path is native in-process inference.
3. At the audit baseline, the README presented Qwen3 through Ollama while the fallback was SmolLM2, and the web subtitle said “SMOLLM2-135M”. The subtitle has since changed to the backend-neutral “RU/EN”; `/api/health` reports the selected backend. These labels did not describe one consistent engine/model configuration.
4. The Python Ollama backend's `loaded` state means only that version/tags API calls succeeded and a matching tag was found; the application does not own Ollama's model memory or KV cache.
5. The Transformers path uses `generate()` and its tokenizer, so its core model execution and tokenization are delegated to third-party components rather than the native runtime.
6. The legacy Python reply path does not stream text to the application: Ollama is requested with `stream: false`, and Transformers uses a blocking `generate()` call. H4/H5 add experimental Native token-ID/text streaming for explicit bridge callers, but not for application `reply()`.
7. At the audit baseline, `JarvisBrain.load()` returned immediately if `loading` was already true, allowing a concurrent request to observe unset backend/model fields. H3 changed the Python adapter to wait for initialization; the fix is covered by code-path tests, but no simultaneous-request stress test is claimed.
8. The legacy Python reply path remains blocking. While the desktop worker waits for Ollama or Transformers it cannot consume newly queued microphone chunks, so the assistant's stop-word path cannot cancel that request. Native token-ID streaming has request-scoped cancellation, but the application text path does not use it.
9. Desktop and web share `get_brain()` and the H3 backend orchestrator. Adapter/session ownership and error reporting are implemented; the Python provider behavior remains the default.

## Integration points to preserve

- `JarvisBrain.reply(messages, language)` remains the application boundary with message shape `[{"role": ..., "content": ...}]`. The Python route remains default; the Native adapter does not currently handle application text replies.
- Keep `get_brain()` shared across web and desktop.
- Preserve skills-before-LLM dispatch, voice/STT/TTS/tray behavior, UI language selection, and clear errors when a selected model is missing.
- Keep model loading lazy and persistent for the process; do not reload weights per user message.
- Keep the voice/audio inference path separate from the LLM runtime. Voice asset bootstrap now has explicit integrity/provenance gates documented in `../../docs/ASSET_PROVENANCE.md`.

## Initial code checks

- Python syntax compilation passed: `python3 -m compileall -q brain.py desktop webapp setup_assets.py`.
- No Python unit/integration tests existed in the baseline.
- No CMake project or C++ tests existed in the baseline.
- No Qwen3 `config.json`, tokenizer files, Safetensors checkpoint, or model revision was present. Official architecture/tokenizer files and real checkpoint behavior therefore could not be validated during this audit.

## Plan and stage boundaries

The table tracks the original plan against the current Stage H5 implementation, not only the initial Stage A audit.

| Stage | Goal | Current status |
|---|---|---|
| A | Audit repository and record integration seams/risks | Initial audit complete; this document now records subsequent stage updates and limitations. |
| B | C++20/CMake foundation, resource ownership, C ABI | Implemented, including runtime ABI v1 and runtime lifecycle. |
| C | Tensor engine and numerical tests | F32/BF16 tensor subset, scalar references, and conditional AVX2/FMA `matmul`/`linear` paths have parity tests; broader kernels remain out of scope. |
| D | Safetensors/config loader and Qwen3 validation | Single-file and indexed-shard mmap readers, config parsing, and config-derived tensor-name/shape checks pass synthetic tests; official checkpoint verification remains pending. |
| E | Qwen3 checkpoint weight materialization | F32/BF16 weights are materialized into aligned owned tensors under a shared memory budget; tied output-head alias is tested. No official checkpoint has been loaded. |
| F | Qwen3 tokenizer and chat template | Pinned-profile tokenizer/template implementation and independent ID/prompt-byte golden tests pass. Local files match the recorded size/hash pins, but independent provenance for every file—especially `tokenizer.json`—is not established. |
| G | Qwen3 Transformer operations | Reusable native operations and a standalone decoder layer pass pinned reference-fixture tests with synthetic weights; no official checkpoint has been validated. |
| H1/H2 | Full-model token-ID execution and versioned inference API | Experimental embedding-to-logits, cache, greedy token-ID generation, and C API model/session lifecycle are implemented and tested with tiny synthetic checkpoints only. Official-checkpoint compatibility and production inference remain unverified. |
| I | AVX2/FMA kernels and comparison | Initial contiguous F32 `matmul`/`linear` dispatch and scalar parity tests are implemented; broader kernels and model-level performance comparisons remain. |
| J | KV cache, allocator integration, Q8 then Q4 | Per-layer KV caches and shared tensor-memory accounting are implemented/tested. Q8/Q4 quantization is not implemented. |
| K | Streaming, cancellation, full C ABI | The runtime C ABI v1 and additive inference API v1 include token-ID streaming/cancellation; H5 adds experimental tokenizer/template and decoded UTF-8 text-stream calls. These APIs do not imply production text readiness. |
| L | Native provider integration; remove legacy inference routes | H3 integrates shared backend selection into Desktop/Web. Python remains the default; explicit Native selection exposes token-ID APIs but application `reply()` text stays disabled and never falls back. Legacy Ollama/Transformers behavior remains available through Python. |
| M | Optional custom CUDA kernels | Not started. |
| N | Full tests and reproducible benchmarks | Latest recorded H5 validation passed 14/14 native CTest suites, 130/130 Python tests, and 12/12 targeted bridge tests. Synthetic/microbenchmark results are not production-model performance evidence; no H5 Release/sanitizer or production inference run was performed. |
| O | Final implementation docs | Runtime, tokenizer/template, model/API, memory, build, numerical-validation, application-integration, and readiness limitations are documented; this audit now reflects H1–H5. |

## Important sequencing decision

The application still uses the established Python Ollama/Transformers route by default. H1–H5 add experimental native full-model token-ID APIs, greedy generation, KV caches, a pinned-profile tokenizer/template boundary, and incremental UTF-8 text streaming, but the Native application adapter deliberately does not route `reply(messages, language)` through them. `text_generation_ready` remains false until tokenizer provenance and an authorized official checkpoint are independently verified and end-to-end production gates pass. A structurally loaded or synthetic model is not official-checkpoint validation. Explicit Native selection reports failures and never falls back to Python; no synthetic fixture is exposed as an application answer.

## Stage F implementation update — 2026-12-11

Stage F is implemented on top of the C++20 native foundation. The tokenizer is limited to the `Qwen/Qwen3-0.6B` profile at revision `c1899de289a04d12100db370d81485cdf75e47ca`. It validates all four local tokenizer files against pinned sizes and SHA-256 values, parses the NFC + Split/ByteLevel + BPE graph, checks vocab/merge-rank cross-file parity, and preserves the 26 added-token metadata records. Unicode 14.0 tables are generated and checked in; no third-party tokenizer/Unicode runtime is linked. The chat renderer implements the pinned template's text, thinking, and tool branches without interpreting Jinja.

Assets reside under ignored `models/qwen3/tokenizer/` and are not part of Git. `tools/download_qwen3_tokenizer.py` targets only the fixed revision, validates the recorded checksums/sizes, and has standard-library-only unit coverage. The golden fixture records the intended asset revision/hashes and was independently generated using the Transformers 4.52.4 **slow** `Qwen2Tokenizer` path for token IDs/decoding plus Transformers' Jinja renderer for full prompt strings; the implementation under test did not generate those expected values. Resolver ETags were available for three files, while `tokenizer.json` is pinned locally and cross-checked structurally/semantically against the other files. Offline hash checks establish that local files match the local manifest, and the independent goldens validate behavior; neither establishes immutable-revision provenance for every supplied file, especially `tokenizer.json`. That provenance gate remains open.

The five original native test suites remain registered. At the Stage F milestone, the CMake test set had seven suites: the original five, `jarvis_tokenizer_tests`, and `jarvis_qwen3_tokenizer_integration_tests`. With `JARVIS_REQUIRE_QWEN3_TOKENIZER_ASSETS=ON`, Stage F's Release and Debug configurations both passed 7/7 against the local files. The optional tokenizer benchmark also loads these files; its one-host raw observations and explicit no-comparison caveat are in `BENCHMARKS.md`. Later stages added native suites; the current total and latest H5 test results are recorded in the table and Stage H5 update below.

At the Stage F milestone there was no full model, new inference C ABI, tokenizer bridge, or text generation, and `model_loaded` remained `false`. Subsequent H1–H5 updates below supersede that historical status. Official tokenizer provenance and checkpoint compatibility remain unverified.

## Stage G implementation update — 2026-12-11

Stage G adds native C++20 tensor operations and an independently callable single Qwen3 decoder layer using the existing Tensor Engine, validated `Qwen3Config`, and borrowed `Qwen3Weights`. A checked-in deterministic fixture records Transformers 4.52.4 at revision `51f94ea06d19a6308c61bbb4dc97c40aabd12bad`, PyTorch 2.6.0+cu124 on CPU, source-file hashes, and F32 absolute/relative tolerances of 2e-5. C++ compares operation intermediates and complete one-layer outputs for synthetic F32 and BF16 weights. The fixture is not an official checkpoint.

The Stage G tests are offline and preserve Stage F's tokenizer suites. No official Qwen3-0.6B weights/config, full 28-layer run, generation, KV cache, native application integration, or Stage G performance benchmark has been performed. C ABI v1 is unchanged and runtime status remains `model_loaded: false` **at that Stage G milestone**. See `TRANSFORMER.md`, `ATTENTION.md`, `NUMERICAL_VALIDATION.md`, `MEMORY.md`, and `INFERENCE.md` for implementation and Stage H follow-up.

## Stage H1/H2 implementation update — 2026-12-11

The H1/H2 implementation added configured full-model embedding-to-logits execution, transactional per-layer KV caches, greedy token-ID generation, and tiny synthetic numerical tests. H2 adds an additive inference API v1 over runtime C ABI v1: opaque validated model/session handles, load/unload/status/config/capability queries, independent caches/reset, caller-buffered token-ID logits, and stateless greedy token IDs. At the H1/H2 milestone the experimental standard-library Python bridge was not yet wired into `brain.py` or the desktop/web applications; the Stage H3 update below supersedes that application-integration status.

H2's C and Python end-to-end tests load separate tiny synthetic test checkpoints through the actual checkpoint/weights/model validator. `model_loaded` changes only after that load/materialization/validation succeeds, and returns false on unload/failure; the tests do not directly set the flag. This lifecycle result does not establish official-checkpoint compatibility. The official `Qwen/Qwen3-0.6B` checkpoint at the requested revision remains unavailable; no weight download/substitution, real 28-layer run, production memory/throughput measurement, or text decoding was performed. See `API.md`, `QWEN3_MODEL.md`, `INFERENCE.md`, `BUILD.md`, and `NUMERICAL_VALIDATION.md` for the H2 contract and limitations.

## Stage H3 application integration update — 2026-12-11

H3 adds shared `ai_backends` contracts/adapters and `JarvisBrain` selection used by Desktop and Web. The existing Python provider route remains the default, including legacy `auto` (Ollama then Transformers) and explicit provider aliases. The Python adapter waits for in-progress initialization instead of returning early; this addresses the baseline race in code, but no simultaneous-request stress test or Python-generation cancellation support is claimed. `backend: "native"` opts into `NativeBackendAdapter` over the inference bridge; missing runtime/ABI/model conditions are surfaced as categorized errors, never routed to Python. At H3, only explicit token-ID methods were exposed and did not imply generated application text. H4/H5 later add native token streaming and tokenizer/decode APIs, but the app `reply()` path remains disabled for Native. Tiny synthetic checkpoints remain test-only. See [`../../docs/BACKENDS.md`](../../docs/BACKENDS.md) and [`../APPLICATION_INTEGRATION.md`](../APPLICATION_INTEGRATION.md).

## Stage H4 implementation update — 2026-12-11

H4 adds incremental token-ID generation handles with polling, cooperative request-scoped cancellation, status/lifecycle reporting, bridge cleanup, and concurrency contracts. It also reports shared tensor-memory high-water/allocation-failure counters. Cancellation is cooperative and does not interrupt a native forward already in progress. Tests cover synthetic checkpoints and explicit Native developer APIs only; they do not verify official-model compatibility or production performance.

## Stage H5 implementation update — 2026-12-11

H5 adds C ABI calls and Python bridge bindings for the pinned-profile tokenizer, chat-template rendering, encode/decode, and incremental decoded-text generation. The text stream buffers incomplete UTF-8 across token boundaries and uses replacement semantics for malformed sequences. Prompt/tokenizer inputs are not silently truncated and no alternate tokenizer/template is substituted. These experimental bridge APIs do not enable application text: `NativeBackendAdapter.text_generation_ready` remains false until local tokenizer provenance is independently established for every required file and the authorized pinned official checkpoint is verified. The checkpoint `Qwen/Qwen3-0.6B@c1899de289a04d12100db370d81485cdf75e47ca` is not present or validated; synthetic checkpoints and local tokenizer fixtures are test-only.

The latest recorded H5 validation passed Debug CTest **14/14**, the full Python suite **130/130**, and the targeted Native bridge suite **12/12**. Selected Ruff correctness/format checks, Python compile checks, Markdown-link/whitespace checks, and `git diff --check` also passed. The local tokenizer files pass recorded size/SHA checks and independent ID/prompt-byte golden tests, but this is not independent immutable-revision provenance. No official weights, H5 Release/sanitizer run, or production Desktop/Web Native text request was tested. See [`BUILD.md`](../BUILD.md), [`INFERENCE.md`](../INFERENCE.md), and [`APPLICATION_INTEGRATION.md`](../APPLICATION_INTEGRATION.md) for detailed scope and gates.
