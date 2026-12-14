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

The table tracks the original plan against the current Stage H5.3.4 validation closure, not only the initial Stage A audit.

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
| N | Full tests and reproducible benchmarks | H5.2 strict-asset Debug/Release CTest each passed 15/15; H5.3.4 asset-off Debug/Release each passed 14 with one expected tokenizer-assets skip; selected H5.3.4 ASan/UBSan CTest passed 12 native suites with one expected skip and both Python CTest entries excluded; repository Python tests passed 137/137. Synthetic/microbenchmark results are not production-model performance evidence; no official-checkpoint inference or production app text run was performed. |
| O | Final implementation docs | Runtime, tokenizer/template, model/API, memory, build, numerical-validation, application-integration, artifact trust, and readiness limitations are documented; this audit now reflects H1–H5.3.4. |

## Important sequencing decision

The application still uses the established Python Ollama/Transformers route by default. H1–H5 add experimental native full-model token-ID APIs, greedy generation, KV caches, a pinned-profile tokenizer/template boundary, and incremental UTF-8 text streaming; H5.1/H5.2 add validation, a separately pinned checkpoint-intake contract, and audit documentation without enabling Native text. The Native application adapter deliberately does not route `reply(messages, language)` through those APIs. `text_generation_ready` remains false until every tokenizer file has independently established immutable-revision provenance, the separately pinned official checkpoint has canonical per-file identity and supported real-weight validation, and end-to-end production gates pass. A structurally loaded or synthetic model is not official-checkpoint validation. Explicit Native selection reports failures and never falls back to Python; no synthetic fixture is exposed as an application answer.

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

H5 adds C ABI calls and Python bridge bindings for the pinned-profile tokenizer, chat-template rendering, encode/decode, and incremental decoded-text generation. The text stream buffers incomplete UTF-8 across token boundaries and uses replacement semantics for malformed sequences. Prompt/tokenizer inputs are not silently truncated and no alternate tokenizer/template is substituted. These experimental bridge APIs do not enable application text: `NativeBackendAdapter.text_generation_ready` remains false until local tokenizer provenance is independently established for every required file and an authorized official checkpoint is independently verified. H5-era prose associated the checkpoint target with `c1899de289a04d12100db370d81485cdf75e47ca`; the H5.1 audit below clarifies that the repository directly pins this revision for tokenizer files but does not establish it as a separate weight revision. No checkpoint was present or validated; synthetic checkpoints and local tokenizer fixtures are test-only.

The latest recorded H5 validation passed Debug CTest **14/14**, the full Python suite **130/130**, and the targeted Native bridge suite **12/12**. Selected Ruff correctness/format checks, Python compile checks, Markdown-link/whitespace checks, and `git diff --check` also passed. The local tokenizer files pass recorded size/SHA checks and independent ID/prompt-byte golden tests, but this is not independent immutable-revision provenance. No official weights, H5 Release/sanitizer run, or production Desktop/Web Native text request was tested. See [`BUILD.md`](../BUILD.md), [`INFERENCE.md`](../INFERENCE.md), and [`APPLICATION_INTEGRATION.md`](../APPLICATION_INTEGRATION.md) for detailed scope and gates.

## Stage H5.1 validation closure and artifact-trust audit — 2026-12-11

H5.1 made no runtime-default, model-loading, or application-routing change. Strict-asset Debug and Release builds completed with GCC 12.2.0/CMake 4.5.1 on Linux; CTest passed **14/14** in each configuration, with **0 skips and 0 failures**. ASan/UBSan Debug CTest passed **13/13 selected native C/C++ suites**, **0 skips and 0 failures**; `jarvis_python_bridge_tests` was deliberately excluded and is not sanitizer coverage. The repository Python suite passed **131/131** and the backend-orchestration module **13/13**. Exact commands and scope are in [`BUILD.md`](../BUILD.md).

The tokenizer evidence is deliberately split into four properties:

1. **Local integrity — established against the repository manifest.** Offline verification matched the recorded sizes/SHA-256 for `tokenizer.json`, `tokenizer_config.json`, `vocab.json`, and `merges.txt` under `/tmp/arena-coding-uploads`.
2. **Pinned-profile compatibility — exercised.** Strict-asset native tests passed loader structure/configuration and cross-file consistency checks.
3. **Independent reference correctness — exercised.** Token IDs/decoding and full rendered prompt bytes matched checked-in fixtures from the separate Transformers 4.52.4 slow tokenizer and Jinja reference path.
4. **Immutable-upstream provenance — not established.** The local manifest is not independent origin evidence; recorded resolver ETags correspond to Git blob IDs for three files, while `tokenizer.json` lacks a separate ETag. The exact all-file upstream identity evidence described in [`TOKENIZER_IMPLEMENTATION.md`](../TOKENIZER_IMPLEMENTATION.md) remains required, so `tokenizer_assets_provenance_verified=false`.

Checkpoint audit (H5.2): application `config.json` names `Qwen/Qwen3-0.6B`, points to `qwen3_checkpoint_artifacts.json`, and still leaves `native_model_path` empty. The lock records an independent checkpoint-specific pin at `c1899de289a04d12100db370d81485cdf75e47ca` and the expected single `model.safetensors` size/SHA-256; this is not inferred from the tokenizer pin. The expected digest is task-supplied and has not been independently checked against the canonical tree. The official checkpoint directory is absent. The new offline verifier checks local file set/size/hash and Qwen3 config identity; the optional native validator checks structural compatibility using `Qwen3Checkpoint::open`. Neither tool establishes provenance, materializes weights, infers, or changes the hard-false official trust flag. The generic runtime also accepts indexed shards for other model paths, but the official intake contract rejects shards/indexes because the requested snapshot is a single weight file. See [`QWEN3_MODEL.md`](../QWEN3_MODEL.md) for acquisition instructions and remaining evidence gates.

Readiness review: the native capability/status surfaces return both tokenizer-provenance and official-checkpoint trust flags as hard false. The adapter requires both flags, along with its runtime/model/API prerequisites, to report Native text readiness; false or missing values fail closed. File presence, hash-at-load, local shape validation, and synthetic inference do not establish either flag. No positive trust result is persisted; a newly created runtime starts false. A stale checkpoint-load error may persist until successful retry, conservatively affecting status; it cannot grant trust. C ABI, bridge, and orchestration tests now assert each trust gate independently, after synthetic loads/tokenizer loading, and on a fresh runtime. Production Native text readiness remains disabled.

No exact H4 CTest/sanitizer baseline appears in the tracked validation records or current Git history. The H3 baseline was not used as a proxy; no H4 comparison is claimed. No official checkpoint inference, H6 work, Python-default change, Desktop/Web Native text integration, or synthetic-to-production promotion occurred.

## Stage H5.2 execution record — 2026-12-11

The current root config points to `neural_runtime/qwen3_checkpoint_artifacts.json`; the lock records the exact repository/revision, single-file layout, expected `model.safetensors` size/SHA-256, and false provenance/validation fields. The empty `native_model_path`, Python default, and application routing are unchanged. Added an offline Python intake verifier and an optional native structural validator; neither writes trust state or can report official validation true. Exact trusted-host acquisition commands and post-acquisition steps are in [`QWEN3_MODEL.md`](../QWEN3_MODEL.md).

All four local tokenizer files were measured for size, SHA-256, and Git blob identity using `git hash-object` and the Git blob object formula. The three supplied mirror IDs agree with local Git blob IDs, but mirror assertions are corroboration only. No local blob ID could be compared to the canonical Hugging Face commit tree under the configured network allowlist. The `tokenizer.json` local size/SHA match the supplied expected values but also remains unprovenance-verified. Thus `tokenizer_assets_provenance_verified=false` remains mandatory for all four files.

The expected checkpoint directory and both files are absent. The task-supplied weight size/digest have not been independently confirmed against upstream evidence; config identity, native compatibility, materialization, and real inference therefore remain unvalidated. The official intake contract rejects shards/indexes and expects exactly the two named files. The independent tokenizer and checkpoint trust flags remain false, and Native production text remains disabled.

Validation: strict-asset Debug and Release CTest **15/15 each**; selected ASan/UBSan CTest **13/13 native suites**, excluding both Python CTest entries; repository Python suite **137/137**; native bridge suite **13/13**; six new checkpoint-intake tests included in the repository and CTest runs. The native intake executable compiled in all three build configurations. No canonical upstream artifact comparison or successful real-model load was possible, so the stage outcome is partial/blocked on external evidence rather than a provenance or inference pass.

## Stage H5.3.4 offline native-runtime readiness review — 2026-12-11

H5.3.4 adds an independent checked-in NumPy oracle for all 28 logits of a two-layer F32 synthetic Qwen3 forward pass and consumes it in `jarvis_qwen3_model_tests`. The development generator is standalone from the C++ bridge/reference implementation, synthesizes only deterministic test weights, pins NumPy 2.2.6, and records its assumptions and tolerance. The native test checks the full provenance/config/input/dtype/tolerance metadata and every output value. The CMake test links its own private JSON-parser source so the golden can be read portably without relying on shared-library private-symbol exports. Fixture regeneration is byte-stable in the recorded environment (SHA-256 `9fa129557efef4a742f91902dcf87f0f0349aa54c192107e99eafb1995e0e5b4`). This does not replace the pinned operation-level Transformers fixture and does not establish checkpoint compatibility.

The offline Debug/Release builds each passed all 14 runnable CTest entries; the 15th, the asset-backed tokenizer integration, was skipped because its local files were absent. The selected ASan/UBSan run passed 12 of 13 native entries with the same expected skip; the two Python CTest entries were excluded. The repository Python suite passed 137/137 and the direct native bridge suite passed 12 tests with one missing-asset skip. GCC `-fanalyzer` compiled 11 selected native sources without diagnostics. Detailed commands, configs, and results are in [`../BUILD.md`](../BUILD.md).

Compatibility remains a code-level, synthetic result only. The parser's accepted profile, supported Safetensors dtypes, mapping restrictions, and absent implementation paths are described in [`../QWEN3_MODEL.md`](../QWEN3_MODEL.md). The actual official checkpoint and tokenizer directories are absent, and no upstream evidence or real bytes were acquired. Thus no official config/tensor mapping, dtype, materialization, numerical compatibility, or tokenizer/model integration was exercised. A fresh native runtime reports `model_loaded=false` and hard-false trust capabilities; a fresh application `NativeBackendAdapter` reports `model_state=unconfigured` and `text_generation_ready=false`. Root `config.json` still has an empty `native_model_path`; app selection, defaults, and fallback behavior were unchanged.

The [`../MEMORY.md`](../MEMORY.md) update gives conditional byte arithmetic from the repository's prompt-shaped config fixture, including BF16/F32 payload scenarios, F32 K/V growth, dense quadratic attention scores, and full-sequence F32 logits. It explicitly does not promote that test profile to the official model config or treat these quantities as measured RSS. The loader keeps the mmap source alive while materializing separate tensor storage, while the runtime's shared memory counters exclude the source mapping and ordinary metadata. No official model was loaded, no high-water RSS or production throughput was measured, and the configured context maximum is not evidence that that context is feasible on a given host.

Outcome: the native code and regression tests are ready for repeatable **offline synthetic validation** on the tested Linux/GCC environment. Production Qwen3-0.6B compatibility/readiness remains blocked by absent, independently authenticated artifacts and unmeasured real-model behavior/resources. No trust gate or `native_model_path` was changed.

## Stage H5.3.4.1 independent final review — 2026-12-11

The review independently regenerated the fixture in a fresh Python 3.11 environment with exactly NumPy 2.2.6; temporary and checked-in outputs matched byte-for-byte at SHA-256 `9fa129557efef4a742f91902dcf87f0f0349aa54c192107e99eafb1995e0e5b4`. Invalid dimensions/token IDs/F32 bounds and the NumPy version gate were exercised, and synthetic output under `models/` was refused. Fresh Debug and Release CTest each reported 14 passed and one expected absent-tokenizer skip; selected ASan/UBSan reported 12 passed and the same skip with both Python CTest entries excluded. Repository Python tests passed 137/137; direct bridge tests ran 13 with one asset-dependent skip; 11 selected native translation units passed GCC `-fanalyzer` without diagnostics. The maximum synthetic full-logit absolute difference was `7.45058e-09` (bound ratio `0.000333123`).

The memory follow-up now distinguishes steady-state tensor sizes from live allocation overlap: scores/probabilities use one in-place buffer that overlaps attention output; layer score storage is released before the next layer; extending a populated KV cache holds old and replacement cache tensors simultaneously until commit. These are code-level conditional calculations, not RSS measurements. Both official trust flags/readiness remain false, the configured native path remains empty, and no official artifact or real-model behavior was tested. Full environment and per-check details are recorded in [`../BUILD.md`](../BUILD.md).
