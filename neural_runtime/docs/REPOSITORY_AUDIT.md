# Stage A — Repository Audit

Audit date: 2026-12-11. Scope: all tracked application files, configuration, dependencies, entry points, and current repository state. The checkout initially contained only the Python application; there was no native code, CMake project, test suite, bundled model, or tokenizer data.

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

1. `config.json` is a flat legacy configuration: `backend: auto`, `model: qwen3:0.6b`, and `hf_model: HuggingFaceTB/SmolLM2-135M-Instruct`.
2. `brain.py`'s `auto` branch first makes HTTP requests to a local Ollama API, then imports PyTorch and Hugging Face Transformers and calls `from_pretrained()`. The latter may fetch weights from the network. Neither path is a native in-process implementation.
3. At the audit baseline, the README presented Qwen3 through Ollama while the fallback was SmolLM2, and the web subtitle said “SMOLLM2-135M”. The subtitle has been changed to the backend-neutral “RU/EN” in this milestone; `/api/health` still reflects the legacy backend selection. These labels did not describe one consistent engine/model configuration.
4. The `ollama` backend's `loaded` state means only that version/tags API calls succeeded and a matching tag was found; the Python app does not own its model memory or KV cache.
5. The Transformers path uses `generate()` and its tokenizer, so its core model execution and tokenization are delegated to prohibited third-party inference components.
6. Neither path streams text to the application. Ollama is requested with `stream: false`; Transformers uses a blocking `generate()` call. There is no generation cancellation, context cache management, or performance instrumentation.
7. `JarvisBrain.load()` returns immediately if `loading` is already true. A concurrent request can then continue with `_backend is None` and unset model/tokenizer fields. Web preloading plus concurrent HTTP requests makes this a real race to address during provider replacement.
8. The desktop worker synchronously handles a request. While it is blocked in LLM generation it cannot consume newly queued microphone chunks, so the assistant's stop-word path cannot cancel an in-progress generation.
9. Desktop and web do share the same `get_brain()` singleton in a process. That is a useful integration seam to preserve, but the replacement must define locking and cancellation semantics explicitly.

## Integration points to preserve

- `JarvisBrain.reply(messages, language)` is the current application boundary. Keep the message shape `[{"role": ..., "content": ...}]` while replacing the implementation with a native provider.
- Keep `get_brain()` shared across web and desktop.
- Keep skills before LLM dispatch, voice/STT/TTS/tray behavior, UI language selection, and clear errors when the model is missing.
- Make model loading lazy and persistent for the process; do not reload weights per user message.
- Avoid changing voice assets or the Python audio stack as part of the inference rewrite.

## Initial code checks

- Python syntax compilation passed: `python3 -m compileall -q brain.py desktop webapp setup_assets.py`.
- No Python unit/integration tests existed in the baseline.
- No CMake project or C++ tests existed in the baseline.
- No Qwen3 `config.json`, tokenizer files, Safetensors checkpoint, or model revision was present. Official architecture/tokenizer files and real checkpoint behavior therefore could not be validated during this audit.

## Plan and stage boundaries

| Stage | Goal | State after this change |
|---|---|---|
| A | Audit repository and record integration seams/risks | Complete |
| B | C++20/CMake foundation, resource ownership, C ABI | Initial foundation implemented; model lifecycle is not present |
| C | Tensor engine and numerical tests | F32/BF16 subset, scalar references, and initial conditional AVX2/FMA `matmul`/`linear` paths have parity tests; broader kernels remain |
| D | Safetensors/config loader and Qwen3 validation | Single-file and indexed-shard mmap readers, basic config parsing, and config-derived tensor-name/shape checks pass synthetic tests; official checkpoint verification remains |
| E | Qwen3 checkpoint weight materialization | F32/BF16 weights copy into aligned owned tensors under a shared memory budget; tied output-head alias is tested; real checkpoint not tested |
| F | Qwen3 tokenizer and chat template | Implemented for the pinned Qwen3-0.6B tokenizer revision; official asset/hash and independent reference ID/prompt-byte integration checks pass. No inference integration. |
| G | Qwen3 Transformer operations | Implemented: reusable native operations and one standalone decoder layer, checked against pinned HF reference fixtures using synthetic weights. No official checkpoint or full model inference. |
| H | Real CPU inference with an official checkpoint | Next; no official model available in the workspace, so compatibility/full-model validation remains pending |
| I | AVX2/FMA kernels and comparison | Initial contiguous F32 `matmul`/`linear` dispatch and scalar parity tests implemented; broader kernels and model-level comparison remain |
| J | KV cache, allocator integration, Q8 then Q4 | Not started |
| K | Streaming, cancellation, full C ABI | Not started |
| L | Native provider integration; remove legacy inference routes | Not started; deferred until the native engine can generate tokens |
| M | Optional custom CUDA kernels | Not started |
| N | Full tests and reproducible benchmarks | Eleven native CTest suites preserve the original five and Stage F tokenizer checks, and add Stage G tensor/reference/API/decoder tests; optional matrix/tokenizer microbenchmarks exist, but no Stage G model benchmark ran |
| O | Final implementation docs | Stage F tokenizer/template and Stage G Transformer/attention/numerical-validation, build, memory, architecture, and inference docs are present |

## Important sequencing decision

The current Python app still contains its legacy Ollama/Transformers code. It has **not** been switched to the new library: the native runtime still has no full inference-ready model, logits, or token-generation pipeline. Wiring the partial Stage G layer into chat would either break chat or produce an incomplete/fake response. Stage L must remove those paths only after a real native model pipeline exists, with explicit missing-model errors and no fallback to another inference engine. This remains an acknowledged incomplete requirement, not a claim of compliance.

## Stage F implementation update — 2026-12-11

Stage F is now implemented on top of the C++20 native foundation. The tokenizer is limited to `Qwen/Qwen3-0.6B` revision `c1899de289a04d12100db370d81485cdf75e47ca`. It validates all four tokenizer files by pinned size and SHA-256, parses the actual NFC + Split/ByteLevel + BPE graph, checks the full vocab and merge rank cross-file parity, and preserves the 26 added-token metadata records. Unicode 14.0 tables are generated and checked in; no third-party tokenizer/Unicode runtime is linked. The chat renderer matches the pinned template's text, thinking, and tool branches without interpreting Jinja.

Assets reside under ignored `models/qwen3/tokenizer/` and are not part of Git. `tools/download_qwen3_tokenizer.py` downloads only the fixed revision, validates checksums/sizes, and has standard-library-only unit coverage. The golden fixture records the official asset revision/hashes and was independently generated using the Transformers 4.52.4 **slow** `Qwen2Tokenizer` path for token IDs/decoding plus Transformers' Jinja renderer for full prompt strings. The tokenizer implementation is not involved in generating those expected values. Note that the provided resolver ETags were available for three of the four files; the supplied `tokenizer.json` is pinned locally by SHA-256 and cross-checked structurally/semantically against the other files.

The five original native test suites remain registered. At the Stage F milestone, the CMake test set had seven suites: the original five, `jarvis_tokenizer_tests`, and `jarvis_qwen3_tokenizer_integration_tests`. With `JARVIS_REQUIRE_QWEN3_TOKENIZER_ASSETS=ON`, Stage F's Release and Debug configurations both passed 7/7 against the actual local assets. The optional tokenizer benchmark also loads these actual files; its one-host raw observations and explicit no-comparison caveat are in `BENCHMARKS.md`. Stage G added four suites, bringing the current total to eleven.

The Stage F update above did not implement Stage G, load official model weights, expose a new C ABI, connect the tokenizer to Python/application code, generate text, or change `model_loaded` from `false`. The current Stage G status is recorded below; official checkpoint compatibility and inference benchmarks remain unverified.

## Stage G implementation update — 2026-12-11

Stage G adds native C++20 tensor operations and an independently callable single Qwen3 decoder layer using the existing Tensor Engine, validated `Qwen3Config`, and borrowed `Qwen3Weights`. A checked-in deterministic fixture records Transformers 4.52.4 at revision `51f94ea06d19a6308c61bbb4dc97c40aabd12bad`, PyTorch 2.6.0+cu124 on CPU, source-file hashes, and F32 absolute/relative tolerances of 2e-5. C++ compares operation intermediates and complete one-layer outputs for synthetic F32 and BF16 weights. The fixture is not an official checkpoint.

The Stage G tests are offline and preserve Stage F's tokenizer suites. No official Qwen3-0.6B weights/config, full 28-layer run, generation, KV cache, native application integration, or Stage G performance benchmark has been performed. C ABI v1 is unchanged and runtime status remains `model_loaded: false` **at that Stage G milestone**. See `TRANSFORMER.md`, `ATTENTION.md`, `NUMERICAL_VALIDATION.md`, `MEMORY.md`, and `INFERENCE.md` for implementation and Stage H follow-up.

## Stage H1/H2 implementation update — 2026-12-11

The H1/H2 implementation added configured full-model embedding-to-logits execution, transactional per-layer KV caches, greedy token-ID generation, and tiny synthetic numerical tests. H2 adds an additive inference API v1 over runtime C ABI v1: opaque validated model/session handles, load/unload/status/config/capability queries, independent caches/reset, caller-buffered token-ID logits, and stateless greedy token IDs. At the H1/H2 milestone the experimental standard-library Python bridge was not yet wired into `brain.py` or the desktop/web applications; the Stage H3 update below supersedes that application-integration status.

H2's C and Python end-to-end tests load separate tiny synthetic test checkpoints through the actual checkpoint/weights/model validator. `model_loaded` changes only after that load/materialization/validation succeeds, and returns false on unload/failure; the tests do not directly set the flag. This lifecycle result does not establish official-checkpoint compatibility. The official `Qwen/Qwen3-0.6B` checkpoint at the requested revision remains unavailable; no weight download/substitution, real 28-layer run, production memory/throughput measurement, or text decoding was performed. See `API.md`, `QWEN3_MODEL.md`, `INFERENCE.md`, `BUILD.md`, and `NUMERICAL_VALIDATION.md` for the H2 contract and limitations.

## Stage H3 application integration update — 2026-12-11

H3 adds shared `ai_backends` contracts/adapters and `JarvisBrain` selection used by Desktop and Web. The existing Python provider route remains the default, including legacy `auto` (Ollama then Transformers) and explicit provider aliases. The Python adapter now waits for an in-progress initialization instead of returning early; this addresses the baseline initialization race in code, but no simultaneous-request stress test or cancellation support is claimed. `backend: "native"` opts into `NativeBackendAdapter` over the H2 bridge; missing runtime/ABI/model conditions are surfaced as categorized errors, not routed to Python. Native text/chat remains unavailable because the bridge has no tokenizer/decode API and the pinned official checkpoint `Qwen/Qwen3-0.6B@c1899de289a04d12100db370d81485cdf75e47ca` is not available or verified. Token-ID methods are explicit developer APIs, use per-conversation H2 caches, and do not imply generated text. Tiny synthetic checkpoints remain test-only. H3 changes no native C++ code or C ABI. See [`../../docs/BACKENDS.md`](../../docs/BACKENDS.md) and [`../APPLICATION_INTEGRATION.md`](../APPLICATION_INTEGRATION.md).
