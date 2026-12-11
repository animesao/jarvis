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
| F | Qwen3 tokenizer and chat template | Not started |
| G | Qwen3 Transformer operations | Not started |
| H | Real CPU inference with an official checkpoint | Not started; no official model available in the workspace |
| I | AVX2/FMA kernels and comparison | Initial contiguous F32 `matmul`/`linear` dispatch and scalar parity tests implemented; broader kernels and model-level comparison remain |
| J | KV cache, allocator integration, Q8 then Q4 | Not started |
| K | Streaming, cancellation, full C ABI | Not started |
| L | Native provider integration; remove legacy inference routes | Not started; deferred until the native engine can generate tokens |
| M | Optional custom CUDA kernels | Not started |
| N | Full tests and reproducible benchmarks | Five native test suites and an optional synthetic matrix-kernel microbenchmark exist; no real-model integration or inference benchmark |
| O | Final implementation docs | Foundation and status docs updated; final inference docs/results remain pending |

## Important sequencing decision

The current Python app still contains its legacy Ollama/Transformers code. It has **not** been switched to the new library in this milestone: doing so would either break chat or produce a fake response because the native library does not load a model or generate tokens yet. Stage L must remove those paths after a real native model pipeline exists, with explicit missing-model errors and no fallback to another inference engine. This is an acknowledged incomplete requirement, not a claim of compliance.
