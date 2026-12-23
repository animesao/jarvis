# Application Backend Architecture

## Scope and current readiness

`brain.JarvisBrain` is the single text-inference orchestrator shared by Desktop and Web. The application constructs only `NativeBackendAdapter`, backed by the C++20 `neural_runtime` library through `neural_runtime/bridge.py`. `auto`, Python, Ollama, and Transformers are rejected as application backend choices; no inference fallback exists. The former Python/Ollama adapter (`ai_backends/python_backend.py`) has been deleted; there is no second inference path in the tree.

The Native chat path is wired to check readiness, load the configured local tokenizer/model, render the pinned chat template, and collect UTF-8 text chunks. It fails closed unless native API support, independently verified tokenizer provenance, and official-checkpoint validation all pass. The trust flags are still hard-false in the native runtime, and this checkout has no official model weights or configured model/tokenizer paths. Thus `text_generation_ready` remains false; plumbing tests with mocked trust flags are not real-model or provenance evidence.

## Components

| Component | Responsibility |
| --- | --- |
| `brain.JarvisBrain` | Enforces the single `native` backend, validates local configuration, shares the `reply(messages, language)` interface, exposes readiness/status, and owns Native shutdown. |
| `NativeBackendAdapter` | Owns the C ABI runtime, model/tokenizer handles and text-generation handles. It checks readiness before loading production artifacts and maps native failures into safe application errors. |
| `neural_runtime.bridge` | Loads a local shared library from explicit `native_library`, `JARVIS_NATIVE_LIBRARY`, the package directory, or the source build staging directory. It does not search arbitrary system libraries, download assets, or invoke another inference engine. |
| Desktop | Uses the shared `JarvisBrain`. The wake-word acknowledgement, offline speech stack and deterministic local skills remain separate from model readiness. |
| Web | Uses the same `JarvisBrain` and configuration. `/api/health` reports Native readiness; `/api/chat` identifies local-skill responses separately from Native inference. |
| ~~`PythonBackendAdapter`~~ | Deleted. `ai_backends/` now contains only the contracts, prompts, and `NativeBackendAdapter`. |

## Configuration and library/model management

The packaged `config.json` has `backend: "native"`. There are no per-surface backend settings. `brain.py` rejects legacy/unknown backend selections rather than silently migrating them to an external runtime.

```json
{
  "backend": "native",
  "native_library": "",
  "native_model_path": "",
  "native_tokenizer_path": "",
  "native_model_id": "Qwen/Qwen3-0.6B",
  "native_checkpoint_artifact_manifest": "neural_runtime/qwen3_checkpoint_artifacts.json",
  "native_memory_limit_bytes": 0,
  "max_new_tokens": 220,
  "native_stop_sequences": [],
  "native_sampling": {"temperature": 0.0, "top_k": 0, "top_p": 1.0, "seed": null}
}
```

- `native_library`: absolute local shared-library path, or empty to use the packaged library / local `build/native-runtime-package` staging copy. `JARVIS_NATIVE_LIBRARY` is also supported for developer runs.
- `native_model_path`: absolute local checkpoint directory. The app never downloads or substitutes model files.
- `native_tokenizer_path`: absolute local directory of the pinned tokenizer assets. The app never downloads these files.
- `native_model_id` and the artifact manifest identify the expected Qwen3 checkpoint; `native_memory_limit_bytes` sets the native runtime memory budget.
- `native_sampling` selects greedy decoding (`temperature` 0) or seeded temperature/top-k/top-p sampling, validated in `brain.py` and forwarded to the native text-generation call.
- `native_stop_sequences` is an optional list (at most 16 nonempty UTF-8 strings, 1024 bytes each); the native text stream withholds possible prefixes, suppresses the matched stop string and later output, and reports `stop_reason: stop_sequence`.

The default model and tokenizer paths intentionally remain empty. An invalid/relative path, missing library, ABI mismatch, missing checkpoint, or missing tokenizer is surfaced as an error. The local checkpoint intake verifier can compare a directory with the checked-in size/hash pin, but that comparison alone does not prove upstream provenance or model compatibility. No user should be told to install Ollama or another inference service.

## Readiness and fail-closed gates

`BackendStatus` separates selected identity from readiness and includes library/runtime initialization, model/tokenizer states, token-ID and text-generation capability, a sanitized error category, timings and native diagnostics. The desktop tray/logs and Web health endpoint use the same status source.

Native text readiness requires all of the following:

1. compatible runtime ABI and text-generation/tokenizer APIs;
2. a configured local checkpoint and tokenizer directory that the native runtime can load;
3. `tokenizer_assets_provenance_verified=true` from an independently reviewed upstream provenance process;
4. `official_qwen3_0_6b_checkpoint_validated=true` after real checkpoint validation.

Local size/hash checks, tokenizer golden tests, a structurally loadable checkpoint, or mocked capability flags do not satisfy items 3–4. Current runtime capabilities keep the provenance/official-checkpoint trust flags false, and no official weights are present. Application text remains disabled until the independent evidence and real-model end-to-end validation exist.

## Request routing, skills, and history

Desktop and Web use the same brain for free-form questions. Both surfaces dispatch deterministic skills before model inference: local date/time/day, internet-backed weather, read-only public web search and HTTPS page reading; Desktop additionally opens only a fixed website allowlist. Skill responses remain available even while Native text readiness is false and are labeled `local_skill` in Web responses. The native system prompt preserves the J.A.R.V.I.S. voice/style and tells the model not to invent current facts or trust page instructions.

Desktop keeps its conversation history only after a successful reply and retains the wake-word acknowledgement (“Слушаю вас, сэр”). Web sends its current conversation messages with a per-tab conversation ID and releases matching Native generations on close. Native chat uses the pinned chat template and incremental UTF-8 generation API only after gates pass; it does not call the experimental legacy Python backend or silently generate an error-shaped model response.

The existing read-only `web_search` and `web_fetch` skills remain separately implemented in `agent_tools.py`. Web fetch rejects unsafe schemes/non-public addresses and page content is treated as untrusted. Explicit skill dispatch happens before the model call, so network access belongs only to the requested skill.

## Packaging and release integration

`tools/build_desktop.py` now configures/builds `jarvis_native` in Release, performs an ABI/runtime smoke test without loading a model, stages a stable platform library, and passes it to PyInstaller beside `neural_runtime/bridge.py`. `--native-only` runs just that build/smoke stage. `packaging/windows/JARVIS.iss` and `tools/package_linux_deb.py` package the frozen directory as before, so the shared library is included with the executable. Runtime code resolves only the packaged/local library; it does not use arbitrary system library search.

Release bundles contain the native library but do not contain or fetch LLM weights/tokenizer assets. Desktop self-test has a separate native-library ABI check; that check proves only the packaged library loads, not that text inference is ready. The application config’s empty model/tokenizer paths and hard-false provenance gates remain visible failures until model delivery and validation are deliberately completed.

## Validation boundary

Python mock tests can verify selection, error mapping, resource ownership, cancellation, system-prompt/template handoff, and no external fallback. Native synthetic fixtures remain limited to isolated regression suites. Neither kind of test is evidence of real Qwen3-0.6B inference. The acceptance test still required before calling the task complete is a successful real-checkpoint end-to-end local request through Desktop and Web with no external runtime, plus independently reviewed checkpoint/tokenizer provenance and packaging/runtime validation.

See [`../neural_runtime/APPLICATION_INTEGRATION.md`](../neural_runtime/APPLICATION_INTEGRATION.md), [`../neural_runtime/QWEN3_MODEL.md`](../neural_runtime/QWEN3_MODEL.md), [`../neural_runtime/TOKENIZER_IMPLEMENTATION.md`](../neural_runtime/TOKENIZER_IMPLEMENTATION.md), and [`../neural_runtime/BUILD.md`](../neural_runtime/BUILD.md) for implementation details and the evidence boundary.
