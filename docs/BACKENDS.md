# Application Backend Architecture

## Scope and current readiness

`brain.JarvisBrain` is the application orchestrator shared by the desktop and web processes. It selects one backend, forwards text requests, exposes a sanitized readiness snapshot, and owns backend shutdown. The common contract and error/status types are in `ai_backends/contracts.py`; provider-specific work is kept in the adapters.

The Python backend remains the default. The Native backend is explicit and experimental. H5 adds a pinned tokenizer/template C ABI and a UTF-8-safe incremental text stream over the existing greedy token-ID generator. These are developer APIs only: Native application text remains disabled because local tokenizer provenance and the official `Qwen/Qwen3-0.6B` checkpoint at revision `c1899de289a04d12100db370d81485cdf75e47ca` have not been independently verified. Selecting Native never falls back to Python and never returns a fabricated model answer.

## Components

| Component | Responsibility |
| --- | --- |
| `brain.JarvisBrain` | Single source of selection; keeps the `reply(messages, language)` interface and adds optional conversation identity, status, and Native-only token-ID forwarding. |
| `PythonBackendAdapter` | Preserves Ollama `/api/chat` and Transformers `generate()` behavior, including the legacy `auto` preference (Ollama first, then Transformers). Transformers inference stays serialized by its existing model lock. |
| `NativeBackendAdapter` | Wraps `neural_runtime.bridge.ExperimentalNativeRuntime`; does not reimplement ABI calls or tensor/model logic. It checks the runtime ABI and inference API versions through the bridge, consumes its capabilities/status, owns one model/runtime and independent conversation sessions, and maps native exceptions into application errors. |
| Desktop | Uses the shared `JarvisBrain`; config remains the selection source. The tray displays selected identity/readiness. Skills continue to run through the existing local-skill path. |
| Web | Uses the same `JarvisBrain` and `config.json`; `/api/health` reports selected backend, provider, capabilities, readiness, and safe error category. `/api/chat` reports `executor` separately so local skills are not attributed to the AI backend. |

## Configuration and selection

The default `config.json` value remains `"backend": "auto"`; it selects the legacy **Python** backend and preserves Ollama-then-Transformers fallback. Existing `"ollama"` and `"transformers"` values remain supported. For explicit Python selection, use `"backend": "python"` and `"python_provider": "auto" | "ollama" | "transformers"`.

Native is opt-in:

```json
{
  "backend": "native",
  "native_library": "",
  "native_model_path": "",
  "native_model_id": "Qwen/Qwen3-0.6B",
  "native_memory_limit_bytes": 0
}
```

`native_library` may name a locally built shared library; when empty, the existing bridge uses `JARVIS_NATIVE_LIBRARY` or the platform library search. `native_model_path`, when configured, must be an absolute local directory. Neither field triggers a build, download, or model substitution. The default model path is intentionally empty. Do not set it to a synthetic test fixture. Edit the app configuration and restart to select another backend; no separate desktop/web selectors can disagree.

Invalid backend values, malformed Native settings, missing libraries, and ABI mismatches are explicit failures. A Native selection is never rewritten to Python. The `auto` mode's provider fallback is the pre-existing Python behavior and only applies when Python/auto was selected.

## Readiness and capabilities

`BackendStatus` reports the selected identity separately from provider and readiness. It includes `available`, `initialized`, `model_state`, `model_ready`, `tokenizer_state`, `token_id_inference_ready`, `text_generation_ready`, capabilities, error category, and measured timings. The Web health endpoint serializes the same snapshot; Desktop logs it and shows its state in the tray. These surfaces do not expose native pointers or raw exception text to end users.

Native readiness distinguishes:

- `not_initialized`, `runtime_library_missing`, and `abi_incompatible`;
- `runtime_initialized` when library/ABI/runtime setup succeeds;
- `model_configuration_unavailable` when no path or `config.json` is available;
- `checkpoint_missing` when the path or expected weights/shards are absent;
- `checkpoint_invalid` for malformed config/index or native load validation failures;
- `tokenizer_unavailable` when the required pinned tokenizer API or its local assets are unavailable;
- `model_partially_initialized` / `structurally_loaded_unverified` for a model loaded only through the explicit token-ID API but not verified as production;
- `inference_unavailable` or `token_id_only_unverified` for token-ID capability/readiness.

The app never reports Native `model_ready` or `text_generation_ready` from structural shape validation alone. H5 reports `tokenizer_integration=true`, `text_generation_api=true`, `text_generation=false`, `tokenizer_assets_provenance_verified=false`, and `official_qwen3_0_6b_checkpoint_validated=false`. The Native adapter's readiness gate requires independent tokenizer provenance as well as official-checkpoint validation. Tokenizer handles must be explicitly loaded from local files; their hashes and structure are checked, but independent immutable-revision provenance remains outstanding for the supplied assets. A configured model's files may be inspected for presence, but normal text requests do not load weights. Only explicit Native token-ID methods load a configured local model; the experimental bridge's text API is not used as a chat fallback or by either UI. The only production-verified text backend state today is the existing Python provider when it initializes successfully.

## Request routing and conversation state

The existing Python text contract still accepts a list of role/content messages and returns a string. Desktop local skills run before the AI call; Web local skills do likewise. Skill responses identify `executor: local_skill`, not Native or Python. Chat failure returns an error category and does not insert an error string into committed conversation history.

Desktop owns one conversation ID per assistant instance and closes it on language reset/shutdown. Web clients send a per-tab conversation ID and notify `/api/conversation/close` on page exit. The Native application chat method still refuses text because neither immutable tokenizer provenance nor the official checkpoint has been verified; it does not invoke the experimental bridge text API. For explicit token-ID callers, `NativeBackendAdapter` maintains one session per conversation ID and exposes `stream_token_ids(request_id, ...)`; each session is tied to the current model generation, and reset/close/backend switching releases its cache and cancels matching streams. H4 serializes operations on a session and generation handle; independent sessions are tested concurrently. `cancel_request(request_id)` targets only one active token-ID stream. Backend switching closes the old adapter and invalidates its sessions/requests. The bridge-only H5 text stream remains separate from app request routing.

The Web application continues to send full conversation messages from the client for the Python path. The Native session registry is not a server-side text-history store. Failed Native requests do not append a user/assistant turn to committed Desktop or Web history.

## Error handling

Application errors use `ErrorCategory` values for configuration invalid, backend/runtime unavailable, runtime-library missing, ABI mismatch, model configuration unavailable, model missing, checkpoint invalid, model not ready, tokenizer missing, inference unavailable/failure, invalid input, context overflow, session failure, request cancellation, resource exhaustion, and internal error. Each error has localized safe user text and a separate diagnostic detail for local logs. Successful Web chat responses distinguish `executor`, selected backend identity, and actual Python provider; error responses and Desktop logs identify backend identity and the resolved provider when one was initialized, without claiming a failed request produced a reply. HTTP clients receive only safe text/category, not stack traces, raw pointers, or native implementation strings. The existing Desktop Python fallback phrase remains unchanged; Native errors are spoken/displayed as explicit unavailability diagnostics, not as model answers.

## Observability and performance

`BackendStatus.timings_ms` reports latest observed durations (`*_last` keys) for initialization, model load, session creation, token forward, greedy generation, token-ID stream lifetime, and request routing. Native `BackendStatus.runtime_diagnostics` carries the live C runtime status, including current/peak accounted tensor bytes, allocation failures, handle counts, active generations, and last error code. Forward/stream durations include the Python-to-C boundary plus native work; they are **not** pure bridge-overhead or model-throughput measurements. The Web status is queried periodically and performs no model load by itself.

## Packaging and production activation

PyInstaller includes the Python adapters/bridge code; the C++ shared library and model weights are not bundled. Native library deployment remains an explicit local configuration step. No official weights, tokenizer assets, or alternate checkpoint are acquired as part of H3.

Before Native text generation can be advertised as production-ready, a future reviewed change must independently verify all local tokenizer files against the immutable pinned revision; provide an authorized pinned official checkpoint and verified file hashes; pass real-checkpoint load/numerical/resource validation; define and validate template, decoding, stop behavior, and supported production API semantics; and prove end-to-end Desktop/Web text requests work without fallback. H5's experimental bridge is not that production path. Synthetic fixtures can only remain in isolated automated tests. Until every gate passes, Native text/chat readiness stays false.

## Validation coverage

`tests/test_backend_orchestration.py` covers selection, legacy Python provider routing, invalid configuration, missing library/ABI, missing/invalid checkpoint states, tokenizer gating, session isolation, switching, and the no-weight-load-on-text invariant. `tests/test_desktop_backend_integration.py` checks Desktop routing, preserved Python failure behavior, history transactionality, and conversation cleanup. `tests/test_webapp_backend_status.py` exercises health/chat/session HTTP routes, safe Native errors, actual provider attribution, and skill executor attribution. `neural_runtime/tests/python/test_jarvis_native_bridge.py` runs isolated token-ID model tests plus asset-gated pinned tokenizer/template and synthetic incremental text-generation integration; application readiness assertions remain false throughout. Synthetic files/checkpoints are never placed in app configuration or shipped in a release bundle.

Stage H3 validation record: the three targeted orchestration/Desktop/Web modules passed **22/22**, and the repository Python suite passed **128/128**. Native CTest passed **14/14** in both Debug and Release; ASan/UBSan passed **13/13 selected native suites**, excluding the Python bridge test. The four local tokenizer assets passed offline size/SHA-256 checks, so the asset-backed test ran instead of skipping. No official model weights or synthetic production assets were acquired.

Current H5 validation: the full repository Python suite passed **130/130**; Debug CTest passed **14/14**, including the asset-backed tokenizer/reference-golden test and synthetic native text-stream C API coverage. Ruff correctness checks and Python compile checks passed. This verifies behavior against the pinned hash manifest and independent slow-tokenizer/Jinja goldens but does **not** independently verify immutable-revision provenance for every supplied tokenizer file. No official model weights, H5 Release/sanitizer run, or production Desktop/Web text run was performed. See [`../neural_runtime/BUILD.md`](../neural_runtime/BUILD.md) for commands and scope.
