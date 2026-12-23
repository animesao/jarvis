# Native API

## Versioning and common contracts

The public C header is `include/jarvis/api/c_api.h`. It contains C-compatible fixed-width structs, enums, opaque pointers, and functions; no C++ exceptions cross the boundary. The runtime ABI and inference API are independently versioned. Check `jarvis_get_abi_version()` and `jarvis_get_inference_api_version()` before using inference entry points. Versioned option/output structs carry `struct_size` and `api_version` fields.

Strings are UTF-8. Returned strings use caller-owned buffers; `required_bytes` includes the NUL terminator. Passing a NULL or short buffer reports the required size and returns `JARVIS_STATUS_BUFFER_TOO_SMALL` without performing inference. `jarvis_get_capabilities` reports the implementation boundary and concurrency flags.

Status values include invalid argument, ABI mismatch, out of memory, internal error, buffer too small, model-not-ready, model-already-loaded, model-load-failed, out-of-range, inference-failed, expired handle, cancelled, operation-in-progress, tokenizer-load-failed, invalid UTF-8, context overflow, unknown token, and unsupported chat template. Exported functions translate failures to status codes and, when a runtime state remains available, a mutex-protected last-error string. Clear it with `jarvis_clear_last_error`.

C callers must pass valid readable/writable memory for every non-NULL pointer; no ABI can safely probe arbitrary caller addresses. Input/output arrays and separate out-parameters must not overlap unless explicitly documented. Dimensions, multiplication overflow, token ranges, structure sizes/versions, and output capacities are checked. Runtime destruction expires child operations; child handles remain safe to destroy and should be destroyed to release retained model/cache memory. A handle must not be destroyed concurrently with an operation using that same handle. Runtime destruction must not race with a runtime operation.

## Runtime and model lifecycle

`jarvis_runtime_create` accepts an optional accounted-memory budget (`memory_limit_bytes == 0` means unlimited). Runtime diagnostics include loaded-model state, current/peak accounted tensor bytes, allocation-failure count, open session/generation handle counts, active generation count, and last error code. The loaded flag is set only after config/checkpoint parsing, weight materialization, and full `Qwen3Model` validation succeed. One model may be loaded per runtime at a time.

```c
jarvis_runtime *runtime = NULL;
jarvis_runtime_options runtime_options = {
    sizeof(jarvis_runtime_options), JARVIS_RUNTIME_ABI_VERSION, 0
};
jarvis_model *model = NULL;
jarvis_model_options model_options = {
    sizeof(jarvis_model_options), JARVIS_INFERENCE_API_VERSION, 0, 0
};

jarvis_runtime_create(&runtime_options, &runtime);
jarvis_model_load(runtime, "/models/local-qwen3", &model_options, &model);
/* query config/status; create sessions; call token-ID APIs */
jarvis_model_destroy(model);
jarvis_runtime_destroy(runtime);
```

`jarvis_model_load` accepts a UTF-8 model directory with a supported `config.json` and either `model.safetensors` or the standard Safetensors index/shard set. It uses the existing checkpoint, weights, and model validators; it does not synthesize weights or expose a test-only loading path. Load success means the local config/tensor map passed the implemented checks. It does not establish official Qwen3-0.6B compatibility.

Model/runtime diagnostics explicitly report `tokenizer_assets_provenance_verified=false`, `text_generation_ready=false`, and `official_checkpoint_validated=false` for this implementation. The capability JSON reports token-ID streaming/cancellation separately from tokenizer integration, experimental text API availability, production text generation, and sampling.

### H5.1 trust flags and restart behavior

`tokenizer_assets_provenance_verified` and `official_qwen3_0_6b_checkpoint_validated` are separate, hard-false native capability constants. Local tokenizer hashes/config checks and reference goldens do not set the first; checkpoint shape/load success does not set the second. `tokenizer_ready` only reports that a tokenizer handle is loaded, and `model_loaded`/model state only reports local runtime validation. `NativeBackendAdapter.text_generation_ready` requires both independent flags in addition to the required API/runtime/model states; a missing or false field from an older/malformed capability response fails closed through Python's `dict.get(..., False)` behavior.

No positive trust result is written to disk or restored from a cache. Each new native runtime reports both flags false; the test suite checks the same invariant before and after synthetic model/tokenizer loads and after constructing a fresh runtime. Runtime initialization/load errors and stale checkpoint errors remain conservative; a prior checkpoint load error can continue to appear in adapter status until a successful retry clears it, but cannot grant trust or text readiness. This is an invariant review, not an independent provenance or official-checkpoint verification mechanism. See [`QWEN3_MODEL.md`](QWEN3_MODEL.md) for the checkpoint evidence still required.

## Sessions, logits, and synchronous generation

A session has a fixed batch size and independent per-layer F32 K/V cache. Create distinct handles for distinct conversations. Operations on one session are serialized by its lock; different sessions can execute concurrently, and the native tests exercise both independent-session overlap and same-session serialization. Destroying a model expires its sessions; reset and destroy remain safe.

`jarvis_session_forward` accepts `uint32_t` token IDs in flattened batch-major `[B,S]` order, where `B` is the session batch size. `token_count` must equal `B*S`, and `sequence_length` must be nonzero. Logits are caller-owned contiguous F32 `[B,S,V]`, also batch-major. `required_logit_elements` reports the exact number of float elements (not bytes). Validation/allocation failures and short buffers do not advance the session cache. Cache state commits only after full logits production succeeds.

`jarvis_model_generate_greedy` takes a nonempty prompt and returns newly generated `uint32_t` IDs. It uses deterministic greedy argmax with the lowest-ID tie break and optional EOS (the EOS token is included). It is stateless with respect to session handles. Provide capacity of at least `max_new_tokens` before inference; `generated_count` may be shorter after EOS. It is implemented through the same incremental generator and does not decode text.

## Pinned tokenizer, template, and incremental UTF-8 decoding

The additive tokenizer C API loads only the supported pinned Qwen3-0.6B tokenizer revision from a local asset directory. Loading verifies the four expected files against their pinned sizes and SHA-256 hashes and applies the tokenizer's structural/configuration checks; it does not download, substitute, truncate, or insert BOS/EOS. Encoding validates UTF-8 and applies NFC; decoding accepts caller-provided token IDs and reports required output-buffer sizes without partial output. The separate chat-template entry point renders the supported pinned template and reports unsupported template use explicitly. Tokenizer handles are runtime-owned children and are invalidated when the runtime is destroyed.

The C API text-generation boundary is experimental and is not production-ready. It takes an already-rendered prompt, encodes it with the loaded pinned tokenizer, and uses the loaded model's incremental greedy token-ID generator. Decoded UTF-8 chunks are returned through caller-owned buffers; incomplete UTF-8 sequences are retained between generated token IDs and malformed byte streams follow the configured replacement behavior. The decoder may produce no text for a token while a multi-byte scalar is incomplete, so a poll continues until it has a nonempty valid chunk or reaches a terminal outcome. EOS, context/length limits, cancellation, and terminal status are exposed by the text-generation handle. The synthetic end-to-end test covers a euro sign split across three generated token IDs, buffer sizing, terminal output, and assembled UTF-8 text. These APIs do not enable application Native text readiness: tokenizer provenance and the official checkpoint are not independently verified, so readiness remains fail-closed.

## Incremental generation, status, and cancellation

`jarvis_generation_create` copies the prompt and creates a private cache but performs no token forward. `jarvis_generation_next` emits at most one token per call. Prompt prefill occurs on the first poll; subsequent polls reuse that generation's KV cache and forward only the previous token. Deterministic greedy behavior, EOS inclusion, context limits, and zero-token requests match the synchronous API. Normal completion returns `JARVIS_STATUS_OK` with `has_token=0`; cooperative cancellation returns `JARVIS_STATUS_CANCELLED` after discarding that request's private cache. Failures also discard the private cache and put the handle in a failed terminal state.

`jarvis_generation_get_status` reports ready/running/completed/cancelled/failed, cancellation request, emitted-token count, requested maximum, context used, and context limit. Runtime status reports handle/active-generation counts. A created-but-not-terminal generation is active even before its first poll; cancellation is observed by the next poll or status query, and terminal state releases the active count.

Concurrency contract:

- Independent sessions may be used concurrently. Operations on a single session are serialized.
- Concurrent `next`/status operations on one generation are serialized by the native handle lock. Concurrent native `next` callers each consume one successive token; which caller receives which token is unspecified. The Python wrapper rejects simultaneous polls with `NativeOperationInProgressError` instead of queueing them.
- `jarvis_generation_cancel` is an atomic request and is safe from another thread while `next` is inside a forward. It never terminates a thread; cancellation takes effect after the current indivisible forward if one is already running.
- Concurrent destruction of the same runtime/model/session/generation handle while another operation uses it is unsupported. Python `close()` coordinates in-flight calls, requests cancellation, waits, and then destroys the native handle.

## Experimental Python bridge and application orchestration

`neural_runtime/bridge.py` is a standard-library `ctypes` layer. It accepts an explicit `library_path`, otherwise checks `JARVIS_NATIVE_LIBRARY` and the platform library path; it does not build or download a library. Existing libraries without the optional generation symbols remain usable for earlier APIs, while `Qwen3Model.begin_generation()` reports streaming unavailable. The bridge exposes typed status errors, config/status, independent sessions, batch-major F32 logits, synchronous greedy IDs, and `Qwen3Generation`, a pull iterator with `status`, `cancel()`, `close()`, and context-manager support.

```python
from neural_runtime.bridge import ExperimentalNativeRuntime

with ExperimentalNativeRuntime("/path/to/libjarvis_native.so") as runtime:
    model = runtime.load_model("/models/local-qwen3")
    with model.create_session() as session:
        logits = session.forward([1, 42, 17])
    with model.begin_generation([1, 42, 17], max_new_tokens=8) as generation:
        for token_id in generation:
            print(token_id)  # token IDs only; no text decoding
```

`ai_backends.native_backend.NativeBackendAdapter.forward_token_ids()`, `.generate_token_ids()`, and `.stream_token_ids(request_id, ...)`, plus the corresponding `brain.JarvisBrain` methods, expose token IDs only when Native is explicitly selected. Request IDs are unique among active token streams. The experimental bridge separately exposes `load_tokenizer()`, `Qwen3Tokenizer.render_chat()`, `Qwen3Model.begin_text_generation()`, and `begin_chat_generation()` over the additive C API. These APIs use the pinned local tokenizer/template and incremental greedy token-ID generator, but are not wired into the application adapter. The app still cannot implement `reply(messages, language)` through Native: text requests raise a categorized readiness error and never fall back to Python. Resetting/closing an app conversation and shutting down/switching the adapter cancel or release only the Native requests/sessions that adapter owns.

## Limitations

No official checkpoint is acquired or validated. The experimental C API and Python bridge can render pinned chat prompts and incrementally decode generated IDs to valid UTF-8, including stop-string handling and seeded non-greedy sampling through the additive `jarvis_text_generation_options` extension, but they do not establish official-model compatibility, production readiness, or Desktop/Web text integration. Native application `text_generation_ready` remains false until tokenizer provenance, official-checkpoint verification, and end-to-end production gates pass. Accounted memory excludes mapped checkpoint files, process RSS, Python-owned output buffers, and untracked C++ metadata. Synthetic tests and benchmarks do not establish official-model compatibility, production memory footprint, or production performance. See [`QWEN3_MODEL.md`](QWEN3_MODEL.md), [`MEMORY.md`](MEMORY.md), [`BENCHMARKS.md`](BENCHMARKS.md), and [`NUMERICAL_VALIDATION.md`](NUMERICAL_VALIDATION.md).
