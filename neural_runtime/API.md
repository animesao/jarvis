# Native API

## C ABI version 1 — implemented subset

Header: `include/jarvis/api/c_api.h`. Strings are UTF-8. All returned strings use caller-owned buffers; `required_bytes` includes the NUL terminator. A NULL/short output buffer returns `JARVIS_STATUS_BUFFER_TOO_SMALL` and reports the required size.

Implemented exports:

- `jarvis_get_abi_version()`
- `jarvis_runtime_create(options, &runtime)`
- `jarvis_runtime_destroy(runtime)`
- `jarvis_get_runtime_status(runtime, buffer, capacity, &required_bytes)`
- `jarvis_get_last_error(runtime, buffer, capacity, &required_bytes)`
- `jarvis_clear_last_error(runtime)`

The options struct contains its byte size, ABI version, and optional memory budget. `options == NULL` selects defaults. The runtime status currently reports `initialized`, `backend: scalar` as the general fallback, CPU capability flags, whether AVX2/FMA matrix kernels can be dispatched on this build/CPU, memory counters, and `model_loaded: false`. Stage G adds a standalone C++ `Qwen3DecoderLayer` API, but it is not connected to this C ABI or to a complete model lifecycle; the status remains false.

Per-runtime error-string access is mutex-protected. The runtime status reads immutable capability values and atomic memory counters. As with ordinary opaque handles, callers must not destroy a handle concurrently with another operation on that same handle.

## Not exported yet

Model load/unload, generation, streaming, cancellation, performance stats, context clearing, sampling settings, and callbacks are intentionally absent. The C ABI does not return success for operations that do not exist. Add those entries when their implementations and lifecycle/thread-safety semantics are ready.

## Python bridge

No `ctypes` bridge exists yet. Python remains the application layer today, and the old `brain.py` provider has not yet been replaced. The bridge will be added after the native model/generation API can return real inference results.
