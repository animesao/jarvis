# Memory Management and Diagnostics

## Accounting and limits

- Tensor allocations use 64-byte aligned, reference-counted storage so views share an allocation. F32/BF16 occupy 4/2 bytes per element.
- A zero `MemoryManager` limit means unlimited accounted tensor storage. Budget and arithmetic-overflow rejections increment `allocation_failures`; a system allocator failure while obtaining aligned tensor backing bytes after reservation also increments it. General object/vector metadata failures are outside this counter. C ABI memory statuses are translated to `JARVIS_STATUS_OUT_OF_MEMORY` where applicable.
- Every tensor storage retains its manager until release. Qwen3 weights, activations, and per-session/per-generation KV tensors share the model runtime manager; tied embedding aliases are counted once.
- `peak_used_bytes` is a monotonic high-water mark of simultaneously reserved tensor-storage bytes for the lifetime of one manager. `used_bytes` falls as tensor storage is released; the peak does not reset when a cache/session is cleared.
- Runtime JSON reports `memory_used_bytes`, `memory_peak_used_bytes`, `memory_limit_bytes`, `allocation_failures`, session/generation handle counts, active generations, and last error code. Model JSON reports current/peak/limit and allocation-failure counters.
- Each incremental generator owns a private KV cache. EOS/normal completion, cooperative cancellation, inference failure, model expiry observed by the generation API, or handle destruction releases that cache. Other requests and conversation sessions retain their independent state.

## Scope of the counters

The counters describe accounted tensor storage only; they are not process-RSS or operating-system memory measurements. Read-only mapped checkpoint/Safetensors bytes, C++ object/vector metadata, allocator overhead, Python-owned output buffers and ctypes objects, library code, stacks, and other application memory are excluded. A failed reservation counts as an allocation failure but never increases `used_bytes`. Metadata allocations outside tensor storage are not comprehensively counted.

The implementation does not include a pool, scratch allocator, GPU memory tracking, or a general process memory sampler. Memory budgets therefore bound the registered tensor allocations, not the total process footprint. Native/runtime status must not present the counters as a fixed model footprint.

## Validation and benchmark interpretation

Synthetic tests check budget exhaustion, allocation-failure accounting, transactional cache cursors, cancellation/failure cleanup, and return to baseline weight bytes after an incremental request ends. The two-layer and C ABI fixtures are tiny deterministic test models; tests do not acquire or approximate official checkpoint weights.

The optional H4 runtime benchmark records the same counters around model load, session creation, cache prefill/reuse, and generation. Its synthetic bytes are meaningful only for that fixture and allocator. It does not estimate a Qwen3-0.6B memory footprint or establish a production RAM limit. See [`BENCHMARKS.md`](BENCHMARKS.md) for measured scope and reproduction commands.
