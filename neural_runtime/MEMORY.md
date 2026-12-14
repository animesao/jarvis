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

The optional H4 runtime benchmark records the same counters around model load, session creation, cache prefill/reuse, and generation. Its synthetic bytes are meaningful only for that fixture and allocator. It does not measure an official checkpoint's RAM footprint or establish a production RAM limit. See [`BENCHMARKS.md`](BENCHMARKS.md) for measured scope and reproduction commands.

## H5.3.4 conditional checkpoint/resource sizing (not measured)

The values below are transparent size arithmetic for the **prompt-shaped config fixture** in `tests/unit/qwen3_config_tests.cpp` (`H=1024`, `I=3072`, `L=28`, `NQ=16`, `NKV=8`, `D=128`, `V=151936`, configured context 40,960). That test does not load an official config or establish that the pinned checkpoint has these dimensions, tied/untied weights, or any particular dtype. Nothing in this section is an official-model measurement or a deployment recommendation.

Using the implemented tensor-name/shape map, those dimensions imply 596,049,920 weight parameters when the output head aliases the embeddings, or 751,632,384 when the head is separate. The corresponding tensor payload arithmetic is:

| Storage scenario | Payload bytes | GiB (2^30 bytes) |
| --- | ---: | ---: |
| Tied, BF16 | 1,192,099,840 | 1.11 |
| Untied, BF16 | 1,503,264,768 | 1.40 |
| Tied, F32 | 2,384,199,680 | 2.22 |
| Untied, F32 | 3,006,529,536 | 2.80 |

A tied checkpoint may omit `lm_head.weight` or include an exactly identical copy. The current weight materializer skips that duplicate and aliases the output head to the embedding, so file payload bytes and owned tensor bytes can differ. The artifact lock declares an expected **file** size of 1,503,300,328 bytes, 35,560 bytes above the hypothetical untied-BF16 tensor payload. This is only a byte-count consistency observation against task-supplied metadata; without the checkpoint and independent upstream evidence it does not establish dimensions, tie status, stored dtypes, tensor identities, provenance, or successful load.

For the same conditional dimensions and batch size one:

- F32 K/V cache storage is `2 * L * NKV * D * 4` = **229,376 bytes (224 KiB) per cached token**, or **9,395,240,960 bytes (8.75 GiB)** at 40,960 tokens.
- One per-layer dense F32 attention-score/probability tensor for a full-context prefill is `NQ * S * S * 4`: **1 GiB at S=4,096** and **100 GiB at S=40,960**. Decoder layers execute sequentially and do not retain prior-layer score tensors. The native path materializes this quadratic tensor and applies softmax in place; it is not FlashAttention or a streaming/blockwise attention implementation. At `S=40,960`, the separate F32 attention-output tensor is `NQ * S * D * 4` = **320 MiB**, and it is allocated while the score/probability tensor is still live.
- Returned F32 logits use `S * V * 4` = **607,744 bytes per token**, reaching **24,893,194,240 bytes (23.18 GiB)** at S=40,960. `Qwen3Model::forward` returns logits for every input position even when a caller mainly needs the final position.

These are individual tensor-payload calculations, not a predicted peak or a measured total. In the implementation, the F32 score tensor is converted to probabilities **in place**; that one quadratic allocation remains live while the attention output tensor is allocated and computed. Q/K/V, RoPE tables, current/cache K/V, and hidden-state/projection temporaries also overlap during parts of a decoder layer. The score/probability tensor is released when attention returns, but several layer-local tensors remain alive until the layer call returns. Final normalization and the full-sequence logits are allocated while the final hidden states still exist. Consequently the listed components cannot be treated as mutually exclusive, and actual peak tensor storage can exceed any one row above.

The K/V number is the steady-state payload for one complete cache, not the transient cost of extending an existing cache. `Qwen3Model::forward` retains the old cache until every layer has produced its replacement and the forward pass commits. `concatenate_cache` allocates each layer's full `past + current` K/V tensors, and `next_cache` accumulates those replacements while the old cache remains alive. For a one-token append at `P=40,959`, the old-cache payload is **9,395,011,584 bytes (8.7498 GiB)** and the next-cache payload is **9,395,240,960 bytes (8.75 GiB)**; together they are **18,790,252,544 bytes (17.4998 GiB)** before counting layer temporaries, logits, and other process memory. This is code-level allocation-lifetime arithmetic, not a measured or guaranteed RSS peak.

These quantities scale linearly with batch size (KV/logits/attention scores) and do not include hidden-state/projection temporaries, vector/object metadata, allocator overhead, Python/C caller buffers, or other process memory. The load path keeps the read-only Safetensors file mapping(s) alive while `Qwen3Weights::load` creates separate owned tensor copies, so mapped source bytes and materialized weights coexist transiently. The shared `MemoryManager` counts the destination tensors but not the source mappings or ordinary metadata. Therefore its peak is not peak RSS and cannot serve as a complete load-memory bound. No official model load, peak-RSS capture, long-context prefill, or throughput benchmark was run; the configured context maximum is a validation bound, not a promise that the full context fits available RAM.
