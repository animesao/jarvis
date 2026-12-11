# Architecture and Boundaries

## Goal

`neural_runtime` is an isolated C++20 library. The Python app, audio stack, desktop UI, and web server must remain clients of this library rather than being mixed into its model/math layers.

## Current component map

```text
C ABI (include/jarvis/api/c_api.h)
  └── Runtime lifecycle/status
       ├── CPU feature detection (diagnostic)
       ├── MemoryManager (budget/accounting)
       ├── Qwen3Checkpoint (config + single/sharded Safetensors metadata validation)
       │    └── Safetensors mmap reader (validated byte views)
       ├── Qwen3Weights (budgeted F32/BF16 materialization + tied-head alias)
       └── Tensor storage (aligned, reference-counted)
            └── tensor operations
                ├── rank-2 matmul (scalar + conditional AVX2/FMA)
                ├── Qwen-style linear projection (scalar + conditional AVX2/FMA)
                ├── broadcast add/multiply and scale (scalar)
                ├── SiLU and RMSNorm (scalar)
                ├── axis reduction and stable softmax (scalar)
                └── scalar sum
```

`Qwen3Checkpoint` is a standalone C++ model-file validator, and `Qwen3Weights` can materialize a validated checkpoint into budgeted owning tensors. Neither is a runtime-loaded model or reachable through the C ABI. The C ABI is the intended Python boundary. Public C++ tensor/model-file types currently support native unit tests and later implementation; the stable cross-language contract is the C ABI, not the compiler-specific C++ ABI.

## Intended inference pipeline (not implemented)

```text
Jarvis messages
  → native Qwen3 chat template
  → native Qwen3 byte-level BPE tokenizer
  → token IDs
  → embedding lookup
  → configured Qwen3 blocks
      RMSNorm → Q/K/V projections → Q/K RMSNorm → RoPE
      → grouped-query causal attention + KV cache
      → output projection + residual
      → RMSNorm → gate/up → SiLU × up → down + residual
  → final RMSNorm → LM head/logits
  → native sampler → token decode → stream callback
```

This diagram is a target design, not evidence that these operations exist. The model configuration must be read and validated from the supplied model directory; architecture dimensions must not be assumed from this document.

## Component rules

- `tensor/`: owns shapes, strides, datatypes, views, and low-level scalar/SIMD operations. No tokenizer, file format, or UI concepts.
- `memory/`: aligned tensor storage and budgets; read-only mmap is currently owned by the Safetensors reader. `Qwen3Weights` materializes budgeted owned copies. Pooling and cache accounting remain future work.
- `model/`: a bounded JSON parser, partial Qwen3 config reader, single-file Safetensors reader, index/shard resolver, config-derived required-tensor shape validator, and F32/BF16 weight materializer exist. They do not execute an inference model.
- `tokenizer/`: future tokenizer assets, Unicode/byte-level BPE and official test vectors.
- `inference/` and `attention/`: future Qwen3-specific execution and KV cache.
- `backend/cpu/`: scalar reference plus an isolated AVX2/FMA fast path for eligible F32 matrix operations; runtime dispatch and parity tests guard the fast path. GPU remains optional and separate.
- `sampling/` and `streaming/`: token selection, stop handling, callback/cancellation lifecycle.
- `api/`: C ABI only; every exported entry point catches C++ exceptions.
- Python: orchestration and UI integration only; not model math.

## Current status and boundaries

- The overall runtime/default backend remains reported as `scalar`; status also reports if the build and CPU can use AVX2/FMA kernels. Eligible contiguous F32 `matmul` and `linear` calls dispatch to those kernels, while other operations and unsupported inputs use scalar code.
- Tensor operations remain a small subset; the optimized paths are correctness-tested but have not yet been benchmarked.
- Runtime status is `initialized`, with `model_loaded: false`.
- Checkpoint validation supports the standard single-file Safetensors layout or index-based shards and the current Qwen3 causal-LM weight names/shapes. Validation tests use synthetic tiny files only; official revision compatibility has not been established.
- `Qwen3Weights` copies validated F32/BF16 weights into manager-accounted tensor storage, but no forward pass consumes them. Source mmap bytes are separate from owned tensor accounting. There is no tokenizer, generation API, thread pool, KV cache, streaming, CUDA, or JRM implementation.
- Model loading and generation APIs are not exposed as fake “not implemented” functions; they will be added when their semantics can be implemented and tested.
