# Architecture and Boundaries

## Goal

`neural_runtime` is an isolated C++20 library. The Python app, audio stack, desktop UI, and web server remain separate clients. Stage F adds reusable native tokenizer/template APIs; Stage G adds math primitives and one standalone Qwen3 decoder layer. Neither stage wires native code into the application or changes C ABI v1.

## Current component map

```text
C ABI v1 (include/jarvis/api/c_api.h)
  └── Runtime lifecycle/status only; model_loaded remains false

Standalone native C++ APIs (not exposed through C ABI)
  ├── Qwen3Tokenizer + Qwen3ChatTemplate
  │    └── Pinned Qwen3-0.6B revision, exact tokenizer assets and deterministic prompt bytes
  └── Qwen3DecoderLayer (one layer, caller supplies hidden states)
       ├── Tensor ops: embedding lookup, rank-N linear, RMSNorm, residuals
       ├── Q/K RMSNorm → default Qwen3 RoPE
       ├── full causal GQA + key-padding mask + stable softmax
       └── output projection + residual → SwiGLU MLP + residual

Native foundation
  ├── Runtime lifecycle/status and CPU feature diagnostics
  ├── MemoryManager (budget/accounting)
  ├── Qwen3Checkpoint (config + single/sharded Safetensors metadata validation)
  │    └── Safetensors mmap reader (validated byte views)
  ├── Qwen3Weights (budgeted F32/BF16 materialization + tied-head alias)
  └── Tensor storage/views/ops (scalar + conditional AVX2/FMA matmul/linear)
```

`Qwen3Checkpoint` validates model-file metadata; `Qwen3Weights` materializes tensors. `Qwen3DecoderLayer` borrows a selected layer's weights and executes only that layer. It is not a full-model object: it has no embedding-to-hidden pipeline, layer loop, final norm/LM head, logits, generation, or model load/unload lifecycle. The tokenizer/template and decoder APIs remain separately callable. The stable cross-language contract remains C ABI v1, not the compiler-specific C++ ABI.

## Intended end-to-end pipeline

```text
messages
  → [Stage F implemented separately] Qwen3 chat template → token IDs
  → [embedding lookup primitive exists; top-level call not wired]
  → [Stage G one layer implemented] configured Qwen3 decoder-layer stack
      RMSNorm → Q/K/V projections → Q/K RMSNorm → RoPE
      → grouped-query causal attention → output projection + residual
      → RMSNorm → gate/up → SiLU × up → down + residual
  → [not implemented] final RMSNorm → LM head/logits → sampler
  → [not implemented] token decode/streaming/cancellation
```

The Stage G layer takes caller-provided F32 `[B,S,H]` hidden states. It does not manage a KV cache, and no code loops across the configured model's full set of layers. Architecture dimensions must come from a validated model config and must not be inferred from this diagram.

## Component rules

- `tensor/`: owns shapes, strides, datatypes, views, and low-level scalar/SIMD operations. No tokenizer, file-format, or UI concepts.
- `memory/`: aligned tensor storage and budgets; read-only mmap is owned by the Safetensors reader. `Qwen3Weights` materializes budgeted owned copies; Stage G layer temporaries use the shared manager. Pooling and KV-cache accounting remain future work.
- `model/`: bounded JSON parsing, Qwen3 config validation, single-file Safetensors reading, index/shard resolution, required-tensor shape validation, F32/BF16 weight materialization, and one decoder-layer API. Unsupported config/RoPE profiles are rejected.
- `tokenizer/`: pinned Qwen3-0.6B byte-level BPE, generated Unicode tables, typed tokenizer errors, added-token handling, bounded/revision-checked asset loading, and the pinned chat-template renderer. It has no third-party runtime dependency and is not reached from the C ABI.
- `backend/cpu/`: scalar reference plus an isolated AVX2/FMA fast path for eligible F32 matrix operations; runtime dispatch and parity tests guard the fast path. GPU remains out of scope.
- Stage G attention/RoPE/normalization/elementwise loops are scalar. No KV cache, fused attention, or CUDA path is implemented.
- `sampling/` and `streaming/`: token selection, stop handling, callback/cancellation lifecycle are not implemented.
- `api/`: C ABI v1 only; every exported entry point catches C++ exceptions. Stage G did not change the ABI or `model_loaded` status.
- Python: legacy orchestration/inference and UI remain unchanged; they do not call the new native tokenizer or decoder.

## Current status and boundaries

- Stage F tokenizer and template are implemented for `Qwen/Qwen3-0.6B@c1899de289a04d12100db370d81485cdf75e47ca`. C++ tests load the actual local assets, verify exact size/SHA and structural consistency, compare IDs/decode to independent slow-Transformers vectors, and compare complete prompt bytes to Jinja-rendered goldens. Asset files remain ignored and are downloaded separately.
- Stage G operations and a callable one-layer decoder are compared against a checked-in fixture generated from pinned Hugging Face Transformers 4.52.4 source. The checkpoint/decoder test weights are synthetic; no official Qwen3 weight checkpoint or full 28-layer inference has been run.
- The tokenization/template integration test is strict when `JARVIS_REQUIRE_QWEN3_TOKENIZER_ASSETS=ON`; otherwise it is reported as skipped if local assets are unavailable. Other unit tests and the numerical fixture run offline.
- The overall runtime status remains `initialized` with `model_loaded: false`. There is no full-model lifecycle, 28-layer forward, generation, KV cache, streaming, C ABI inference, CUDA, or application bridge.
- C++20 production code uses only the standard library; optional Python scripts generate Unicode tables/numerical fixtures or download local tokenizer assets and are not runtime dependencies.

See [`TRANSFORMER.md`](TRANSFORMER.md), [`ATTENTION.md`](ATTENTION.md), [`NUMERICAL_VALIDATION.md`](NUMERICAL_VALIDATION.md), and [`INFERENCE.md`](INFERENCE.md).
