# Architecture and Boundaries

## Goal

`neural_runtime` is an isolated C++20 library. Stage F adds reusable native tokenizer/template APIs; Stage G adds math primitives and one standalone Qwen3 decoder layer; Stage H1 adds a configured full-model path with per-layer KV caching and deterministic greedy token-ID generation; Stage H2 exposes validated model/session inference through an additive C ABI and an explicitly experimental Python `ctypes` bridge. Stage H3 integrates that bridge behind an explicit `NativeBackendAdapter` shared by Desktop/Web while leaving the existing Python backend as default. Stage H5 adds tokenizer/template C ABI entry points and an experimental incremental token-ID-to-text stream using the pinned decoder. The H5 bridge remains separate from the application text contract, and production text readiness stays gated.

## Current component map

```text
C ABI v1 + inference API v1 (include/jarvis/api/c_api.h)
  ├── Runtime lifecycle/status, per-runtime errors, and capabilities
  ├── Validated local model load/unload/status/config
  ├── Opaque independent sessions, reset, token-ID forward/F32 logits
  └── Stateless greedy token-ID generation

Standalone native C++ APIs (also used internally by the C ABI)
  ├── Qwen3Tokenizer + Qwen3ChatTemplate
  │    └── Pinned Qwen3-0.6B revision, exact tokenizer assets and deterministic prompt bytes
  ├── Qwen3DecoderLayer (one layer, caller supplies hidden states)
  │    ├── Q/K RMSNorm → default Qwen3 RoPE
  │    ├── full causal GQA + key-padding mask + stable softmax
  │    └── output projection + residual → SwiGLU MLP + residual
  └── Qwen3Model (configured full-model path)
       ├── token embedding lookup → all configured Qwen3DecoderLayer instances
       ├── final RMSNorm → LM head → F32 logits
       └── per-layer K/V cache → deterministic greedy token-ID generation

Native foundation
  ├── Runtime lifecycle/status and CPU feature diagnostics
  ├── Additive local tokenizer/template and experimental incremental text-generation C APIs
  ├── MemoryManager (budget/accounting)
  ├── Qwen3Checkpoint (config + single/sharded Safetensors metadata validation)
  │    └── Safetensors mmap reader (validated byte views)
  ├── Qwen3Weights (budgeted F32/BF16 materialization + tied-head alias)
  └── Tensor storage/views/ops (scalar + conditional AVX2/FMA matmul/linear)
```

`Qwen3Checkpoint` validates model-file metadata and tensor shapes; `Qwen3Weights` materializes tensors. `Qwen3DecoderLayer` remains independently callable and borrows a selected layer's weights. `Qwen3Model` owns validated materialized weights and composes embedding lookup, every configured layer, final norm/logits, optional per-layer cache, and greedy generation. H2's C handle owns the load/unload lifecycle and only publishes a ready model after full validation. H5 connects the separate pinned tokenizer/template to this model through additive C APIs; the cross-language contract is runtime C ABI v1 plus inference API v1, not the compiler-specific C++ ABI.

## Intended end-to-end pipeline

```text
messages
  → [Stage F implemented] Qwen3 chat template → prompt token IDs
  → [Stage H1 implemented] token embedding → configured Qwen3 decoder-layer stack
      RMSNorm → Q/K/V projections → Q/K RMSNorm → RoPE
      → grouped-query causal attention → output projection + residual
      → RMSNorm → gate/up → SiLU × up → down + residual
  → [Stage H1 implemented] final RMSNorm → LM head → F32 logits
  → [Stage H1 implemented] cached deterministic greedy token-ID generation
  → [Stage H5 experimental C API] incremental UTF-8 text chunks via pinned tokenizer decoder
  → [not implemented] production checkpoint verification, stochastic sampling, app text readiness
```

`Qwen3DecoderLayer` still accepts caller-provided F32 `[B,S,H]` hidden states. `Qwen3Model` accepts token IDs as F32 `[B,S]`, reads dimensions from validated config, and runs every configured layer. Its optional cache stores per-layer F32 K/V; its generation API is single-sequence and defaults to greedy decoding (seeded temperature/top-k/top-p sampling is available through `create_generator`). Architecture dimensions must come from the model config and must not be inferred from this diagram.

## Component rules

- `tensor/`: owns shapes, strides, datatypes, views, and low-level scalar/SIMD operations. No tokenizer, file-format, or UI concepts.
- `memory/`: aligned tensor storage and budgets; read-only mmap is owned by the Safetensors reader. `Qwen3Weights` materializes budgeted owned copies; decoder/model temporaries and retained K/V cache tensors use the weights' shared manager. Cache pooling and preallocated/paged KV storage remain future work.
- `model/`: bounded JSON parsing, Qwen3 config validation, single-file Safetensors reading, index/shard resolution, required-tensor shape validation, F32/BF16 weight materialization, standalone decoder layers, and the Stage H1 configured full-model/logits/cache/greedy-generation API. Unsupported config/RoPE profiles are rejected.
- `tokenizer/`: pinned Qwen3-0.6B byte-level BPE, generated Unicode tables, typed tokenizer errors, added-token handling, bounded/revision-checked asset loading, and the pinned chat-template renderer. It has no third-party runtime dependency. The additive C ABI exposes tokenizer/template calls plus an experimental incremental token-ID-to-text path with UTF-8 replacement decoding; this does not make the app text-ready.
- `backend/cpu/`: scalar reference plus an isolated AVX2/FMA fast path for eligible F32 matrix operations; runtime dispatch and parity tests guard the fast path. GPU remains out of scope.
- Attention/RoPE/normalization/elementwise loops and K/V cache concatenation are scalar. No fused attention, preallocated/paged cache, or CUDA path is implemented.
- `sampling/` and `streaming/`: `Qwen3Model` implements deterministic argmax generation with optional EOS; H4/H5 expose incremental token-ID/text pulls and cooperative cancellation through the C ABI/bridge. Native text streaming now supports bounded exact UTF-8 stop sequences across token/chunk boundaries. Temperature/top-p sampling and client-facing application text streaming remain unimplemented.
- `api/`: additive versioned C inference API v1 over runtime ABI v1. It exposes opaque runtime/model/session handles, validated lifecycle/status/config, caller-owned token/logit buffers, independent caches, reset, and greedy token IDs. No C++ object or exception crosses the ABI.
- Python: `neural_runtime/bridge.py` is the standard-library `ctypes` wrapper for token, tokenizer/template, and incremental text C APIs. The current application imports it through `NativeBackendAdapter` as its only inference path; the legacy Python provider module is not selected by `brain.py`. Application text generation is wired but remains fail-closed until the official-checkpoint and tokenizer-provenance gates are verified.

## Current status and boundaries

- Stage F tokenizer and template are implemented for `Qwen/Qwen3-0.6B@c1899de289a04d12100db370d81485cdf75e47ca`. C++ tests load the actual local assets, verify exact size/SHA and structural consistency, compare IDs/decode to independent slow-Transformers vectors, and compare complete prompt bytes to Jinja-rendered goldens. Asset files remain ignored and are downloaded separately.
- Stage G operations and a callable one-layer decoder are compared against a checked-in fixture generated from pinned Hugging Face Transformers 4.52.4 source. The checkpoint/decoder test weights are synthetic.
- Stage H1 adds `Qwen3Model` and two-layer synthetic F32/BF16/mixed-weight tests. Final logits are checked against an independent scalar reference; cached chunk/one-token execution is compared with full-context execution, and greedy generation is checked against independent full-context recomputation. This does not validate any official checkpoint or actual 28-layer weights.
- Stage H2 adds the versioned opaque-handle C model/session API and experimental Python bridge. C ABI and Python end-to-end tests load only tiny temporary synthetic checkpoints; they do not allocate the 0.6B model or validate official weights.
- The tokenization/template integration test is strict when `JARVIS_REQUIRE_QWEN3_TOKENIZER_ASSETS=ON`; otherwise it is reported as skipped if local assets are unavailable. Other unit tests and synthetic numerical tests run offline.
- A fresh native runtime reports `initialized` with `model_loaded: false`. The C API changes that flag only after successful local model materialization/validation and clears it on unload. This lifecycle is tested with tiny synthetic checkpoints; it does not establish official-checkpoint inference.
- Stage H3 introduced shared application backend selection/status/errors and a Native adapter over the H2 bridge. The current migration makes Native the only app inference backend. Stage H5 adds local tokenizer loading, exact pinned chat-template rendering, UTF-8-safe incremental decoding, and C ABI/Python bridge text-stream lifecycle; the Native adapter now wires these APIs into `reply()` behind the unchanged provenance/checkpoint gates. The text API supports bounded UTF-8 stop sequences, also configurable through `native_stop_sequences`. Current readiness remains false because no verified artifacts are configured or present. See [`../docs/BACKENDS.md`](../docs/BACKENDS.md) and [`APPLICATION_INTEGRATION.md`](APPLICATION_INTEGRATION.md). Stochastic sampling, CUDA, and model-level performance remain out of scope.
- C++20 production code uses only the standard library; optional Python scripts generate Unicode tables/numerical fixtures or download local tokenizer assets and are not runtime dependencies.

See [`TRANSFORMER.md`](TRANSFORMER.md), [`ATTENTION.md`](ATTENTION.md), [`QWEN3_MODEL.md`](QWEN3_MODEL.md), [`NUMERICAL_VALIDATION.md`](NUMERICAL_VALIDATION.md), and [`INFERENCE.md`](INFERENCE.md).
