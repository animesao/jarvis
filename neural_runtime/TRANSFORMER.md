# Stage G: Native Qwen3 Transformer Operations

## Scope

Stage G adds a standalone C++20 math API and an independently callable **single Qwen3 decoder layer**. Stage H1 composes that layer into a config-driven embedding-to-logits model with per-layer KV caching and deterministic greedy token-ID generation. Stage H2 adds a validated model lifecycle and versioned C API plus an explicitly experimental Python token-ID bridge. H1/H2 tests use small synthetic parameters only; they do not validate Qwen3-0.6B weights. The legacy Python inference path remains unchanged and does not call the bridge.

- Standalone operation/layer API: `include/jarvis/model/qwen3_transformer.h`, implemented in `src/model/qwen3_transformer.cpp`
- Full-model API: `include/jarvis/model/qwen3_model.h`, implemented in `src/model/qwen3_model.cpp`
- Tensor primitives: `include/jarvis/tensor/ops.h`
- Full-model mapping/cache/generation details: [`QWEN3_MODEL.md`](QWEN3_MODEL.md)

The C++ implementation has no PyTorch or Transformers dependency. Those packages are used only by the development-only numerical-fixture generator.

## Config and weight contract

`Qwen3DecoderLayer` takes its dimensions, epsilon, RoPE theta, and position limit from the validated `Qwen3Config` owned by `Qwen3Weights`. It uses the standard checkpoint names and config-derived dimensions below (`H = hidden_size`, `I = intermediate_size`, `Nq = num_attention_heads`, `Nkv = num_key_value_heads`, `D = head_dim`):

| Checkpoint tensor | Required shape |
| --- | --- |
| `model.layers.{i}.input_layernorm.weight` | `[H]` |
| `model.layers.{i}.self_attn.q_proj.weight` | `[Nq * D, H]` |
| `model.layers.{i}.self_attn.k_proj.weight` | `[Nkv * D, H]` |
| `model.layers.{i}.self_attn.v_proj.weight` | `[Nkv * D, H]` |
| `model.layers.{i}.self_attn.q_norm.weight` | `[D]` |
| `model.layers.{i}.self_attn.k_norm.weight` | `[D]` |
| `model.layers.{i}.self_attn.o_proj.weight` | `[H, Nq * D]` |
| `model.layers.{i}.post_attention_layernorm.weight` | `[H]` |
| `model.layers.{i}.mlp.gate_proj.weight` | `[I, H]` |
| `model.layers.{i}.mlp.up_proj.weight` | `[I, H]` |
| `model.layers.{i}.mlp.down_proj.weight` | `[H, I]` |

The reusable `embedding_lookup` primitive accepts `model.embed_tokens.weight`-style `[vocab, H]` storage, but embedding lookup is not part of the decoder-layer call. Likewise, `model.norm.weight` and `lm_head.weight` are not used by this API.

Weights may be F32 or BF16. Activations entering `Qwen3DecoderLayer::forward` are F32 `[B,S,H]`; outputs and internal projections are F32. Checkpoint weights are borrowed as `const Tensor&` values from `Qwen3Weights`: a layer call does not duplicate or convert the complete weight set.

The supported config profile is explicit: Qwen3 causal-LM architecture, SiLU MLP, full-head RoPE (`partial_rotary_factor == 1`), default unscaled RoPE (`rope_scaling` null), no sliding-window attention, and no attention projection bias. Unsupported settings are rejected by `Qwen3Config::validate`; dimensions are not guessed from a model name.

## Operations

The implementation reuses the existing Tensor Engine and its storage, views, `MemoryManager`, and ops:

- embedding lookup for rank-2 token-ID tensors, with finite integral in-range IDs;
- rank-N linear projection with `[out,in]` weights and preservation of leading dimensions;
- RMSNorm, including per-head Q/K RMSNorm;
- Qwen3 rotate-half RoPE generation and in-place application;
- scaled grouped-query attention, causal/key-padding mask, and stable softmax;
- attention output projection and residual addition;
- SwiGLU MLP: `down_proj(SiLU(gate_proj(x)) * up_proj(x))`;
- a pre-norm decoder layer composed from those operations.

Tensor primitives honor supported non-contiguous views through logical `Tensor::get/set` access. The AVX2/FMA backend is used only by the existing eligible contiguous F32 matrix projections; the other Transformer operations currently use scalar kernels.

## Decoder layer data flow

For input `X` and the selected layer's weights:

```text
A = X + o_proj(GQA(RoPE(QRMS(q_proj(RMSNorm(X)))),
                  RoPE(KRMS(k_proj(RMSNorm(X)))),
                  v_proj(RMSNorm(X))))
Y = A + down_proj(SiLU(gate_proj(RMSNorm(A))) * up_proj(RMSNorm(A)))
```

The implementation computes the shared input normalization once, then Q/K/V projections; applies the Q/K head norms before RoPE; uses the config's query/KV head counts and head dimension; and applies attention and MLP residuals in the reference order. `forward` evaluates full-context causal attention with an optional key-padding mask. `forward_with_cache` accepts past F32 K/V and returns extended per-layer cache tensors; `Qwen3Model` owns and updates those tensors transactionally.

Example for an already-materialized checkpoint and caller-supplied hidden states:

```cpp
#include "jarvis/memory/memory_manager.h"
#include "jarvis/model/qwen3_checkpoint.h"
#include "jarvis/model/qwen3_transformer.h"
#include "jarvis/model/qwen3_weights.h"

#include <memory>

const auto checkpoint = jarvis::model::Qwen3Checkpoint::open(model_directory);
auto memory = std::make_shared<jarvis::memory::MemoryManager>(memory_budget_bytes);
auto weights = jarvis::model::Qwen3Weights::load(checkpoint, memory);
auto hidden = jarvis::tensor::Tensor::allocate(
    {batch, sequence, weights.config().hidden_size},
    jarvis::tensor::DataType::F32,
    weights.memory_manager());
auto output = jarvis::model::Qwen3DecoderLayer(layer_index).forward(
    hidden, weights, position_ids, key_padding_mask);
```

Position arrays can be shared `[S]` or batch-specific `[B,S]`. A nonzero key-padding byte means the key is valid. Decoder position IDs are checked against `max_position_embeddings`. If a caller attaches a `MemoryManager` to hidden states, it must be the same manager as the weights; layer temporaries are allocated against that manager. A `Qwen3Weights` object loaded without an explicit manager still owns its own manager.

## Boundaries

The standalone decoder-layer API in this document is not the full inference entry point. `Qwen3Model` now provides the configured embedding-to-logits path and synthetic-validated cache/greedy generation; its contract and mapping are documented in [`QWEN3_MODEL.md`](QWEN3_MODEL.md). The layer and model tests use synthetic Safetensors checkpoints and do not imply that an official Qwen3 checkpoint has been loaded or run. See [`ATTENTION.md`](ATTENTION.md) and [`NUMERICAL_VALIDATION.md`](NUMERICAL_VALIDATION.md) for operation and tolerance details.

Still out of scope: official-checkpoint inference/compatibility, quantization, CUDA, and model-level performance claims. Non-greedy sampling is implemented (C++ model + text-generation options ABI) but not yet wired into the application adapter. The pinned tokenizer/template C API streams decoded text and supports bounded UTF-8 stop sequences over generated chunks. Native text replies through the Python-brain/Desktop/Web contract remain gated on independent tokenizer provenance and official-checkpoint validation. A fresh runtime reports `model_loaded: false`; the C API changes it only after successful local checkpoint materialization and full model validation.
