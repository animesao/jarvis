# Qwen3 Full-Model Execution and Experimental API (Stages H1/H2)

## Scope and load path

`Qwen3Model` is the internal native C++20 inference implementation. Stage H2 exposes it through the additive, versioned C inference API and a thin experimental Python `ctypes` bridge. The application brain and its default backend are unchanged.

```cpp
auto checkpoint = jarvis::model::Qwen3Checkpoint::open(model_directory);
auto weights = jarvis::model::Qwen3Weights::load(checkpoint, memory_manager);
jarvis::model::Qwen3Model model(std::move(weights));
```

Construction validates the complete configured tensor map and shapes before the model object is available. The C ABI load operation uses the same path (`Qwen3Checkpoint::open` → `Qwen3Weights::load` → `Qwen3Model`) and sets runtime `model_loaded` only after all three steps succeed. It accepts a local single-file or standard sharded Safetensors checkpoint; one model is loaded per runtime. A successful synthetic test does not imply that any official model checkpoint is present or compatible.

## Tensor-ID forward pass

`Qwen3Model::forward` accepts token IDs as an F32 tensor `[B,S]` to match the current tensor/embedding API. IDs must be finite, integral, non-negative, and less than `vocab_size`; the current F32 ID representation also requires `vocab_size <= 2^24`. Empty batches/sequences and inputs beyond `max_position_embeddings` are rejected. The result is F32 logits `[B,S,vocab_size]`.

The configured path is:

1. `model.embed_tokens.weight` embedding lookup;
2. every configured pre-norm `Qwen3DecoderLayer`, in order;
3. `model.norm.weight` RMSNorm;
4. `lm_head.weight` linear projection.

All dimensions, head counts, epsilon, RoPE theta, vocabulary size, layer count, and context bound come from `Qwen3Config`. The supported profile remains default unscaled full-head RoPE, full causal attention, SiLU/SwiGLU, and bias-free Q/K/V/O projections. Unsupported config profiles are rejected by the existing config validator.

## Per-layer checkpoint mapping

For hidden size `H`, intermediate size `I`, query-head count `NQ`, KV-head count `NKV`, head dimension `D`, vocabulary `V`, and layer index `L`, the validated names and expected shapes are:

| Checkpoint tensor | Expected shape |
| --- | --- |
| `model.embed_tokens.weight` | `[V,H]` |
| `model.layers.L.input_layernorm.weight` | `[H]` |
| `model.layers.L.self_attn.q_proj.weight` | `[NQ*D,H]` |
| `model.layers.L.self_attn.k_proj.weight` | `[NKV*D,H]` |
| `model.layers.L.self_attn.v_proj.weight` | `[NKV*D,H]` |
| `model.layers.L.self_attn.o_proj.weight` | `[H,NQ*D]` |
| `model.layers.L.self_attn.q_norm.weight` | `[D]` |
| `model.layers.L.self_attn.k_norm.weight` | `[D]` |
| `model.layers.L.post_attention_layernorm.weight` | `[H]` |
| `model.layers.L.mlp.gate_proj.weight` | `[I,H]` |
| `model.layers.L.mlp.up_proj.weight` | `[I,H]` |
| `model.layers.L.mlp.down_proj.weight` | `[H,I]` |
| `model.norm.weight` | `[H]` |
| `lm_head.weight` | `[V,H]` |

Each layer has eleven tensors. `Qwen3Checkpoint` rejects missing/extra entries, invalid shapes, unsupported Safetensors dtypes, inconsistent index/shard mappings, and a stored tied head that is not byte-identical to the embedding. If `tie_word_embeddings` is true, `lm_head.weight` may be omitted; `Qwen3Weights` then aliases it to `model.embed_tokens.weight`. If it is present, the checkpoint validator requires an exact match and materialization still uses one allocation. Untied models require their own output-head tensor. `Qwen3Model` rechecks every required materialized name, shape, dtype, expected tensor count, and tied-storage alias before use.

The checkpoint tensor bytes are stored in F32 or BF16. The model permits per-tensor mixed F32/BF16 weights. Activations, decoder hidden states, attention probabilities, K/V cache, and logits are F32. Weight reads are converted to F32 values by existing tensor operations; projections accumulate in F32, RMSNorm uses a wider sum-of-squares accumulator, and no full-checkpoint dtype conversion is performed. This describes numerical/storage behavior, not performance.

## Cache semantics

Create a fixed-batch cache with `model.create_cache(batch_size)`, then pass it to `forward` for successive contiguous chunks. Token positions begin at `cache.sequence_length()` and are checked against the configured context limit. Each decoder layer retains its own F32 key/value state in logical layout `[B,NKV,S_past,D]`; cached keys have already received Q/K normalization and RoPE. The current chunk is appended to each layer's cache for attention.

A cache is associated with the model instance that created it and cannot be used with another model. `reset()` releases cached tensors and resets the cursor. A forward call commits the cache only after embedding, every decoder layer, final norm, and logits all succeed; failed inputs or allocation failures do not advance the cursor. The cache currently grows by allocating/copying concatenated K/V tensors on append; it is a correctness path, not an optimized/paged cache, and no cache throughput benchmark is claimed.

## Deterministic greedy generation

`generate_greedy(prompt_ids, max_new_tokens, eos_id)` supports one sequence and returns only newly generated IDs. It uses the per-layer cache, selects the greatest last-position logit, resolves equal logits to the lowest vocabulary ID, and includes an optional EOS ID before stopping. Prompt IDs, EOS, requested generation length, and context bounds are validated. Sampling, temperature/top-p, tokenizer decoding, stop strings, streaming, cancellation, and batching generation are not implemented.

## Stage H2 C and Python boundary

The C API keeps runtime ABI v1 and adds inference API v1, queried independently. Opaque model/session handles expose validated load/status/config, fixed-batch sessions, reset, token-ID F32-logit forward, and stateless deterministic greedy token-ID generation. The C header returns no C++ or STL types. Strings, logits, and generated IDs are caller-buffered; logits are contiguous `[B,S,V]` F32 and the required element count is reported before inference. Short logits buffers, malformed dimensions/tokens, and context failures do not advance session state. Each session owns an independent H1 cache; destroying a model expires associated sessions, and destroying a runtime expires its children while leaving their destroy functions safe to call.

`neural_runtime/bridge.py` provides `ExperimentalNativeRuntime`, `Qwen3Model`, and `Qwen3Session` using only the Python standard library. It accepts an explicit shared-library path, otherwise checks `JARVIS_NATIVE_LIBRARY` and the platform library search path; it maps C statuses to typed exceptions and returns logits as a read-only memoryview over Python-owned storage. It accepts/returns token IDs only. H3's `NativeBackendAdapter` wraps the bridge when `backend: "native"` is selected; the adapter does not call the Stage F tokenizer or decode strings, and the existing Python application backend remains the default. Session mutation is serialized; callers must not destroy a native handle concurrently with an operation on that same handle. Runtime status/error and model loading have their documented thread-safety boundaries in [`API.md`](API.md). Application selection and current text-generation limitations are described in [`../docs/BACKENDS.md`](../docs/BACKENDS.md) and [`APPLICATION_INTEGRATION.md`](APPLICATION_INTEGRATION.md).

## Synthetic validation and limits

The offline `jarvis_qwen3_model_tests` creates a shape-valid two-layer Safetensors checkpoint under a temporary directory and deletes it on test exit. Deterministic synthetic values exercise GQA (`NQ=2`, `NKV=1`), RoPE, causal masking, input/per-head/post/final normalization, SwiGLU, tied and untied heads, F32, BF16, mixed F32/BF16, full and chunked cached forward, one-token decoding, reset, greedy generation, context/token validation, and failed-forward cache transactionality. The logits are also compared with a separate scalar C++ reference that does not call the production tensor/model operations; generation is checked against full-context reference recomputation. The reference comparison uses `abs(actual-expected) <= 2e-5 + 2e-5*abs(expected)`.

The H1 numerical tests verify the synthetic full-model path; the H2 C ABI and Python tests exercise load/validation, lifecycle/status, cache isolation/reset, token-ID logits, greedy generation, output-buffer handling, and error conversion using a separate tiny test-only checkpoint. They do **not** verify Qwen3-0.6B compatibility, any pinned official checkpoint revision, actual 28-layer weights, official tokenizer/model integration, process peak RAM, model-level throughput, or real-model inference. No synthetic checkpoint is written under `models/qwen3/checkpoint/`; no official weights are downloaded or substituted. `model_loaded` is false until a local model has successfully passed checkpoint parsing, materialization, and full `Qwen3Model` validation; the API can report true for such a locally validated model but that is not evidence of official-checkpoint compatibility.
