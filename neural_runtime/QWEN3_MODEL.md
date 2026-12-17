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

A cache is associated with the model instance that created it and cannot be used with another model. `reset()` releases cached tensors and resets the cursor. A forward call commits the cache only after embedding, every decoder layer, final norm, and logits all succeed; failed inputs or allocation failures do not advance the cursor. The model/session path retains the first rotated K/V projection views and appends later positions into capacity tails or 64-token segments; it does not copy the full cache on each append. Segment lengths and the cache cursor are committed only after successful logits. This remains an append-only cache rather than a paged/shared cache. The standalone `Qwen3DecoderLayer::forward_with_cache` compatibility API still returns materialized full-cache tensors and retains its concatenation cost; see H5.3.5 below. No real-model cache throughput benchmark is claimed.

## Greedy and sampled generation

`generate_greedy(prompt_ids, max_new_tokens, eos_id)` remains deterministic: it supports one sequence, uses the per-layer cache, selects the greatest last-position logit, resolves equal logits to the lowest vocabulary ID, and includes an optional EOS ID before stopping. Prompt IDs, EOS, requested generation length, and context bounds are validated.

The C++ `Qwen3Model::create_generator(prompt_ids, max_new_tokens, eos_id, options)` exposes an incremental single-sequence generator. Its default options are exactly greedy; positive `temperature` enables softmax sampling, `top_k` optionally keeps the highest-scoring candidates, and `top_p` optionally retains the smallest probability-ranked prefix reaching the requested cumulative mass (after top-k when both are set). A fixed optional seed makes the sampling stream reproducible; absent a seed, the generator initializes its private PRNG independently. Temperature zero is greedy and does not apply top-k/top-p filtering; the option values must still pass validation. Cancellation, EOS handling, context checks, and request-private KV-cache lifetime match the existing incremental generator. `Qwen3GreedyGenerator` remains a source-compatible alias for `Qwen3TokenGenerator`.

This sampling surface is currently C++-only and is validated with synthetic weights. The versioned C ABI, Python bridge, and application text-generation path remain deterministic-greedy. Token-ID-layer stop strings, batched generation, and batched decoding are not implemented. The separate C text-generation API can apply bounded UTF-8 stop sequences after incremental token decoding.

## Stage H2 C and Python boundary

The C API keeps runtime ABI v1 and adds inference API v1, queried independently. Opaque model/session handles expose validated load/status/config, fixed-batch sessions, reset, token-ID F32-logit forward, and stateless deterministic greedy token-ID generation. The C header returns no C++ or STL types. Strings, logits, and generated IDs are caller-buffered; logits are contiguous `[B,S,V]` F32 and the required element count is reported before inference. Short logits buffers, malformed dimensions/tokens, and context failures do not advance session state. Each session owns an independent H1 cache; destroying a model expires associated sessions, and destroying a runtime expires its children while leaving their destroy functions safe to call.

`neural_runtime/bridge.py` provides `ExperimentalNativeRuntime`, `Qwen3Model`, and `Qwen3Session` using only the Python standard library. It accepts an explicit shared-library path, otherwise checks `JARVIS_NATIVE_LIBRARY` and the platform library search path; it maps C statuses to typed exceptions and returns logits as a read-only memoryview over Python-owned storage. The low-level model/session wrappers accept and return token IDs. The higher-level `NativeBackendAdapter` connects the bridge's tokenizer/template and incremental text APIs to the application `reply()` path; `backend: "native"` is the only application backend. That path remains readiness-gated, with no external inference fallback. Session mutation is serialized; callers must not destroy a native handle concurrently with an operation on that same handle. Runtime status/error and model loading have their documented thread-safety boundaries in [`API.md`](API.md). Application selection and current text-generation limitations are described in [`../docs/BACKENDS.md`](../docs/BACKENDS.md) and [`APPLICATION_INTEGRATION.md`](APPLICATION_INTEGRATION.md).

## H5.2 official-checkpoint artifact pin and intake gate

The application root `config.json` still names `native_model_id: "Qwen/Qwen3-0.6B"` and leaves `native_model_path` empty. It now points to the separate checked-in `qwen3_checkpoint_artifacts.json` intake lock. That lock explicitly identifies the checkpoint source as `Qwen/Qwen3-0.6B@c1899de289a04d12100db370d81485cdf75e47ca`; this is a **checkpoint-specific** pin recorded by H5.2, not an inference from the tokenizer downloader's revision. It declares the expected official snapshot layout as exactly `config.json` plus one `model.safetensors` (no index or shards), with a weight size of 1,503,300,328 bytes and expected SHA-256 `f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b`. The expected digest was supplied as task metadata; it was not independently confirmed against canonical upstream evidence here. The lock explicitly leaves canonical-tree verification, upstream digest confirmation, and official-checkpoint validation false.

`models/qwen3/checkpoint/` is absent in this workspace: neither checkpoint `config.json` nor weights are available. Therefore no official bytes, config provenance, Safetensors metadata, tensor shapes/dtypes, weight materialization, real-model load, or inference were validated. The expected single-file layout above is the intake contract; do not create shard/index files or substitute another source. The general runtime loader still supports sharded checkpoints for other uses, but the official artifact-intake validator deliberately requires the declared two-file snapshot.

The offline checks are deliberately separate:

- `python3 tools/verify_qwen3_checkpoint.py --checkpoint-dir models/qwen3/checkpoint` checks exact local filenames, rejects links/extras/indexes/shards, parses the model config's Qwen3/CausalLM identity fields, and streams the weight file to compare its byte size and SHA-256 with the declared lock. It never downloads or writes files. A pass means only that local bytes match the checked-in expected values; it cannot establish canonical provenance and always reports `official_qwen3_0_6b_checkpoint_validated=false`.
- Build `jarvis_qwen3_checkpoint_validate` and run it on the same directory to exercise `Qwen3Checkpoint::open` against the actual config/Safetensors file. This checks supported Qwen3 configuration, tensor names/shapes, file bounds, tied embeddings, and the native reader's supported F32/BF16 metadata. It does not materialize model weights, run inference, authenticate provenance, claim CPU/GPU BF16 execution support, or change either trust gate. The output is explicit that official validation remains false.

On a trusted machine with access to the canonical Hugging Face repository, the exact acquisition commands are:

```sh
set -euo pipefail
python -m pip install --upgrade huggingface_hub
download_dir="$(mktemp -d)"
trap 'rm -rf -- "$download_dir"' EXIT
hf download Qwen/Qwen3-0.6B config.json model.safetensors \
  --revision c1899de289a04d12100db370d81485cdf75e47ca \
  --local-dir "$download_dir"
if [ -e models/qwen3/checkpoint ]; then
  echo "Refusing to overwrite existing models/qwen3/checkpoint" >&2
  exit 1
fi
mkdir -p models/qwen3/checkpoint
cp -L "$download_dir/config.json" models/qwen3/checkpoint/config.json
cp -L "$download_dir/model.safetensors" models/qwen3/checkpoint/model.safetensors

python3 tools/verify_qwen3_checkpoint.py \
  --checkpoint-dir models/qwen3/checkpoint
cmake -S neural_runtime -B neural_runtime/build -DCMAKE_BUILD_TYPE=Release
cmake --build neural_runtime/build --target jarvis_qwen3_checkpoint_validate --parallel
neural_runtime/build/jarvis_qwen3_checkpoint_validate models/qwen3/checkpoint
```

The approved acquisition host must independently preserve canonical revision/tree evidence and trustworthy upstream identities for **both** `config.json` and the weight file. The checked-in expected weight digest alone, a local hash match, a successful structural open, or a local artifact lock cannot replace that evidence. Compare it with the canonical commit tree before treating the artifacts as official. After those checks, real-weight loading and numerical/resource validation are still separate acceptance work; loading is not successful inference.

The two production trust claims remain independent and fail-closed: local tokenizer integrity/goldens do not establish immutable tokenizer provenance, and a locally matching or shape-valid checkpoint does not establish official checkpoint identity. The native capability/status constants continue to return `tokenizer_assets_provenance_verified=false` and `official_qwen3_0_6b_checkpoint_validated=false`; a fresh runtime has no on-disk trust cache to restore. The artifact lock and both intake tools are incapable of promoting these flags. See [`TOKENIZER_IMPLEMENTATION.md`](TOKENIZER_IMPLEMENTATION.md) for the per-file tokenizer audit and [`INFERENCE.md`](INFERENCE.md) for remaining production gates.

H5.4.1 adds a separate tokenless, bounded GitHub-hosted provenance capture workflow. Its evidence rules, fixed six-file acquisition boundary, identity distinctions, offline tests, seven-day evidence-only artifact, and validation limits are described in [`../docs/QWEN3_PROVENANCE_CAPTURE.md`](../docs/QWEN3_PROVENANCE_CAPTURE.md). It does not change the checkpoint lock, application config, or native trust/readiness gates.

## H5.3.5 bounded attention and chunked cache

The default output-only attention path keeps the existing dense scores/probabilities API available but uses an internal 8-query/64-key tiled online-softmax scan when probabilities are not requested. It supports the existing position, causal and padding-mask semantics, GQA, batches, non-contiguous Tensor views, and partial final tiles. Fully masked rows produce zero output; unmasked NaN scores fail; positive-infinity scores share probability equally, and all-negative-infinity allowed rows use a uniform distribution. The online accumulation order differs from dense softmax, so the acceptance claim is tolerance-based rather than bitwise equality. Requests that explicitly return probabilities continue to allocate dense `[B,NQ,SQ,SK]` F32 probabilities.

Model/session K/V storage retains the first rotated prefill projections as owned Tensor views, then appends into capacity tails or 64-token segments rather than copying the entire past cache each step. Segment lengths are staged with per-layer outputs and the cache cursor advances only after every decoder layer, final normalization, and logits succeed. A failed later layer/allocation can leave data written beyond an old segment's committed used length, but that data is invisible to attention and is overwritten on retry. Reset, destruction, generation terminal cleanup, and reinitialization release the segment tensors. This is an append-only fixed-batch cache; no paging, cache sharing, beam reordering, or full-cache compaction was added. The existing standalone `Qwen3DecoderLayer::forward_with_cache` compatibility API still returns materialized full-cache tensors and therefore retains its concatenation cost; it was not changed to avoid breaking its return contract.

These changes bound default attention score/probability scratch and remove per-token full-cache replacement copies; they do not bound total inference memory or RSS. Full logits, weights, projections, activations, Tensor metadata, segment-vector metadata, the online path's O(D) double accumulator, mappings, allocator overhead, and caller buffers remain separate. MemoryManager reports Tensor backing bytes only. See [`MEMORY.md`](MEMORY.md), [`NUMERICAL_VALIDATION.md`](NUMERICAL_VALIDATION.md), and [`BENCHMARKS.md`](BENCHMARKS.md); their microbenchmarks use deterministic synthetic shapes and are not real-model measurements.

## Synthetic validation and limits

The offline `jarvis_qwen3_model_tests` creates a shape-valid two-layer Safetensors checkpoint under a temporary directory and deletes it on test exit. Deterministic synthetic values exercise GQA (`NQ=2`, `NKV=1`), RoPE, causal masking, input/per-head/post/final normalization, SwiGLU, tied and untied heads, F32, BF16, mixed F32/BF16, full and chunked cached forward, one-token decoding, reset, greedy and seeded sampled generation (top-k/top-p and invalid-option checks), context/token validation, and failed-forward cache transactionality. The logits are also compared with a separate scalar C++ reference that does not call the production tensor/model operations; greedy generation is checked against full-context reference recomputation. The reference comparison uses `abs(actual-expected) <= 2e-5 + 2e-5*abs(expected)`.

The H1 numerical tests verify the synthetic full-model path; the H2 C ABI and Python tests exercise load/validation, lifecycle/status, cache isolation/reset, token-ID logits, greedy generation, output-buffer handling, and error conversion using a separate tiny test-only checkpoint. They do **not** verify Qwen3-0.6B compatibility, any pinned official checkpoint revision, actual 28-layer weights, official tokenizer/model integration, process peak RAM, model-level throughput, or real-model inference. No synthetic checkpoint is written under `models/qwen3/checkpoint/`; no official weights are downloaded or substituted. `model_loaded` is false until a local model has successfully passed checkpoint parsing, materialization, and full `Qwen3Model` validation; the API can report true for such a locally validated model but that is not evidence of official-checkpoint compatibility.

## H5.3.4 offline compatibility and readiness assessment

The code-level contract is narrower than “Qwen3-compatible”: `Qwen3Config` requires `model_type=qwen3`, `Qwen3ForCausalLM`, an even `head_dim`, SiLU, no attention projection bias, full-head `partial_rotary_factor=1`, and null/default RoPE scaling; it rejects `use_sliding_window=true`, and the forward path applies full causal attention. The parser reads the fields it supports and does not treat arbitrary additional Hugging Face config fields as compatibility evidence. The Safetensors reader accepts only F32/BF16 tensors; the checkpoint validator requires the implementation's exact tensor-name/shape map and tied-head equality when embeddings are configured tied. Generic loading supports a single file or indexed shards. BF16 weights are stored in BF16 but converted to F32 values by the current operators; activations, KV state, and logits are F32. There is no Q8/Q4 path or GPU backend. H5.3.5 changes the default output-only attention route to a scalar query/key-tiled online softmax with bounded score/probability scratch; `return_probabilities=true` and explicit score inspection retain dense tensors. This is not a hardware-fused FlashAttention kernel and does not establish official-checkpoint acceptance.

A new checked-in NumPy oracle independently computes every logit for a two-layer F32 synthetic model with tied embeddings. It strengthens offline numerical regression coverage only; it is not a substitute for loading an authenticated pinned checkpoint or comparing real-model logits. All test builds remain offline and require no model files. The asset-backed tokenizer integration test is skipped when the four local tokenizer files are absent; no real-asset tokenizer-to-model text path was exercised in this validation environment.

The expected checkpoint and tokenizer directories are absent, `native_model_path` remains empty, and no official `config.json`, Safetensors metadata/dtype/name/shape mapping, weight materialization, or inference was tested. The task-supplied checkpoint digest is still not independently confirmed against canonical upstream evidence. The official-checkpoint and tokenizer-provenance trust gates remain false, and application Native text readiness remains disabled. `Runtime::active_backend()` currently reports scalar; some eligible contiguous F32 linear/matmul operations may separately dispatch AVX2/FMA, but there is no model-level performance result. The complete conditional memory arithmetic and its evidence limits are recorded in [`MEMORY.md`](MEMORY.md); validation commands/results are in [`BUILD.md`](BUILD.md) and [`NUMERICAL_VALIDATION.md`](NUMERICAL_VALIDATION.md). Therefore the native runtime is ready for **offline synthetic builds/regressions**, not for production Qwen3-0.6B deployment or enabling Native application text.
