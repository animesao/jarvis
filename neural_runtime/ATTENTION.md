# RoPE, Grouped-Query Attention, and Masking

Public declarations are in `include/jarvis/model/qwen3_transformer.h`. The standalone decoder-layer operations and `Qwen3Model` full-context inference path are described here; H5.3.5 also uses the model's internal chunked KV cache for incremental decode. The C ABI is unchanged.

## Qwen3 RoPE

For even `D = head_dim`, the default unscaled profile uses

```text
inv_freq[i] = rope_theta ^ (-(2*i)/D),  i = 0 .. D/2-1
phase       = position_id * inv_freq[i]
```

Cosine and sine tables have shape `[B,S,D]`. Each frequency is repeated in the second half, matching the Hugging Face Qwen3 rotate-half layout. For each head vector split as `x = [x1, x2]`, the transform is

```text
rotate_half(x) = [-x2, x1]
rope(x)         = x * cos + rotate_half(x) * sin
```

The decoder first applies per-head Q/K RMSNorm, then RoPE to Q and K; V is not rotated. The table and rotation use F32 math. In-place Q/K rotation accepts F32 or BF16 tensors and stores each result back in the input dtype. Non-contiguous views are supported.

The config validator rejects partial rotary dimensions and non-null `rope_scaling`. Dynamic/scaled RoPE variants are not silently approximated.

## Grouped-query attention

Inputs use `[B,N_heads,S,D]`. Q has `Nq` heads; K and V have `Nkv` heads. The config requires `Nq` divisible by `Nkv`. Query head `h` uses

```text
kv_head = h / (Nq / Nkv)
score   = dot(Q[b,h,q,:], K[b,kv_head,k,:]) / sqrt(D)
```

The implementation computes these scores without materializing repeated K/V head copies. Scores, probabilities, and outputs are F32; Q/K/V inputs may be F32 or BF16. Returned attention output is `[B,Nq,S_query,D]`. Probabilities are `[B,Nq,S_query,S_key]` when requested; otherwise the result's probability tensor is invalid/empty.

When probabilities are requested, the compatibility path materializes the complete F32 score/probability tensor. The normal output-only path uses a scalar online-softmax scan, iterating query rows in tiles of 8 and keys in tiles of 64. It does not allocate a dense score/probability tensor; a bounded O(D) double-precision row accumulator is ordinary heap scratch and is not tracked by `MemoryManager`. Non-contiguous Q/K/V views, GQA, batch-specific/shared positions, padding masks, and partial final tiles are supported. This is not a hardware-fused/FlashAttention kernel; accumulation order differs from the dense path, so validation is tolerance-based rather than bitwise.

## Causal and key-padding masks

A key is causally visible when its key position is no greater than the query position. A nonzero key-padding-mask byte means the key is valid; zero masks it. Position IDs may be shared `[S]` or batch-specific `[B,S]`; key padding may be `[S_key]` or `[B,S_key]`.

If query positions are omitted and `S_key >= S_query`, queries align to the final `S_query` entries in the key range. When explicit key positions are present, the aligned query positions use those values. If `S_key < S_query`, default query positions start at zero. With no explicit positions, these rules reduce to ordinary zero-based causal masking. `Qwen3DecoderLayer` passes the same absolute position IDs for Q and K and checks them against the configured maximum position.

## Stable masked softmax

`qwen3_causal_masked_softmax_in_place` accepts F32 `[B,Nq,S_query,S_key]` scores and honors non-contiguous views. It applies masks before normalization, subtracts the row maximum, and accumulates the exponential denominator in double precision. Defined edge behavior:

- fully masked rows become all zeros;
- if every allowed score is negative infinity, allowed entries receive a uniform distribution;
- positive-infinity entries share probability uniformly and finite entries receive zero;
- an unmasked NaN raises `std::domain_error` (NaNs in masked entries are discarded by the mask).

These choices avoid NaNs and make degenerate rows deterministic. The pinned HF fixture covers ordinary causal/padded rows; explicit tests cover the edge behavior above.

## H5.3.5 attention and cache behavior

The online path defines fully masked output rows as all zero; unmasked NaN scores raise `std::domain_error`; positive-infinity scores share probability equally; and all allowed negative-infinity scores use a uniform distribution. Masked keys are skipped before score/value access. The direct dense `qwen3_causal_masked_softmax_in_place` API still exposes the same probability-row behavior, including all-zero fully masked rows.

`Qwen3Model` and C ABI sessions retain the first prefill's rotated K/V projection views, then append through 64-token Tensor segments. Per-layer used lengths and the global sequence cursor commit only after a successful full forward. Reset/destruction releases all segments; failed work beyond committed segment lengths is unobservable and overwritten on retry. The public standalone `Qwen3DecoderLayer::forward_with_cache` keeps its materialized full-cache return contract and still concatenates its input cache. No paged cache or CUDA path was added.

## Limitations

Only the default full causal mask is implemented; the config rejects sliding-window attention and RoPE scaling. The native layer is intended for inference/evaluation, not training; training-time attention dropout is not applied. The online scan is scalar and the model still allocates full-sequence logits; bounded attention scratch is not a bound on total runtime memory or RSS. See [`MEMORY.md`](MEMORY.md), [`TRANSFORMER.md`](TRANSFORMER.md), [`NUMERICAL_VALIDATION.md`](NUMERICAL_VALIDATION.md), and [`BENCHMARKS.md`](BENCHMARKS.md) for memory accounting, layer composition, independent references, and benchmark scope.
