# Stage G: RoPE, Grouped-Query Attention, and Masking

Public declarations are in `include/jarvis/model/qwen3_transformer.h`. This is a full-context inference path for one layer; it is not a KV-cache implementation and does not provide a streaming decode path.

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

The per-head score loops are scalar today. Non-contiguous Q/K/V views work, but there is no fused or memory-efficient attention kernel; requesting probabilities retains the complete score/probability tensor.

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

## Limitations

Only the default full causal mask is implemented; the config rejects sliding-window attention and RoPE scaling. The native layer is intended for inference/evaluation, not training; training-time attention dropout is not applied. There is no KV cache, paged attention, fused attention kernel, or CUDA backend. See [`TRANSFORMER.md`](TRANSFORMER.md) for the layer composition and [`NUMERICAL_VALIDATION.md`](NUMERICAL_VALIDATION.md) for the independent reference and tolerances.
