# CPU Backend

## Implemented

- Runtime detection checks x86 CPUID support and OSXSAVE/XCR0 YMM state before enabling an AVX2/FMA fast path. On non-x86 builds and CPUs without AVX2+FMA or OS YMM state, operations remain on the scalar path.
- The AVX2/FMA translation unit is compiled with per-source ISA flags on x86; the rest of the shared library retains a baseline build, so loading the library does not require AVX2.
- Contiguous F32 rank-2 `matmul` and row-major Qwen-style `linear(weight[out, in], input[in] or input[rows, in])` dispatch to AVX2/FMA kernels when supported. BF16, strided views, and ineligible dimensions use scalar code.
- The Stage G decoder reuses `linear`; eligible Q/K/V/O and MLP projections can therefore use the existing dispatch. RoPE, attention-score/softmax/value loops, norms, elementwise activations, and residuals remain scalar.
- `matmul_reference` and `linear_reference` are explicit scalar oracles. Deterministic tests compare optimized results with those oracles, including non-multiple-of-eight tails; pinned Qwen3 fixtures also check eligible projections against the independent reference.
- Runtime diagnostics report hardware AVX2/FMA capability separately from whether this build can safely dispatch the optimized kernels.

## Not implemented

There are no AVX2 kernels for elementwise ops, softmax, RMSNorm, or BF16; no CPU thread pool, thread-count setting, or quantized dot products. H1's configured full-model API and H3's Native adapter can exercise the token-ID runtime, but no decoder/model-level throughput benchmark has run and H3 does not provide application text generation. The optional synthetic matrix microbenchmark is not an inference benchmark; fast matrix kernels are not evidence of optimized model throughput.

## Next CPU work

Add optimized kernels only alongside scalar parity tests; implement any additional dispatch behind runtime feature checks and keep a scalar fallback. Benchmark identical workloads with warm-ups and repeated measurements before claiming speedups. Avoid compiling the entire shared library with an AVX2-only target so unsupported CPUs can still load the scalar fallback.
