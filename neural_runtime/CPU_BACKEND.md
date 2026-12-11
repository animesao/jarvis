# CPU Backend

## Implemented

- The runtime detects x86 CPUID AVX/FMA/AVX2 flags and checks OSXSAVE/XCR0 YMM state before reporting AVX2/FMA3 availability.
- The active backend remains `scalar` on every CPU.
- Tensor reference operations (matmul, broadcast add/multiply, scale, SiLU, RMSNorm, axis reductions, softmax, sum) are ordinary C++ scalar loops and serve as a first numerical baseline.

## Not implemented

There are no AVX2/FMA kernels, CPU thread pool, thread-count setting, cache blocking, quantized dot products, or inference benchmarks. Hardware capability in status does not mean that the capability is used. The runtime will not report AVX2 as the active backend until kernels are compiled, dispatched safely, and compared against scalar results.

## Next CPU work

Add kernel-level tests first; create a scalar matvec/matmul reference; implement a separately compiled AVX2 path with runtime dispatch and scalar fallback; validate numerical tolerances; benchmark the same inputs; then consider persistent thread-pool scheduling. Avoid compiling the whole shared library with an AVX2-only target so unsupported CPUs can still load the scalar fallback.
