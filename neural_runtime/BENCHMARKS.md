# Benchmarks and Performance

## Synthetic matrix-kernel benchmark

An optional `jarvis_matrix_benchmark` executable compares the public runtime-dispatched F32 `matmul`/`linear` operations with their scalar reference implementations. It performs a parity check first and reports the median of five samples (two warm-ups, five operations per sample). This is a microbenchmark of these kernels, **not** a model-load or inference benchmark.

Build and run it from the repository root:

```sh
cmake -S neural_runtime -B neural_runtime/build/bench \
  -DCMAKE_BUILD_TYPE=Release -DJARVIS_BUILD_BENCHMARKS=ON
cmake --build neural_runtime/build/bench --parallel
neural_runtime/build/bench/jarvis_matrix_benchmark
```

A sandbox run on Linux 6.1.158+, GCC/G++ 12.2, CMake 4.5.1, Intel Xeon Processor @ 2.60 GHz reported AVX2/FMA available and:

| Operation | Public dispatch median | Scalar reference median | Reference / dispatch | Max absolute parity error |
|---|---:|---:|---:|---:|
| `[64, 256] × [256, 384]` matmul | 0.866 ms | 7.079 ms | 8.176× | 8.34e-7 |
| `[4, 512] → [4, 2048]` linear | 0.596 ms | 4.683 ms | 7.852× | 6.68e-6 |

These timings are a single sandbox run and are sensitive to the host, compiler, load, and allocation costs. They establish only the observed difference between these two implementations on the listed synthetic F32 shapes. They do **not** predict Qwen3 prompt/generation throughput or prove end-to-end inference performance.

## Not measured

No official model weights are available, so no load time, RAM footprint, prompt tokens/sec, generation tokens/sec, CPU utilization during inference, KV-cache usage, Q8/Q4 result, or GPU result has been measured. No real-checkpoint performance or model-level speedup is claimed. The AVX2/FMA kernels have parity tests; the microbenchmark is not a substitute for model-level validation.

Future model benchmarks should record CPU model/features, OS, compiler/version, build type, model revision and dtype, prompt/context lengths, thread count, sampling settings, warm-up policy, repetitions, and variance. Model loading and inference numbers must come from a real checkpoint and runtime instrumentation; never populate metrics with estimates or placeholders.
