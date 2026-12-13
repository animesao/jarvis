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

## Native Qwen3 tokenizer microbenchmark

The optional `jarvis_qwen3_tokenizer_benchmark` loads and validates the **actual pinned** Qwen3-0.6B tokenizer files. It uses six fixed UTF-8 samples (English, Russian, multilingual/emoji, whitespace, and chat-like special tokens), measures standalone encode/decode, and reports the median of repeated rounds. Reproduce from the repository root:

```sh
python3 tools/download_qwen3_tokenizer.py --verify-only
cmake -S neural_runtime -B neural_runtime/build/bench \
  -DCMAKE_BUILD_TYPE=Release \
  -DJARVIS_BUILD_BENCHMARKS=ON \
  -DJARVIS_REQUIRE_QWEN3_TOKENIZER_ASSETS=ON
cmake --build neural_runtime/build/bench --parallel
neural_runtime/build/bench/jarvis_qwen3_tokenizer_benchmark \
  --warmup 25 --iterations 100 --rounds 7
```

A Release run in this sandbox (Linux 6.1.158, GCC/G++ 12.2, CMake 4.5.1, Intel Xeon Processor @ 2.60 GHz; tokenizer revision `c1899de289a04d12100db370d81485cdf75e47ca`) used 25 warm-up passes and 100 measured corpus passes across 7 rounds and reported:

| Measurement | Observed value |
|---|---:|
| Asset hash/parse/BPE initialization | 540.173 ms |
| Fixed corpus per pass | 506 UTF-8 bytes, 121 token IDs |
| Encode median (100 corpus passes, 7 rounds) | 7.97671 ms |
| Encode throughput for that corpus | 6.0496 MiB/s; 1.51692 million tokens/s |
| Decode median for the same IDs | 0.9466 ms |

These are unpaired measurements from one sandbox host; the reported throughput is only an observation for this fixed corpus and implementation. No other tokenizer implementation was benchmarked alongside it, so **no relative speed advantage is claimed**. The initial asset load includes SHA-256 checks, parsing, and BPE-table construction. Reruns depend on filesystem/cache state, compiler, host load, CPU, and build configuration.

## H4 synthetic runtime and Python bridge benchmark

`benchmarks/qwen3_runtime_benchmark.py` creates an isolated, temporary two-layer F32 Qwen3 fixture (hidden size 16, intermediate size 24, vocabulary 64, context 32; zero projection weights). It downloads no model or tokenizer, writes no repository assets, and is not used by application inference. The report separates runtime create/close, checkpoint model load, session create/close, prompt prefill, one-token cached forward, zero-token generation lifecycle/poll overhead (no forward), a six-token incremental request, raw ctypes entry-call overhead, capability/status JSON bridge queries, and accounted tensor-memory counters. Setup/reset is outside the timed forward operation; bridge measurements include Python/ctypes work as named and are not pure FFI subtraction.

Reproduce on a Release build:

```sh
cmake -S neural_runtime -B neural_runtime/build/h4-bench \
  -DCMAKE_BUILD_TYPE=Release -DJARVIS_BUILD_BENCHMARKS=ON
cmake --build neural_runtime/build/h4-bench --parallel
cmake --build neural_runtime/build/h4-bench --target jarvis_qwen3_runtime_benchmark
```

The script can also be run directly with an explicit built-library path and `--samples` / `--bridge-calls` arguments. H4's recorded run used GCC/G++ 12.2, CMake 4.5.1, Python 3.11.2, Linux 6.1.158+, Release, 9 primary median samples (27 for session/forward/zero-token/status queries), and 10,000 ctypes calls per raw-call sample:

| Measurement (scope as named) | Median |
|---|---:|
| Runtime create + close | 0.150382 ms |
| Synthetic checkpoint load (runtime already created) | 0.297479 ms |
| Session create + close | 0.003707 ms |
| Prompt prefill forward through Python bridge | 0.129952 ms |
| Cached single-token forward through Python bridge | 0.062559 ms |
| Zero-token generation lifecycle, no model forward | 0.025849 ms |
| Six-token incremental generation end-to-end | 0.470108 ms |
| Raw ctypes `jarvis_get_inference_api_version()` call | 106.3046 ns |
| Capability JSON query through Python bridge | 0.006893 ms |
| Runtime status JSON query through Python bridge | 0.009310 ms |

For this fixture only, weights used 24,000 accounted bytes; session-prefill live accounting was 24,512 bytes; reset returned current usage to 24,000 bytes; lifetime peak was 28,368 bytes; allocation failures and final open session/generation/active counts were all zero. Tokenizer, text-generation, and official-checkpoint-ready gates remained false. These timings are a single sandbox observation, include the layers stated above, and must not be extrapolated to Qwen3-0.6B, production RAM/throughput, or a performance-improvement claim.

## Not measured

No official model weights are available, so no model load/RAM footprint, prompt or generation throughput, CPU utilization during inference, KV-cache usage, Q8/Q4 result, GPU result, or inference benchmark has been measured. Stage G's synthetic one-layer decoder was not performance-benchmarked. No real-checkpoint performance or end-to-end speedup is claimed. The AVX2/FMA tensor microbenchmark and standalone tokenizer benchmark are not substitutes for model-level validation.

Future model benchmarks should record CPU model/features, OS, compiler/version, build type, model revision and dtype, prompt/context lengths, thread count, sampling settings, warm-up policy, repetitions, and variance. Model loading and inference numbers must come from a real checkpoint and runtime instrumentation; never populate metrics with estimates or placeholders.
