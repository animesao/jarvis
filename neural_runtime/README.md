# J.A.R.V.I.S. Native Runtime

C++20 subsystem for a future in-process Qwen3-0.6B CPU inference implementation. It is deliberately separate from the Python voice, desktop, and web layers.

> **Current status (2026-12-11): native foundation, scalar tensor primitives, Safetensors file/shard parsing, Qwen3 config parsing, and synthetic checkpoint metadata/shape validation.** The code does not load an inference-ready Qwen3 model, tokenize text, run a Transformer, or generate tokens. `model_loaded` is intentionally reported as `false`. Do not describe this milestone as a working LLM runtime.

## Implemented in this milestone

- CMake shared-library project (`jarvis_native`) with C and C++ headers.
- Versioned C ABI bootstrap: runtime create/destroy, status, per-runtime error retrieval/clear.
- Runtime status reports the selected scalar backend, detected AVX2/FMA3 capability, and memory accounting.
- 64-byte aligned, reference-counted tensor storage; F32 and BF16 element access; shape/stride views, transpose, and contiguous reshape.
- A thread-safe memory budget/accounting primitive used by tensor allocations.
- Scalar reference kernels: rank-2 matrix multiplication, trailing-axis broadcast add/multiply, scale, SiLU, RMSNorm, axis reductions, stable softmax, and sum.
- CPUID detection checks OS YMM-state support before reporting AVX2/FMA3 capability. Detection is diagnostic only; all kernels currently execute scalar code.
- A single-file Safetensors reader with bounded header parsing, F32/BF16 descriptors, range/shape validation, read-only mapping, and lifetime-safe zero-copy byte views.
- `Qwen3Checkpoint` handles a single `model.safetensors` file or the standard index plus shard set, validates index-to-shard ownership, and checks the current Qwen3 causal-LM tensor names and config-derived shapes. Tied embeddings are checked when both copies are stored.
- Synthetic tests cover tensor math, Safetensors, Qwen3 config, valid/corrupt single-file and sharded checkpoint metadata, tied embeddings, and the C-only ABI smoke test.

## Not implemented yet

Tokenizer/BPE and chat template, runtime tensor materialization/model lifecycle, Transformer blocks, RoPE/GQA/attention, LM head execution, sampling, KV cache, streaming/cancellation, AVX2 kernels, thread pool, quantization, JRM, Python bridge, Jarvis integration, CUDA, and benchmark tooling/results. No official Qwen3 model/tokenizer files are present; the checkpoint tests are synthetic and do not establish compatibility with a real model revision. See [the repository audit](docs/REPOSITORY_AUDIT.md), [model format status](MODEL_FORMAT.md), and [architecture](ARCHITECTURE.md).

## Build and tests

Requires CMake 3.20+, a C++20 compiler, and a C compiler. No inference framework or third-party library is linked.

```sh
cmake -S neural_runtime -B neural_runtime/build -DCMAKE_BUILD_TYPE=Release
cmake --build neural_runtime/build --parallel
ctest --test-dir neural_runtime/build --output-on-failure
```

CMake 4.5.1 was run from a temporary validation environment. Release and Debug CMake builds and CTest passed (**5/5 tests each**). The five suites were also built with AddressSanitizer and UndefinedBehaviorSanitizer and passed with leak detection enabled. See `BUILD.md` for verification scope and caveats.

## C++ API example

```cpp
#include "jarvis/tensor/ops.h"

using jarvis::tensor::Tensor;
using jarvis::tensor::ops::matmul;

// `Tensor::from_f32` and kernels are exposed from the native library.
// See tests/unit/runtime_tests.cpp for complete examples.
```

## C API scope

The current ABI version is `1`. It exposes only runtime lifecycle/status/error operations. Model load, generation, streaming, cancellation, and performance APIs will be added only when their native implementations exist; they are not exported as misleading placeholders. See [API.md](API.md).

## Stage tracking

- Stage A — repository audit: complete and recorded.
- Stage B — native foundation: initial foundation implemented; no inference model lifecycle yet.
- Stage C — tensor engine: scalar reference subset implemented; SIMD, more operators, and broader numerical validation remain.
- Stage D — Safetensors/config: single-file and indexed shard metadata reader, basic config parser, required Qwen3 tensor-name/shape checks implemented; no official checkpoint has been tested, and weights are not materialized for inference.
- Stages E–N: not started.
