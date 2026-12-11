# J.A.R.V.I.S. Native Runtime

C++20 subsystem for a future in-process Qwen3-0.6B CPU inference implementation. It is deliberately separate from the Python voice, desktop, and web layers.

> **Current status (2026-12-11): native foundation, scalar tensor primitives plus conditional AVX2/FMA matrix kernels, Safetensors file/shard parsing, Qwen3 config/shape validation, and budgeted F32/BF16 weight materialization.** The code does not load an inference-ready Qwen3 model, tokenize text, run a Transformer, or generate tokens. `model_loaded` is intentionally reported as `false`. Do not describe this milestone as a working LLM runtime.

## Implemented in this milestone

- CMake shared-library project (`jarvis_native`) with C and C++ headers.
- Versioned C ABI bootstrap: runtime create/destroy, status, per-runtime error retrieval/clear.
- Runtime status reports the scalar fallback backend, detected AVX2/FMA3 capability, whether fast matrix kernels are safe to dispatch, and memory accounting.
- 64-byte aligned, reference-counted tensor storage; F32 and BF16 element access; shape/stride views, transpose, and contiguous reshape.
- A thread-safe memory budget/accounting primitive used by tensor allocations.
- Scalar reference kernels: rank-2 matrix multiplication, row-major linear projection, trailing-axis broadcast add/multiply, scale, SiLU, RMSNorm, axis reductions, stable softmax, and sum.
- Contiguous F32 matrix multiplication and linear projections use an AVX2/FMA fast path when compiled for x86 and runtime CPU/OS checks pass. Scalar oracles remain available and parity-tested; other operations, BF16, and strided inputs use scalar code.
- CPUID detection checks OS YMM-state support before any AVX2/FMA kernel dispatch. AVX-specific flags are limited to one translation unit; the rest of the library stays baseline-compatible.
- A single-file Safetensors reader with bounded header parsing, F32/BF16 descriptors, range/shape validation, read-only mapping, and lifetime-safe zero-copy byte views.
- `Qwen3Checkpoint` handles a single `model.safetensors` file or the standard index plus shard set, validates index-to-shard ownership, and checks the current Qwen3 causal-LM tensor names and config-derived shapes. Tied embeddings are checked when both copies are stored.
- `SafetensorsTensor::to_tensor` copies little-endian F32/BF16 data into aligned owned storage. `Qwen3Weights` materializes a validated checkpoint under a shared memory budget and aliases tied `lm_head.weight` to the embedding allocation.
- Tests cover scalar/AVX2 matrix-kernel parity, tensor math, Safetensors parsing/materialization, Qwen3 config, valid/corrupt single-file and sharded checkpoint metadata, budget cleanup, tied-weight aliasing, and the C-only ABI smoke test.

## Not implemented yet

Tokenizer/BPE and chat template, inference model lifecycle, Transformer blocks, RoPE/GQA/attention, LM head execution, sampling, KV cache, streaming/cancellation, AVX2 kernels for remaining ops, thread pool, quantization, JRM, Python bridge, Jarvis integration, CUDA, and model-level benchmark tooling/results (only a synthetic matrix-kernel microbenchmark exists). No official Qwen3 model/tokenizer files are present; the checkpoint tests are synthetic and do not establish compatibility with a real model revision. See [the repository audit](docs/REPOSITORY_AUDIT.md), [model format status](MODEL_FORMAT.md), and [architecture](ARCHITECTURE.md).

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
- Stage C — tensor engine: scalar references plus conditional AVX2/FMA `matmul` and `linear` implemented; SIMD for other operators, model-level benchmarks, and broader numerical validation remain.
- Stage D — Safetensors/config: single-file and indexed shard metadata reader, basic config parser, required Qwen3 tensor-name/shape checks implemented; no official checkpoint has been tested.
- Stage E — weight materialization: validated F32/BF16 checkpoint tensors copy into aligned owning storage under a shared budget; tied embedding/output-head storage is aliased. Tests use synthetic checkpoints only.
- Stages F–G — tokenizer/chat template and Transformer: not started.
- Stage H — real-checkpoint CPU inference: not started; no official model files are present.
- Stage I — AVX2/FMA: initial `matmul`/`linear` paths and scalar parity tests exist; remaining ops and wider validation are pending.
- Stages J–L — KV cache/quantization, streaming/C ABI growth, and app integration: not started.
- Stage M — optional custom CUDA backend: not started.
- Stage N — five native test suites plus an optional synthetic matrix-kernel microbenchmark exist; real-model integration and inference benchmarking remain.
- Stage O — foundation/status documentation exists; final implementation docs remain pending.
