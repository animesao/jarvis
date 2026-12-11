# J.A.R.V.I.S. Native Runtime

`neural_runtime/` is an isolated C++20 library for future in-process Qwen3 inference. It does not connect to the Python voice, desktop, or web layers. Stage F provides a pinned tokenizer and chat-template renderer. Stage G adds reusable tensor/Transformer operations and one independently callable Qwen3 decoder layer, but **the complete model cannot yet produce answers**; runtime status remains `model_loaded: false`.

## Implemented

- CMake shared library (`jarvis_native`) and versioned C ABI v1 for runtime create/destroy, status, and per-runtime errors. Stage G did not change the C ABI.
- 64-byte aligned, reference-counted F32/BF16 tensor storage, views, scalar tensor operations, and conditional AVX2/FMA fast paths for eligible contiguous F32 `matmul`/`linear` calls.
- CPU/OS feature detection, bounded Safetensors parsing, Qwen3 config/checkpoint metadata validation, and budgeted F32/BF16 weight materialization with tied embedding/output-head aliasing.
- **Stage F tokenizer and template:** pinned `Qwen/Qwen3-0.6B@c1899de289a04d12100db370d81485cdf75e47ca`, Unicode 14.0 NFC/UTF-8, exact Split + ByteLevel pre-tokenizer, 151,387 ranked BPE merges, special-token metadata, decode behavior, and deterministic prompt rendering. Tokenizer asset files remain ignored under `models/qwen3/tokenizer/`.
- **Stage G operations:** embedding lookup, rank-N linear projections, RMSNorm (including per-head Q/K), Qwen3 rotate-half RoPE, grouped-query attention, stable causal/key-padding softmax, output projection, residual addition, and SwiGLU MLP. These reuse the existing Tensor Engine and `Qwen3Weights`; no second tensor framework or full weight copy is introduced.
- **Stage G decoder API:** `Qwen3DecoderLayer::forward` executes one configured layer on caller-provided F32 `[B,S,H]` hidden states, using the actual `model.layers.{i}.*` checkpoint names and F32/BF16 weights. Dimensions and limits come from `Qwen3Config`; unsupported config/RoPE profiles are rejected.
- A checked-in deterministic operation and layer fixture generated from pinned Hugging Face Transformers 4.52.4, plus offline C++ reference and API-edge tests. The fixture uses tiny synthetic weights; it is not official checkpoint validation.

See [`TRANSFORMER.md`](TRANSFORMER.md), [`ATTENTION.md`](ATTENTION.md), and [`NUMERICAL_VALIDATION.md`](NUMERICAL_VALIDATION.md) for APIs, masking, provenance, tolerances, and limitations.

## Build and verify

Requirements: CMake 3.20+, C++20 compiler, and C compiler. No third-party library is fetched or linked by the native build.

```sh
python3 tools/download_qwen3_tokenizer.py
cmake -S neural_runtime -B neural_runtime/build \
  -DCMAKE_BUILD_TYPE=Release \
  -DJARVIS_REQUIRE_QWEN3_TOKENIZER_ASSETS=ON
cmake --build neural_runtime/build --parallel
ctest --test-dir neural_runtime/build --output-on-failure
```

The strict CMake option requires the four pinned tokenizer assets. With it off and assets absent, the asset-backed tokenizer integration test is reported as skipped. The numerical fixture is checked in; native builds do not need Python, PyTorch, or Transformers. See [`BUILD.md`](BUILD.md).

## Benchmarks

`-DJARVIS_BUILD_BENCHMARKS=ON` builds the existing synthetic matrix-kernel benchmark and the asset-backed tokenizer benchmark. Neither is a Transformer/model-inference benchmark. No Stage G decoder performance measurement has been made. See [`BENCHMARKS.md`](BENCHMARKS.md).

## Stage tracking

- Stages A–E — repository audit and native foundation, tensor kernels, checkpoint metadata, and weight materialization: implemented with documented limits; official **weights** have not been validated.
- Stage F — pinned Qwen3-0.6B tokenizer and deterministic chat-template renderer: implemented and checked against local official tokenizer assets plus independent ID/decode and prompt-byte fixtures.
- **Stage G — native Transformer math operations and an independently callable single Qwen3 decoder layer: implemented and tested against pinned reference fixtures using synthetic weights.** No official checkpoint, full 28-layer execution, logits, generation, or model-level performance validation has occurred.
- **Stage H — official real-checkpoint CPU validation and top-level model execution:** next. It must establish checkpoint compatibility and reference outputs before any production inference claim.
- Later stages — KV cache, quantization, full C ABI inference, streaming, app integration, further CPU optimization, and CUDA: not started/out of scope here.

## Deliberate boundaries

No full configured layer stack, top-level embedding-to-logits pipeline, final normalization/LM head, generation, sampling, KV cache, streaming, cancellation, model lifecycle, C ABI inference, Python bridge, desktop/web integration, quantization, CUDA, or model-level benchmark is implemented. The existing legacy Python inference route remains unchanged. `Qwen3Checkpoint` and `Qwen3Weights` tests use synthetic checkpoint files; no official Qwen3-0.6B weight checkpoint is present or validated.
