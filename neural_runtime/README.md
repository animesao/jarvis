# J.A.R.V.I.S. Native Runtime

`neural_runtime/` is the C++20 library for in-process Qwen3 inference. Stage F provides a pinned tokenizer and chat-template renderer; Stage G provides reusable tensor/Transformer operations and a standalone decoder layer; Stage H1 adds configured full-model execution, per-layer KV caching, and deterministic greedy token-ID generation; Stage H2 adds a versioned C ABI model/session boundary and an experimental Python `ctypes` bridge; Stage H3 integrates Native behind explicit application selection; Stage H4 adds incremental token-ID generation, cooperative cancellation, lifecycle diagnostics, and concurrency contracts; Stage H5 adds tokenizer/template C ABI calls and experimental incremental decoded-text streaming. H5.1 closes Debug/Release/sanitizer validation; H5.2 adds a separate checkpoint artifact lock and offline file/native-structure intake tools. Neither stage enables production Native text: canonical tokenizer provenance and checkpoint evidence remain unverified, no official checkpoint is present, and native trust flags remain false. Native tests and benchmarks use isolated deterministic synthetic checkpoints only.

## Implemented

- CMake shared library (`jarvis_native`) and versioned C ABI v1 for runtime create/destroy, status, and per-runtime errors. Stage G did not change the C ABI.
- 64-byte aligned, reference-counted F32/BF16 tensor storage, views, scalar tensor operations, and conditional AVX2/FMA fast paths for eligible contiguous F32 `matmul`/`linear` calls.
- CPU/OS feature detection, bounded Safetensors parsing, Qwen3 config/checkpoint metadata validation, and budgeted F32/BF16 weight materialization with tied embedding/output-head aliasing.
- **Stage F tokenizer and template:** pinned `Qwen/Qwen3-0.6B@c1899de289a04d12100db370d81485cdf75e47ca`, Unicode 14.0 NFC/UTF-8, exact Split + ByteLevel pre-tokenizer, 151,387 ranked BPE merges, special-token metadata, decode behavior, and deterministic prompt rendering. Tokenizer asset files remain ignored under `models/qwen3/tokenizer/`.
- **Stage G operations:** embedding lookup, rank-N linear projections, RMSNorm (including per-head Q/K), Qwen3 rotate-half RoPE, grouped-query attention, stable causal/key-padding softmax, output projection, residual addition, and SwiGLU MLP. These reuse the existing Tensor Engine and `Qwen3Weights`; no second tensor framework or full weight copy is introduced.
- **Stage G decoder API:** `Qwen3DecoderLayer::forward` executes one configured layer on caller-provided F32 `[B,S,H]` hidden states, using the actual `model.layers.{i}.*` checkpoint names and F32/BF16 weights. Dimensions and limits come from `Qwen3Config`; unsupported config/RoPE profiles are rejected.
- **Stage H1 full-model API:** `Qwen3Model::forward` runs embeddings, every configured layer, final RMSNorm, and the LM head; `Qwen3KVCache` retains per-layer F32 K/V; `generate_greedy` provides deterministic single-sequence argmax with optional EOS. F32, BF16, and per-tensor mixed weights are supported; activations/logits remain F32.
- **Stage H2 C ABI:** keeps runtime ABI v1 and adds inference API v1, with opaque runtime/model/session handles, validated local model load/unload/status/config, capability queries, independent session caches/reset, token-ID forward/F32 logits, and stateless greedy token-ID generation. C++ exceptions are converted to status codes and caller-owned buffers are documented.
- **Stage H2 Python boundary:** `neural_runtime/bridge.py` is a standard-library `ctypes` bridge that converts statuses to typed exceptions. H5 adds tokenizer/template and decoded-text calls; the current application uses this bridge as its only inference path, with text readiness still gated on independent evidence.
- **Stage H4 incremental generation:** `Qwen3TokenGenerator` emits one token per pull, reuses a request-private KV cache, includes EOS, enforces context limits, and discards private state on completion, cancellation, failure, or observed expiry. Default options remain deterministic greedy; the experimental C++ API also supports seeded temperature/top-k/top-p sampling. `Qwen3GreedyGenerator` remains a source-compatible alias. The C ABI now exposes sampling through `jarvis_text_generation_options` (additive extension; see `API.md`); the application path still uses greedy decoding.
- **Stage H4 C/Python/application boundary:** C handles expose create/next/cancel/status/destroy. `Qwen3Model.begin_generation()` returns a pull iterator; `NativeBackendAdapter` and `JarvisBrain` retain explicit request-scoped token-ID developer APIs.
- **Stage H5 tokenizer/text boundary:** additive C APIs load the pinned local tokenizer, render the pinned chat template, encode/decode, and stream generated IDs as UTF-8 chunks with cancellation/status. The current `NativeBackendAdapter.reply()` uses this path only when all independent provenance/checkpoint gates pass; no such real-model application request has been verified yet.
- **Stage H4 reliability:** memory high-water/allocation-failure counters and handle counts are surfaced through C/runtime status and `BackendStatus.runtime_diagnostics`. Independent sessions and same-handle serialization are defined and covered by concurrent tests; same-handle destruction during an operation remains unsupported.
- Checked-in deterministic Stage G numerical fixtures and offline H1–H5 synthetic integration tests. None is official checkpoint validation.

See [`TRANSFORMER.md`](TRANSFORMER.md), [`ATTENTION.md`](ATTENTION.md), [`QWEN3_MODEL.md`](QWEN3_MODEL.md), and [`NUMERICAL_VALIDATION.md`](NUMERICAL_VALIDATION.md) for APIs, mapping, masking, provenance, tolerances, and limitations.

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

The strict CMake option requires the four pinned tokenizer assets. With it off and assets absent, the asset-backed tokenizer integration test is reported as skipped. The C++ library has no Python, PyTorch, or Transformers runtime dependency. If CMake finds a Python interpreter, CTest also runs the standard-library bridge tests against the just-built shared library. See [`BUILD.md`](BUILD.md).

## Benchmarks

`-DJARVIS_BUILD_BENCHMARKS=ON` builds the matrix-kernel and asset-backed tokenizer tools and, when Python is found, the H4 synthetic runtime benchmark target `jarvis_qwen3_runtime_benchmark`. The H4 script separately measures runtime/model initialization, session creation, prompt prefill, cached-token forward, zero-token generation/poll overhead, Python bridge calls, and accounted tensor-memory counters. It never uses official weights or extrapolates to production. See [`BENCHMARKS.md`](BENCHMARKS.md).

## Stage tracking

- Stages A–E — repository audit and native foundation, tensor kernels, checkpoint metadata, and weight materialization: implemented with documented limits; official **weights** have not been validated.
- Stage F — pinned Qwen3-0.6B tokenizer and deterministic chat-template renderer: implemented and checked against local official tokenizer assets plus independent ID/decode and prompt-byte fixtures.
- **Stage G — native Transformer math operations and an independently callable single Qwen3 decoder layer: implemented and tested against pinned reference fixtures using synthetic weights.** No official checkpoint has been validated.
- **Stage H1 — synthetic full-model execution, final norm/logits, per-layer KV cache, and deterministic greedy generation: implemented and tested using a two-layer synthetic checkpoint and an independent scalar reference.** This is not official-checkpoint or real-model validation.
- **Stage H2 — versioned C ABI model/session lifecycle plus an experimental Python token-ID bridge:** implemented and synthetically tested. It does not validate official weights, production compatibility, or decoded text generation.
- **Stage H3 — shared application backend contract and Native adapter:** initially integrated behind explicit selection. The current migration makes Native the only application inference backend; the Python adapter is not selected by `brain.py`.
- **Stage H4 — incremental token-ID generation, cooperative request cancellation, runtime diagnostics, concurrency guarantees/tests, Python/application orchestration, and synthetic benchmarks:** implemented and tested.
- **Stage H5 — exact-pinned tokenizer/template C ABI, bridge bindings, and incremental UTF-8 text stream over generated token IDs:** implemented and tested with isolated synthetic checkpoints plus local asset/reference-golden tests. Independent immutable-revision asset provenance and official-checkpoint validation are still outstanding.
- Later work — authorized official-checkpoint CPU validation, production/model-level performance validation, sampled generation through the C ABI/bridge/application, and CUDA: not established by H5. An experimental C++-only sampler is covered by synthetic tests; it is not exposed to the application and does not enable model readiness. Bounded UTF-8 text stop sequences are implemented in the C ABI/bridge/application config; they do not enable model readiness.

## Deliberate boundaries

The configured embedding-to-logits path, per-layer KV cache, local model lifecycle, versioned C inference API, Python token-ID/tokenizer/text bridge, deterministic greedy generation, incremental token-ID/text streaming, cooperative cancellation, and exact UTF-8 stop-sequence filtering are implemented and tested with synthetic weights and local tokenizer fixtures. A C++-only seeded sampler is also tested synthetically; it is not exposed by the C ABI, bridge, or application. The application now selects only the Native adapter in `brain.py`; its text path is wired but remains unavailable until provenance and official-checkpoint gates pass. No official Qwen3-0.6B checkpoint or configured tokenizer/model path is present or validated. Application-level sampled generation, quantization, CUDA, and production/model-level performance remain unvalidated or out of scope.
