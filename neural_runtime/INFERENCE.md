# Inference Pipeline Status

## Implemented now

The native runtime includes the Stage G reusable Qwen3 decoder layer, the Stage H1 configured full-model path, H2's model/session C ABI, and H5's additive tokenizer/template plus incremental decoded-text C APIs and experimental Python bridge. Model inference and end-to-end text generation have been tested only with isolated synthetic checkpoints; no official Qwen3-0.6B checkpoint is present or validated.

Available native behavior:

- Qwen3 config/checkpoint validation and budgeted F32/BF16 `Qwen3Weights` materialization;
- token embedding lookup, rank-N linear, RMSNorm, residual, Q/K per-head RMSNorm, default RoPE, scaled GQA, causal masking, and SwiGLU MLP;
- `Qwen3Model::forward` over token IDs → every configured layer → final RMSNorm → F32 logits;
- independent fixed-batch model-associated session caches with reset, context limits, and transactional cache updates;
- deterministic single-sequence greedy token-ID generation with lowest-ID tie-breaking and optional EOS;
- runtime/model lifecycle and status through C ABI runtime ABI v1 plus inference API v1, model configuration and capability queries, and caller-owned buffers;
- exact-pinned tokenizer loading, UTF-8 encode/decode, and Qwen3 chat-template rendering through the additive C ABI;
- incremental token-ID generation and UTF-8-safe decoded text chunks with status, EOS/context handling, cancellation, and typed error conversion;
- `neural_runtime/bridge.py` for opt-in Python loading, sessions, logits, greedy IDs, tokenizer/template calls, and decoded text-stream lifecycle.

The C ABI model loader reuses `Qwen3Checkpoint::open`, `Qwen3Weights::load`, and `Qwen3Model` validation. Runtime `model_loaded` becomes true only after the local checkpoint has been materialized and the configured tensor map validated; failures leave it false. One model is loaded per runtime. The Python bridge remains experimental; H3's `NativeBackendAdapter` imports and uses it only when Native is explicitly selected. The Python adapter remains the default and preserves the existing Ollama/Transformers provider path.

H5 connects the Stage F tokenizer/chat-template implementation to the incremental token-ID generator through the C ABI and experimental Python bridge. These APIs validate local assets against the pinned manifest, never substitute or truncate, and decode stream output using replacement semantics while retaining incomplete UTF-8 across token boundaries. The application `NativeBackendAdapter` deliberately does not route `reply(messages, language)` through this experimental path: Python remains default, Native text readiness is fail-closed, and Native selection never falls back or claims a synthetic fixture generated an answer.

See [`API.md`](API.md), [`QWEN3_MODEL.md`](QWEN3_MODEL.md), [`ARCHITECTURE.md`](ARCHITECTURE.md), and [`NUMERICAL_VALIDATION.md`](NUMERICAL_VALIDATION.md) for contracts and limits.

## Synthetic integration coverage

`jarvis_c_api_smoke` compiles a C-only client against the public header and checks runtime ABI, inference API version, caller-buffer behavior, status, and capabilities. `jarvis_c_api_model_tests` creates tiny temporary synthetic Safetensors models and exercises C ABI load/validation, lifecycle/status/config, independent caches, reset, token-ID logits, short-buffer non-advancement, greedy IDs, tokenizer encode/decode/template calls, context errors, and a synthetic generated euro sign split across three token IDs. The Python bridge test writes a separate tiny checkpoint and checks wrappers, batching/cache isolation, token-ID generation lifecycle, pinned local tokenizer/template access, incremental text generation, UTF-8-safe output, cancellation, limits, and typed exception conversion. Synthetic C ABI tokenizer/text tests run only when the supplied local tokenizer assets are configured; generated checkpoints remain in temporary test directories and are never application assets.

The H1 two-layer synthetic model test still compares final logits to an independent scalar C++ reference using `abs(actual-expected) <= 2e-5 + 2e-5*abs(expected)`, checks full-context versus cached execution, and validates generation by independent recomputation. The Stage G fixture checks operation/layer ordering against the pinned Transformers implementation. These tests do not establish official checkpoint compatibility or production numerical accuracy.

## Remaining for official Qwen3-0.6B inference (H5.2 audit)

1. The root app config now points to `qwen3_checkpoint_artifacts.json`, which pins the checkpoint independently to `Qwen/Qwen3-0.6B@c1899de289a04d12100db370d81485cdf75e47ca`, an expected single `model.safetensors` of 1,503,300,328 bytes, and expected SHA-256 `f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b`. The configured `native_model_path` remains empty. The expected digest was not independently confirmed against canonical upstream evidence, and the local checkpoint is absent.
2. Acquire only `config.json` and `model.safetensors` from the exact official repository/revision using the commands in [`QWEN3_MODEL.md`](QWEN3_MODEL.md). Do not add shards/indexes or use another source. The offline Python intake tool checks local filenames, config identity fields, file size, and SHA-256; `jarvis_qwen3_checkpoint_validate` exercises native structural config/tensor validation without materializing weights. Neither tool authenticates provenance, performs inference, or sets the official trust flag. The native loader's general F32/BF16 support does not assert the official stored dtype or hardware execution support.
3. Preserve independent canonical tree/file-identity evidence for both upstream `config.json` and the weight file, then compare the local bytes against it. A local manifest/hash, structural open, or task-supplied expected digest alone is insufficient. Real weight materialization, supported-profile validation, and a pinned numerical reference remain outstanding.
4. Test actual 28-layer inference, resource use, peak process RAM, CPU throughput, and realistic contexts. H5.3.4 records only conditional shape-based storage arithmetic; it is not an official config, runtime measurement, or deployment limit. No official-model run or model-level benchmark has been performed. See [`MEMORY.md`](MEMORY.md) and [`QWEN3_MODEL.md`](QWEN3_MODEL.md).
5. Independently verify every local tokenizer file, especially `tokenizer.json`, against the immutable tokenizer revision. H5.2 computed each local Git blob ID using the Git object formula and checked it against `git hash-object`, but the canonical commit tree was not available to compare. Mirror IDs, local size/SHA values, structural checks, and slow-Transformers/Jinja goldens do not establish all-file immutable provenance.
6. Before Native can answer application text, prove real-checkpoint/tokenizer compatibility and resource/numerical behavior, define production template/decoding/stop behavior, and exercise real Desktop/Web text requests with no fallback. H5 supplies only an experimental C ABI/bridge path. Both trust flags and application readiness remain false; see [`QWEN3_MODEL.md`](QWEN3_MODEL.md), [`TOKENIZER_IMPLEMENTATION.md`](TOKENIZER_IMPLEMENTATION.md), and [`APPLICATION_INTEGRATION.md`](APPLICATION_INTEGRATION.md).

## Numerical and memory contract

The native model uses config values for dimensions, epsilon, theta, head counts, vocabulary, and context. The supported profile remains default unscaled full-head RoPE, full causal attention, and SiLU MLP without attention projection bias. Stored weights may be F32, BF16, or mixed; activations, per-session K/V caches, and logits are F32. Session input, weights, and native temporary/cache tensors use the runtime memory manager where applicable; caller-provided C buffers and Python-owned logits buffers are outside native memory accounting. Accounting is not peak process-RAM measurement.

The library treats loaded weights as read-only and serializes operations on each session handle. `jarvis_c_api_model_tests` exercises overlapping forwards on distinct sessions, serialized same-session forwards, ordered concurrent polls on one generation, cancellation racing a native poll, and child handles after runtime destruction, all with isolated synthetic checkpoints. This validates those API/lifecycle contracts, not official-model concurrency, production load, or throughput. Destroying a model expires its sessions; destroying the runtime expires all children. Handle destruction must not race with an operation on that handle. See [`API.md`](API.md) for exact pointer, buffer, ownership, and thread-safety rules.
