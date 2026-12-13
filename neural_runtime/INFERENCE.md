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

## Remaining for official Qwen3-0.6B inference

1. Obtain an authorized, exact official checkpoint/config and tokenizer set, then validate real weight materialization and a pinned end-to-end reference comparison. No checkpoint download/substitution is part of H2.
2. Test actual 28-layer inference, resource use, peak process RAM, CPU throughput, and performance under realistic contexts. No such model or benchmark has been run.
3. Validate the supported config profile against the official revision. Passing H2 tensor-map validation alone does not establish repository/revision compatibility.
4. Independently verify every local tokenizer file, especially `tokenizer.json`, against the immutable Hugging Face revision. Current size/SHA manifest, structural checks, resolver metadata for three assets, and slow-Transformers/Jinja goldens do not independently establish full snapshot provenance.
5. Before Native can answer application text, obtain an authorized pinned official checkpoint, verify hashes and real-weight numerical/resource behavior, and exercise real end-to-end Desktop/Web requests with correct template/decoding and no fallback. H5 provides an experimental C ABI/bridge boundary but does not complete those production gates. See [`APPLICATION_INTEGRATION.md`](APPLICATION_INTEGRATION.md).

## Numerical and memory contract

The native model uses config values for dimensions, epsilon, theta, head counts, vocabulary, and context. The supported profile remains default unscaled full-head RoPE, full causal attention, and SiLU MLP without attention projection bias. Stored weights may be F32, BF16, or mixed; activations, per-session K/V caches, and logits are F32. Session input, weights, and native temporary/cache tensors use the runtime memory manager where applicable; caller-provided C buffers and Python-owned logits buffers are outside native memory accounting. Accounting is not peak process-RAM measurement.

The library treats loaded weights as read-only and serializes operations on each session handle. Independent sessions have separate caches, but cross-session parallel execution has not been validated or claimed; current tests cover isolation sequentially, not concurrent inference. Destroying a model expires its sessions; destroying the runtime expires all children. Handle destruction must not race with an operation on that handle. See [`API.md`](API.md) for exact pointer, buffer, ownership, and thread-safety rules.
