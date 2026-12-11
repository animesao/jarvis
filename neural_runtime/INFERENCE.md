# Inference Pipeline Status

## Implemented now

The native runtime has a **Stage G, independently callable Qwen3 decoder-layer API**, but it is not a complete model inference pipeline.

Available building blocks include:

- Qwen3 config/checkpoint validation and budgeted F32/BF16 `Qwen3Weights` materialization;
- tensor embedding lookup, rank-N linear, RMSNorm, residual, and copy operations;
- Q/K per-head RMSNorm, Qwen3 default RoPE, scaled GQA, causal/key-padding masking, and SwiGLU MLP;
- `Qwen3DecoderLayer::forward` for one configured layer over caller-provided F32 hidden states `[B,S,H]`, borrowing the selected layer's actual checkpoint-named weights;
- a pinned Hugging Face eager-reference JSON fixture and synthetic F32/BF16 one-layer checkpoint tests.

The separate Stage F tokenizer and chat-template renderer remain implemented and unchanged. These pieces are not joined into a model input pipeline. Runtime status still reports `model_loaded: false`; Stage G did not change the C ABI.

See [`TRANSFORMER.md`](TRANSFORMER.md), [`ATTENTION.md`](ATTENTION.md), and [`NUMERICAL_VALIDATION.md`](NUMERICAL_VALIDATION.md) for exact API, scope, reference, and tolerance details.

## Still required for full Qwen3-0.6B inference

1. Validate and run an **official** Qwen3-0.6B config/checkpoint revision, including real checkpoint loading and a pinned end-to-end reference comparison. Current checkpoint and decoder tests use synthetic files/weights only.
2. Add the top-level model path: token IDs to embeddings, all configured decoder layers, final `model.norm`, `lm_head`, and logits. Stage G's decoder-layer API is callable but does not implement the layer stack.
3. Add an explicit loaded-model lifecycle, unload/resource ownership, and model status contract; do not set `model_loaded` until that lifecycle is implemented and tested.
4. Add KV-cache allocation/ownership and one-token cached decoding, with parity against full-context recomputation.
5. Add sampler/EOS/stop handling and tokenizer decoding, then define streaming/cancellation semantics.
6. Only after a working official-checkpoint baseline, define CPU performance goals, memory peak measurement, and optimized kernels.
7. Add a C ABI inference API only after lifecycle, error, cancellation, buffer ownership, and thread-safety contracts are designed.
8. Integrate the stable C ABI into Python/desktop/web only in a separately authorized milestone; preserve the existing legacy Python inference route until that work is accepted.

## Numerical and architectural contract

Use config values as the only source for dimensions, epsilon, theta, head counts, and maximum positions. The current native profile accepts default unscaled full-head RoPE, full causal attention, and SiLU MLP with no attention projection bias. Unsupported architecture/RoPE settings are rejected rather than guessed. Weights may be F32 or BF16; Stage G activations are F32.

The checked-in synthetic fixture compares C++ intermediates and one complete layer against Transformers 4.52.4 at a pinned commit with declared tolerances. It is not an official-checkpoint, 28-layer, logit, generation, KV-cache, or throughput validation. The small-model test's memory-accounting assertions are not a process-RAM or peak-memory measurement.

## Explicit non-goals for Stage G

Full 28-layer execution, top-level model embeddings, final norm/LM head, logits, generation, KV cache, streaming, C ABI inference, Python/app integration, quantization, CUDA, and model-level performance optimization remain out of scope. See the current Stage H plan above for the next official-checkpoint milestone.
