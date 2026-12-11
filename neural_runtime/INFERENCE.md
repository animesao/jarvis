# Inference Pipeline Status

## Implemented now

No LLM inference pipeline is implemented. The current native library can allocate tensors and run a small set of scalar reference operations; `Qwen3Checkpoint` can map and validate synthetic or user-supplied checkpoint metadata, but runtime weights are not materialized or used for a forward pass. There are no token IDs, logits, or text-generation entry point. Runtime status always reports `model_loaded: false`.

## Target Qwen3-0.6B pipeline

The initial model pipeline is expected to consist of:

1. Read the core Qwen3 architecture fields from `config.json` (a partial parser/validator now exists); separately validate tokenizer config and remaining model-directory metadata.
2. Map/read Safetensors metadata and tensor ranges; the current `Qwen3Checkpoint` validates the single-file or indexed-shard layout, required Qwen3 tensor names, and config-derived shapes. It still does not materialize an executable model or connect these weights to inference.
3. Tokenize messages with the official Qwen3 chat template and byte-level BPE data.
4. Prefill the prompt through embeddings and each configured Qwen3 layer, writing K/V states into an owned cache.
5. For each generated token, evaluate only the new position against cached K/V, compute logits, apply repetition/EOS/stop rules and the configured sampler, then decode/stream text.
6. Release per-request cache resources and preserve the loaded model until explicit unload/runtime shutdown.

The supplied user-facing architecture values (hidden 1024, 28 layers, 16 query heads, 8 KV heads, head size 128, vocab 151936, etc.) must be checked against official files and checkpoint tensor shapes before they become executable constants. No official model files are currently checked in or present in the workspace.

## Numerical contract

Every optimized kernel must be checked against a scalar/reference result on small deterministic inputs. Full-context recomputation and cached one-token decode must agree within declared tolerances. BF16/Q8/Q4 error must be measured at operation/logit level, not inferred from smaller checkpoint size.

## Missing from this milestone

Tokenizer config/full model-directory validation, real-checkpoint compatibility tests, runtime model lifecycle, weight materialization, embeddings, Q/K RMSNorm specialization, RoPE, masks, GQA attention, MLP, residual blocks, final normalization, logits, sampling, tokenizer, chat template, KV cache, streaming, and cancellation. The Safetensors reader and `Qwen3Checkpoint` validator are not connected to a Qwen3 inference model. No throughput or model-memory claim is made.
