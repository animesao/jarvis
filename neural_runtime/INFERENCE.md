# Inference Pipeline Status

## Implemented now

No LLM forward or generation pipeline is implemented. `Qwen3Checkpoint` validates checkpoint metadata, and `Qwen3Weights::load` can copy supported F32/BF16 tensors into aligned owned storage under a `MemoryManager` budget (including tied-head aliasing). Those tensors are not yet used in a forward pass. There are no token IDs, logits, model lifecycle, or text-generation entry point. Runtime status always reports `model_loaded: false`.

## Target Qwen3-0.6B pipeline

The initial model pipeline is expected to consist of:

1. Read the core Qwen3 architecture fields from `config.json` (a partial parser/validator now exists); separately validate tokenizer config and remaining model-directory metadata.
2. Map/read Safetensors metadata and tensor ranges; `Qwen3Checkpoint` validates the single-file or indexed-shard layout, required tensor names, and config-derived shapes. `Qwen3Weights` can materialize F32/BF16 tensor storage within a memory budget, but the weights are not yet connected to inference.
3. Tokenize messages with the official Qwen3 chat template and byte-level BPE data.
4. Prefill the prompt through embeddings and each configured Qwen3 layer, writing K/V states into an owned cache.
5. For each generated token, evaluate only the new position against cached K/V, compute logits, apply repetition/EOS/stop rules and the configured sampler, then decode/stream text.
6. Release per-request cache resources and preserve the loaded model until explicit unload/runtime shutdown.

The supplied user-facing architecture values (hidden 1024, 28 layers, 16 query heads, 8 KV heads, head size 128, vocab 151936, etc.) must be checked against official files and checkpoint tensor shapes before they become executable constants. No official model files are currently checked in or present in the workspace.

## Numerical contract

Every optimized kernel must be checked against a scalar/reference result on small deterministic inputs. Full-context recomputation and cached one-token decode must agree within declared tolerances. BF16/Q8/Q4 error must be measured at operation/logit level, not inferred from smaller checkpoint size.

## Missing from this milestone

Tokenizer config/full model-directory validation, official-checkpoint compatibility tests, runtime model lifecycle, embedding lookup, Q/K RMSNorm specialization, RoPE, masks, GQA attention, MLP, residual blocks, final normalization, logits, sampling, tokenizer, chat template, KV cache, streaming, and cancellation. The materialized `Qwen3Weights` are not connected to a Qwen3 forward pass. No throughput or model-memory claim is made.
