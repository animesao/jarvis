# Model Formats and Loader Status

## Safetensors reader — implemented subset

`include/jarvis/model/safetensors.h` and `src/model/safetensors.cpp` provide a single-file, read-only Safetensors reader. It maps the file rather than copying the entire weights blob and returns lifetime-safe byte spans that keep the mapping alive.

The reader currently:

- Parses the 8-byte little-endian header length and bounded JSON header (16 MiB default maximum; configurable). The parser also caps tensor count at 100,000 by default.
- Parses tensor names, `dtype`, `shape`, and `data_offsets`; validates optional string-to-string `__metadata__`.
- Supports `F32` and `BF16`. Other dtypes are rejected explicitly.
- Checks shape/byte-count overflow, required descriptor fields, exact byte length, file bounds, non-overlapping ranges, no gaps, and no unreferenced trailing data.
- Rejects duplicate JSON keys, invalid UTF-8/escapes, malformed or over-deep JSON, truncated files, oversized headers, and configured tensor-count overflow.
- Returns read-only zero-copy `std::span<const std::byte>` slices. A returned tensor view owns the mapping independently from the `SafetensorsFile` reader.

The file format has no built-in tensor checksum. Structural checks are performed, but this reader does not calculate a separate hash. Read-only mmap bytes are not charged to `MemoryManager`; copying a tensor into owned storage uses the manager's budget, and Stage G's one-layer decoder borrows those materialized weights.

## Qwen3 config reader — implemented subset

`Qwen3Config::from_file()` and `Qwen3Config::parse()` read required architecture fields from `config.json`, including `model_type`, `architectures`, hidden/intermediate sizes, layer/head counts, explicit `head_dim`, vocabulary size, RMSNorm epsilon, RoPE theta, maximum positions, activation, embedding tying, and attention bias.

Validation checks the Qwen3 causal-LM architecture, nonzero dimensions, GQA head divisibility, finite positive epsilon/theta, supported `silu` activation, and the initial profile's no-attention-bias constraint. Projection widths are derived from config values (`num_attention_heads * head_dim` and `num_key_value_heads * head_dim`); `hidden_size == num_attention_heads * head_dim` is deliberately **not** assumed. `head_dim` and `attention_bias` are required rather than silently inferred/defaulted.

The config file limit is 16 MiB. Unknown config fields are ignored; tokenizer configuration, special tokens, the full config schema, model revision identity, and checkpoint compatibility are not validated by this parser alone. Stage G explicitly accepts only full-head default unscaled RoPE and non-sliding causal attention; unsupported partial-RoPE, scaling, and sliding-window values are rejected.

## Qwen3 checkpoint metadata validator — implemented subset

`Qwen3Checkpoint::open(directory)` reads `config.json`, then opens either `model.safetensors` or the standard `model.safetensors.index.json` plus its referenced shards. All shard payloads remain read-only mapped; this is a metadata/shape validator, not a conversion into runtime `Tensor` objects or an inference model.

The validator currently:

- Bounds the index file (16 MiB default), shard count (4,096 default), and aggregate tensor count (100,000 default); each shard also uses the Safetensors reader's configured limits.
- Requires an index `weight_map` to map every tensor exactly to its containing shard. It rejects unlisted or missing tensors, duplicate tensors across shards, missing shards, unsafe/non-filename shard paths, and shard symlinks resolving outside the model directory.
- Checks optional `metadata.total_size` against the aggregate mapped Safetensors payload size.
- Requires the current Qwen3 causal-LM weight names and verifies shape dimensions from the parsed config: token embedding, final norm, per-layer input/post-attention norms, Q/K/V/O projections, Q/K norms, gate/up/down MLP projections, and the output head when untied.
- Allows an omitted `lm_head.weight` when `tie_word_embeddings` is true; if a tied head is explicitly stored, requires matching shape, dtype, and bytes to the embedding weight.
- Exposes `contains()`, metadata, shard paths, and lifetime-safe tensor byte views for validated weights.

Only `F32` and `BF16` are accepted because the underlying Safetensors reader supports only those dtypes. The validator assumes the standard Qwen3 `Qwen3ForCausalLM` parameter layout and rejects extra tensor names; tokenizer files, model revision identity, and architecture revisions are not validated. Config parsing rejects unsupported RoPE/sliding-window profiles but does not validate the complete Hugging Face config schema. No official Qwen3 config or checkpoint is present in the workspace, so tests use small synthetic files and do not establish real-checkpoint compatibility.

## Owning weight materialization — implemented subset

`SafetensorsTensor::to_tensor()` copies one validated F32/BF16 little-endian payload into a 64-byte-aligned `Tensor`, preserving its dtype and converting byte order on big-endian hosts. `Qwen3Weights::load()` materializes a validated single-file or sharded `Qwen3Checkpoint` into an owning tensor map under one shared `MemoryManager` budget. When embeddings are tied, `lm_head.weight` aliases the embedding storage instead of consuming another allocation. `materialized_bytes()` reports owned tensor bytes, and a failed budget allocation releases any partial materialization during stack unwinding.

`Qwen3Model` composes the full configured embedding → decoder-layer stack → final norm → LM head path, and exposes token-ID forward, incremental cache, and deterministic greedy generation APIs. The standalone `Qwen3DecoderLayer` also consumes these weights by reference for one layer, so it does not rematerialize or copy the full checkpoint. Mapped source-file bytes are outside the manager's accounting.

## Current compatibility and provenance gates

- No official Qwen3-0.6B files are present in the current workspace, and the canonical pinned Hugging Face revision/tree has not been independently verified here. Existing checkpoint, full-model, and generation tests use temporary synthetic files and weights; they do not establish real-checkpoint compatibility or inference.
- `Qwen3Config` parses the implemented Qwen3 field subset and rejects unsupported attention/RoPE profiles; unknown extra JSON fields are ignored rather than certified. The exact official config must still be inspected and compared field by field.
- The Safetensors reader accepts only F32 and BF16. Synthetic full-model BF16 tests cover reader, materialization, mixed operations, cache and greedy generation, but do not establish the official artifact's dtype or behavior on its real tensors. F16 and quantized dtypes remain unsupported.
- Native application text readiness remains separately gated on independent tokenizer and official-checkpoint provenance plus application integration. The default backend and empty `native_model_path` are unchanged.
- JRM is not specified or implemented.

The shared parser accepts integer and finite decimal/exponent JSON numbers; Safetensors shape/offset fields and index `metadata.total_size` are required to be unsigned integers, and Safetensors metadata values must be strings. Synthetic valid/corrupt fixtures pass, but no real-model integration test has run.

## Jarvis Model Format (JRM)

JRM is not specified or implemented. Design should begin only after the Safetensors model loader and a real-model baseline work. Before conversion is offered, define a versioned header, architecture/config metadata, tensor table, dtypes/quantization descriptors, checksums, alignment, endian policy, compatibility rules, and corruption tests. Conversion must preserve the source and support a round-trip/verification path. No checkpoint is converted or replaced in this milestone.
