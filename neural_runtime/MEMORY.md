# Memory Management

## Implemented in the foundation

- Tensor allocations use 64-byte aligned storage and are reference-counted so views share one allocation.
- F32 and BF16 occupy 4 and 2 bytes per element, respectively. BF16 access converts to/from F32 with round-to-nearest, ties-to-even.
- `MemoryManager` uses atomic byte accounting and an optional hard budget. A zero limit means no hard cap. Budget failure raises `std::bad_alloc`; C ABI allocation failures are translated to status codes where applicable.
- A tensor's memory-manager reference is retained by its storage, so the manager outlives all allocations charged to it.
- `Qwen3Weights::load()` materializes validated F32/BF16 tensors under one shared manager budget. Tied embeddings use a shared storage alias; `materialized_bytes()` counts owned allocations once.

## Not implemented

The Safetensors reader and Qwen3 checkpoint validator map read-only files and expose zero-copy byte spans; those mapped source-file bytes are not registered with `MemoryManager` or counted as owned tensor storage. `Qwen3Weights` creates owned copies, but they are not yet used by inference. There is no pooling, temporary scratch allocator, KV-cache allocator, GPU memory tracking, process RAM sampling, OOM recovery strategy, or measured model footprint. Tensor output operations inherit the first input's manager when possible; mixed-manager allocation policy is currently intentionally simple and should be revisited before broader use.

There is no inference model-memory limit or measured RAM claim. No fixed RAM-consumption claim is made for Qwen3.
