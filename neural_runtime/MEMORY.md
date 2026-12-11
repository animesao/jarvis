# Memory Management

## Implemented in the foundation

- Tensor allocations use 64-byte aligned storage and are reference-counted so views share one allocation.
- F32 and BF16 occupy 4 and 2 bytes per element, respectively. BF16 access converts to/from F32 with round-to-nearest, ties-to-even.
- `MemoryManager` uses atomic byte accounting and an optional hard budget. A zero limit means no hard cap. Budget failure raises `std::bad_alloc`; C ABI allocation failures are translated to status codes where applicable.
- A tensor's memory-manager reference is retained by its storage, so the manager outlives all allocations charged to it.
- `Qwen3Weights::load()` materializes validated F32/BF16 tensors under one shared manager budget. Tied embeddings use a shared storage alias; `materialized_bytes()` counts owned allocations once.
- `Qwen3DecoderLayer::forward()` borrows those materialized weights; it does not create a full weight copy. Its F32 scratch/output tensors use the shared weights/activation manager. If the input activations carry a manager, it must match the weights' manager so accounting is not silently split.
- Synthetic one-layer tests verify that weights are charged once, tied output-head aliases do not add storage, intermediate allocations respect an exhausted budget, and after a successful call only the weight storage, caller-owned input, and returned output remain live in that manager. For the tiny fixture, the 13 unique tensors use 3,168 bytes with F32 weights or 1,584 bytes with BF16 weights; the F32 input and returned output are 192 bytes each. The tests assert exact post-call live accounting of 3,552 bytes (F32 weights) and 1,968 bytes (BF16 weights), excluding the checkpoint's mmap-backed file bytes.

## Not implemented

The Safetensors reader and Qwen3 checkpoint validator map read-only files and expose zero-copy byte spans; those mapped source-file bytes are not registered with `MemoryManager` or counted as owned tensor storage. There is no pooling, scratch allocator, KV-cache allocator, GPU memory tracking, process RAM sampling, or recorded high-water/peak-memory counter. Tensor output operations inherit the first input's manager when possible; mixed-manager allocation policy is currently intentionally simple and should be revisited before broader use.

The decoder tests' synthetic memory budget checks are not a process-RAM or peak-footprint measurement and do not establish an official Qwen3-0.6B model footprint. There is no full-model memory limit or fixed RAM-consumption claim for Qwen3.
