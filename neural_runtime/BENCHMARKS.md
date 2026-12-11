# Benchmarks and Performance

## Status

No benchmark executable or inference benchmark exists. No model weights are available, and no load time, RAM footprint, prompt tokens/sec, generation tokens/sec, CPU utilization, KV-cache usage, Q8/Q4 result, or GPU result has been measured. No speedup is claimed.

The scalar unit tests check correctness on tiny deterministic tensors; they are not performance measurements. The current tensor access path favors simple reference semantics, not throughput.

## Planned benchmark protocol

A future benchmark should record CPU model/features, OS, compiler/version, build type, active backend, model revision and dtype, prompt/context lengths, thread count, sampling settings, warm-up policy, repetitions, and variance. Kernel comparisons must use identical inputs and correctness checks. Model loading and inference numbers must come from a real checkpoint and real runtime instrumentation; never populate metrics with estimates or placeholders.
