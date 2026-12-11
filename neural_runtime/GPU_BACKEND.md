# GPU Backend

## Status: not implemented

There are no CUDA sources, CUDA build options, device detection, allocations, kernels, transfers, offloading, GPU KV cache, or GPU benchmarks in this milestone. CPU scalar is the only active backend. CUDA is not required by the current CMake project.

A later GPU milestone must use custom kernels and optional CUDA Toolkit integration only; no cuBLAS, cuDNN, TensorRT, or other inference/linear algebra runtime may perform the model computation. It must preserve CPU fallback, report incompatibility explicitly, and be tested against the scalar reference on supported hardware. No GTX 1070 performance or compatibility claim is made.
