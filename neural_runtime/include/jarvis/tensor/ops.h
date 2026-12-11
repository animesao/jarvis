#pragma once

#include "jarvis/api/export.h"
#include "jarvis/tensor/tensor.h"

namespace jarvis::tensor::ops {

// Scalar reference kernels. Elementwise binary operations use NumPy-style
// trailing-axis broadcasting; matrix multiplication accepts rank-2 operands.
// `matmul` dispatches contiguous F32 inputs to AVX2/FMA when this build and CPU
// support it. `matmul_reference` always uses scalar operations for parity tests.
[[nodiscard]] JARVIS_NATIVE_API Tensor matmul(const Tensor& lhs, const Tensor& rhs);
[[nodiscard]] JARVIS_NATIVE_API Tensor matmul_reference(
    const Tensor& lhs, const Tensor& rhs);

// Linear projection with row-major weight [out_features, in_features] and an
// input of rank >= 1 whose last dimension is in_features. All leading
// dimensions are preserved; e.g. [B,S,In] -> [B,S,Out]. F32 activations and
// F32/BF16 weights produce F32 outputs. Contiguous F32 inputs/weights may use
// AVX2/FMA; other layouts and BF16 weights use the stride-aware scalar path.
[[nodiscard]] JARVIS_NATIVE_API Tensor linear(
    const Tensor& weight, const Tensor& input);
[[nodiscard]] JARVIS_NATIVE_API Tensor linear_reference(
    const Tensor& weight, const Tensor& input);

// Token IDs are represented by an F32 rank-2 Tensor because the existing
// Tensor engine has no integer dtype; every value must be finite, integral,
// non-negative and less than the embedding vocabulary size. Embedding weights
// are [vocab, hidden] in F32 or BF16; output is F32 [B,S,hidden].
[[nodiscard]] JARVIS_NATIVE_API Tensor embedding_lookup(
    const Tensor& embedding_weight, const Tensor& token_ids);

[[nodiscard]] JARVIS_NATIVE_API Tensor add(const Tensor& lhs, const Tensor& rhs);
[[nodiscard]] JARVIS_NATIVE_API Tensor residual_add(const Tensor& lhs, const Tensor& rhs);
[[nodiscard]] JARVIS_NATIVE_API Tensor multiply(const Tensor& lhs, const Tensor& rhs);
// Always materializes a fresh contiguous tensor, preserving the input dtype.
[[nodiscard]] JARVIS_NATIVE_API Tensor contiguous_copy(const Tensor& input);
[[nodiscard]] JARVIS_NATIVE_API Tensor scale(const Tensor& input, float factor);
[[nodiscard]] JARVIS_NATIVE_API Tensor silu(const Tensor& input);
[[nodiscard]] JARVIS_NATIVE_API Tensor rms_norm(const Tensor& input, const Tensor& weight, float epsilon);
[[nodiscard]] JARVIS_NATIVE_API Tensor reduce_sum(
    const Tensor& input, std::size_t axis, bool keep_dimensions = false);
[[nodiscard]] JARVIS_NATIVE_API Tensor softmax(const Tensor& input, std::size_t axis);
[[nodiscard]] JARVIS_NATIVE_API double sum(const Tensor& input);

}  // namespace jarvis::tensor::ops
