#pragma once

#include "jarvis/api/export.h"
#include "jarvis/tensor/tensor.h"

namespace jarvis::tensor::ops {

// Scalar reference kernels. Elementwise binary operations use NumPy-style
// trailing-axis broadcasting; matrix multiplication currently accepts rank-2
// operands only.
[[nodiscard]] JARVIS_NATIVE_API Tensor matmul(const Tensor& lhs, const Tensor& rhs);
[[nodiscard]] JARVIS_NATIVE_API Tensor add(const Tensor& lhs, const Tensor& rhs);
[[nodiscard]] JARVIS_NATIVE_API Tensor multiply(const Tensor& lhs, const Tensor& rhs);
[[nodiscard]] JARVIS_NATIVE_API Tensor scale(const Tensor& input, float factor);
[[nodiscard]] JARVIS_NATIVE_API Tensor silu(const Tensor& input);
[[nodiscard]] JARVIS_NATIVE_API Tensor rms_norm(const Tensor& input, const Tensor& weight, float epsilon);
[[nodiscard]] JARVIS_NATIVE_API Tensor reduce_sum(
    const Tensor& input, std::size_t axis, bool keep_dimensions = false);
[[nodiscard]] JARVIS_NATIVE_API Tensor softmax(const Tensor& input, std::size_t axis);
[[nodiscard]] JARVIS_NATIVE_API double sum(const Tensor& input);

}  // namespace jarvis::tensor::ops
