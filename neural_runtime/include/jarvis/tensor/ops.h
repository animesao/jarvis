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

// Linear projection with row-major weight [out_features, in_features] and
// input [in_features] or [rows, in_features]. The returned shape is [out] or
// [rows, out]. Contiguous F32 inputs may use AVX2/FMA; all other cases use the
// scalar reference path.
[[nodiscard]] JARVIS_NATIVE_API Tensor linear(
    const Tensor& weight, const Tensor& input);
[[nodiscard]] JARVIS_NATIVE_API Tensor linear_reference(
    const Tensor& weight, const Tensor& input);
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
