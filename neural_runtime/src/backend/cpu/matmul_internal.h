#pragma once

#include <cstddef>

namespace jarvis::backend::cpu::detail {

// Built in an ISA-specific translation unit. The caller must first verify
// avx2_fma_kernels_available() and pass contiguous F32 matrices. The output is
// contiguous F32 storage. Dimensions and storage bounds are validated by the
// public tensor operations before reaching these kernels.
void matmul_avx2_fma(const float* lhs,
                     const float* rhs,
                     float* output,
                     std::size_t rows,
                     std::size_t inner,
                     std::size_t columns) noexcept;

void linear_avx2_fma(const float* weight,
                     const float* input,
                     float* output,
                     std::size_t input_rows,
                     std::size_t output_features,
                     std::size_t input_features) noexcept;

}  // namespace jarvis::backend::cpu::detail
