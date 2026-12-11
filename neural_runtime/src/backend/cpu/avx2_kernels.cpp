#include "matmul_internal.h"

#include <cstddef>

#if defined(JARVIS_AVX2_FMA_COMPILED)
#  include <immintrin.h>
#else
#  define JARVIS_AVX2_FMA_COMPILED 0
#endif

namespace jarvis::backend::cpu::detail {

void matmul_avx2_fma(const float* lhs,
                     const float* rhs,
                     float* output,
                     const std::size_t rows,
                     const std::size_t inner,
                     const std::size_t columns) noexcept {
#if JARVIS_AVX2_FMA_COMPILED
    const std::size_t vector_columns = columns - columns % 8U;
    for (std::size_t row = 0; row < rows; ++row) {
        const float* lhs_row = lhs + row * inner;
        float* output_row = output + row * columns;
        for (std::size_t column = 0; column < vector_columns; column += 8U) {
            __m256 accumulator = _mm256_setzero_ps();
            for (std::size_t index = 0; index < inner; ++index) {
                const __m256 lhs_value = _mm256_set1_ps(lhs_row[index]);
                const __m256 rhs_values = _mm256_loadu_ps(
                    rhs + index * columns + column);
                accumulator = _mm256_fmadd_ps(lhs_value, rhs_values, accumulator);
            }
            _mm256_storeu_ps(output_row + column, accumulator);
        }
        for (std::size_t column = vector_columns; column < columns; ++column) {
            float accumulator = 0.0F;
            for (std::size_t index = 0; index < inner; ++index) {
                accumulator += lhs_row[index] * rhs[index * columns + column];
            }
            output_row[column] = accumulator;
        }
    }
#else
    (void)lhs;
    (void)rhs;
    (void)output;
    (void)rows;
    (void)inner;
    (void)columns;
#endif
}

void linear_avx2_fma(const float* weight,
                     const float* input,
                     float* output,
                     const std::size_t input_rows,
                     const std::size_t output_features,
                     const std::size_t input_features) noexcept {
#if JARVIS_AVX2_FMA_COMPILED
    const std::size_t vector_features = input_features - input_features % 8U;
    for (std::size_t row = 0; row < input_rows; ++row) {
        const float* input_row = input + row * input_features;
        float* output_row = output + row * output_features;
        for (std::size_t output_feature = 0;
             output_feature < output_features;
             ++output_feature) {
            const float* weight_row = weight + output_feature * input_features;
            __m256 vector_accumulator = _mm256_setzero_ps();
            std::size_t input_feature = 0;
            for (; input_feature < vector_features; input_feature += 8U) {
                const __m256 weights = _mm256_loadu_ps(weight_row + input_feature);
                const __m256 inputs = _mm256_loadu_ps(input_row + input_feature);
                vector_accumulator = _mm256_fmadd_ps(weights, inputs, vector_accumulator);
            }
            alignas(32) float lanes[8];
            _mm256_store_ps(lanes, vector_accumulator);
            float accumulator = 0.0F;
            for (const float lane : lanes) {
                accumulator += lane;
            }
            for (; input_feature < input_features; ++input_feature) {
                accumulator += weight_row[input_feature] * input_row[input_feature];
            }
            output_row[output_feature] = accumulator;
        }
    }
#else
    (void)weight;
    (void)input;
    (void)output;
    (void)input_rows;
    (void)output_features;
    (void)input_features;
#endif
}

}  // namespace jarvis::backend::cpu::detail
