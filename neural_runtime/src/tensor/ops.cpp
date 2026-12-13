#include "jarvis/tensor/ops.h"

#include "jarvis/backend/cpu/cpu_features.h"
#include "../backend/cpu/matmul_internal.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace jarvis::tensor::ops {
namespace {

std::shared_ptr<memory::MemoryManager> output_memory(const Tensor& lhs,
                                                     const Tensor* rhs = nullptr) {
    auto manager = lhs.memory_manager();
    if (!manager && rhs != nullptr) {
        manager = rhs->memory_manager();
    }
    return manager;
}

void require_valid(const Tensor& tensor, const char* name) {
    if (!tensor.valid()) {
        throw std::invalid_argument(std::string(name) + " tensor is not initialized");
    }
}

std::size_t dimension_product(const std::vector<std::size_t>& shape,
                              const std::size_t begin,
                              const std::size_t end) {
    std::size_t result = 1;
    for (std::size_t axis = begin; axis < end; ++axis) {
        if (shape[axis] == 0) {
            return 0;
        }
        if (result > std::numeric_limits<std::size_t>::max() / shape[axis]) {
            throw std::overflow_error("tensor operation dimension product overflows size_t");
        }
        result *= shape[axis];
    }
    return result;
}

std::vector<std::size_t> broadcast_shape(const Tensor& lhs, const Tensor& rhs) {
    const std::size_t rank = std::max(lhs.rank(), rhs.rank());
    std::vector<std::size_t> result(rank, 1);
    const std::size_t lhs_offset = rank - lhs.rank();
    const std::size_t rhs_offset = rank - rhs.rank();
    for (std::size_t axis = 0; axis < rank; ++axis) {
        const std::size_t lhs_dim = axis < lhs_offset ? 1 : lhs.shape()[axis - lhs_offset];
        const std::size_t rhs_dim = axis < rhs_offset ? 1 : rhs.shape()[axis - rhs_offset];
        if (lhs_dim == rhs_dim) {
            result[axis] = lhs_dim;
        } else if (lhs_dim == 1) {
            result[axis] = rhs_dim;
        } else if (rhs_dim == 1) {
            result[axis] = lhs_dim;
        } else {
            throw std::invalid_argument("elementwise operands are not broadcast-compatible");
        }
    }
    return result;
}

std::size_t broadcast_logical_index(const std::size_t output_index,
                                    const std::vector<std::size_t>& output_shape,
                                    const std::vector<std::size_t>& input_shape) {
    const std::size_t rank_offset = output_shape.size() - input_shape.size();
    std::size_t remaining = output_index;
    std::size_t input_index = 0;
    std::size_t input_stride = 1;
    for (std::size_t axis = output_shape.size(); axis > 0; --axis) {
        const std::size_t output_axis = axis - 1;
        const std::size_t output_dim = output_shape[output_axis];
        const std::size_t coordinate = remaining % output_dim;
        remaining /= output_dim;
        if (output_axis >= rank_offset) {
            const std::size_t input_axis = output_axis - rank_offset;
            const std::size_t input_dim = input_shape[input_axis];
            if (input_dim != 1) {
                input_index += coordinate * input_stride;
            }
            if (input_dim != 0 &&
                input_stride > std::numeric_limits<std::size_t>::max() / input_dim) {
                throw std::overflow_error("broadcast input stride overflows size_t");
            }
            input_stride *= input_dim;
        }
    }
    return input_index;
}

template <typename BinaryOperation>
Tensor broadcast_binary(const Tensor& lhs,
                        const Tensor& rhs,
                        BinaryOperation operation) {
    require_valid(lhs, "left-hand");
    require_valid(rhs, "right-hand");
    const std::vector<std::size_t> shape = broadcast_shape(lhs, rhs);
    Tensor result = Tensor::allocate(shape, DataType::F32, output_memory(lhs, &rhs));
    for (std::size_t index = 0; index < result.element_count(); ++index) {
        const std::size_t lhs_index = broadcast_logical_index(index, shape, lhs.shape());
        const std::size_t rhs_index = broadcast_logical_index(index, shape, rhs.shape());
        result.set(index, operation(lhs.get(lhs_index), rhs.get(rhs_index)));
    }
    return result;
}

}  // namespace

Tensor matmul(const Tensor& lhs, const Tensor& rhs) {
    require_valid(lhs, "left-hand");
    require_valid(rhs, "right-hand");
    if (lhs.rank() != 2 || rhs.rank() != 2) {
        throw std::invalid_argument("matmul currently requires rank-2 tensors");
    }
    if (lhs.shape()[1] != rhs.shape()[0]) {
        throw std::invalid_argument("matmul inner dimensions do not match");
    }

    const std::size_t rows = lhs.shape()[0];
    const std::size_t inner = lhs.shape()[1];
    const std::size_t columns = rhs.shape()[1];
    if (lhs.type() == DataType::F32 && rhs.type() == DataType::F32 &&
        lhs.is_contiguous() && rhs.is_contiguous() && rows != 0 && inner != 0 &&
        columns >= 8 && backend::cpu::avx2_fma_kernels_available()) {
        Tensor result = Tensor::allocate({rows, columns}, DataType::F32,
                                         output_memory(lhs, &rhs));
        backend::cpu::detail::matmul_avx2_fma(
            static_cast<const float*>(lhs.data()),
            static_cast<const float*>(rhs.data()),
            static_cast<float*>(result.data()), rows, inner, columns);
        return result;
    }
    return matmul_reference(lhs, rhs);
}

Tensor matmul_reference(const Tensor& lhs, const Tensor& rhs) {
    require_valid(lhs, "left-hand");
    require_valid(rhs, "right-hand");
    if (lhs.rank() != 2 || rhs.rank() != 2) {
        throw std::invalid_argument("matmul currently requires rank-2 tensors");
    }
    if (lhs.shape()[1] != rhs.shape()[0]) {
        throw std::invalid_argument("matmul inner dimensions do not match");
    }

    const std::size_t rows = lhs.shape()[0];
    const std::size_t inner = lhs.shape()[1];
    const std::size_t columns = rhs.shape()[1];
    Tensor result = Tensor::allocate({rows, columns}, DataType::F32,
                                     output_memory(lhs, &rhs));
    if (lhs.type() == DataType::F32 && rhs.type() == DataType::F32 &&
        lhs.is_contiguous() && rhs.is_contiguous()) {
        if (rows == 0 || columns == 0 || inner == 0) {
            return result;
        }
        const auto* lhs_data = static_cast<const float*>(lhs.data());
        const auto* rhs_data = static_cast<const float*>(rhs.data());
        auto* result_data = static_cast<float*>(result.data());
        for (std::size_t row = 0; row < rows; ++row) {
            for (std::size_t column = 0; column < columns; ++column) {
                float accumulator = 0.0F;
                for (std::size_t index = 0; index < inner; ++index) {
                    accumulator += lhs_data[row * inner + index] *
                                   rhs_data[index * columns + column];
                }
                result_data[row * columns + column] = accumulator;
            }
        }
        return result;
    }
    for (std::size_t row = 0; row < rows; ++row) {
        for (std::size_t column = 0; column < columns; ++column) {
            float accumulator = 0.0F;
            for (std::size_t index = 0; index < inner; ++index) {
                accumulator += lhs.get(row * inner + index) *
                               rhs.get(index * columns + column);
            }
            result.set(row * columns + column, accumulator);
        }
    }
    return result;
}

Tensor linear(const Tensor& weight, const Tensor& input) {
    require_valid(weight, "weight");
    require_valid(input, "input");
    if (weight.rank() != 2 || input.rank() == 0) {
        throw std::invalid_argument("linear expects rank-2 weights and input rank at least one");
    }
    const std::size_t output_features = weight.shape()[0];
    const std::size_t input_features = weight.shape()[1];
    if (input.shape().back() != input_features) {
        throw std::invalid_argument("linear input width does not match weight input dimension");
    }
    const std::size_t input_rows = dimension_product(input.shape(), 0, input.rank() - 1);
    if (weight.type() == DataType::F32 && input.type() == DataType::F32 &&
        weight.is_contiguous() && input.is_contiguous() && input_rows != 0 &&
        output_features != 0 && input_features >= 8 &&
        backend::cpu::avx2_fma_kernels_available()) {
        std::vector<std::size_t> result_shape = input.shape();
        result_shape.back() = output_features;
        Tensor result = Tensor::allocate(std::move(result_shape), DataType::F32,
                                         output_memory(weight, &input));
        backend::cpu::detail::linear_avx2_fma(
            static_cast<const float*>(weight.data()),
            static_cast<const float*>(input.data()),
            static_cast<float*>(result.data()), input_rows, output_features,
            input_features);
        return result;
    }
    return linear_reference(weight, input);
}

Tensor linear_reference(const Tensor& weight, const Tensor& input) {
    require_valid(weight, "weight");
    require_valid(input, "input");
    if (weight.rank() != 2 || input.rank() == 0) {
        throw std::invalid_argument("linear expects rank-2 weights and input rank at least one");
    }
    const std::size_t output_features = weight.shape()[0];
    const std::size_t input_features = weight.shape()[1];
    if (input.shape().back() != input_features) {
        throw std::invalid_argument("linear input width does not match weight input dimension");
    }
    const std::size_t input_rows = dimension_product(input.shape(), 0, input.rank() - 1);
    std::vector<std::size_t> result_shape = input.shape();
    result_shape.back() = output_features;
    Tensor result = Tensor::allocate(std::move(result_shape), DataType::F32,
                                     output_memory(weight, &input));
    if (weight.type() == DataType::F32 && input.type() == DataType::F32 &&
        weight.is_contiguous() && input.is_contiguous()) {
        if (input_rows == 0 || output_features == 0 || input_features == 0) {
            return result;
        }
        const auto* weight_data = static_cast<const float*>(weight.data());
        const auto* input_data = static_cast<const float*>(input.data());
        auto* result_data = static_cast<float*>(result.data());
        for (std::size_t row = 0; row < input_rows; ++row) {
            for (std::size_t output_feature = 0;
                 output_feature < output_features;
                 ++output_feature) {
                float accumulator = 0.0F;
                const float* weight_row = weight_data + output_feature * input_features;
                const float* input_row = input_data + row * input_features;
                for (std::size_t input_feature = 0;
                     input_feature < input_features;
                     ++input_feature) {
                    accumulator += weight_row[input_feature] * input_row[input_feature];
                }
                result_data[row * output_features + output_feature] = accumulator;
            }
        }
        return result;
    }
    for (std::size_t row = 0; row < input_rows; ++row) {
        for (std::size_t output_feature = 0;
             output_feature < output_features;
             ++output_feature) {
            float accumulator = 0.0F;
            for (std::size_t input_feature = 0;
                 input_feature < input_features;
                 ++input_feature) {
                const std::size_t input_index = row * input_features + input_feature;
                accumulator += weight.get(output_feature * input_features + input_feature) *
                               input.get(input_index);
            }
            result.set(row * output_features + output_feature, accumulator);
        }
    }
    return result;
}

Tensor embedding_lookup(const Tensor& embedding_weight, const Tensor& token_ids) {
    require_valid(embedding_weight, "embedding weight");
    require_valid(token_ids, "token IDs");
    if (embedding_weight.rank() != 2 || token_ids.rank() != 2) {
        throw std::invalid_argument("embedding_lookup expects [vocab,hidden] weights and [B,S] IDs");
    }
    if (token_ids.type() != DataType::F32) {
        throw std::invalid_argument("embedding_lookup token IDs must use F32 tensor storage");
    }
    constexpr std::size_t kLargestExactlyAddressableVocab = 1U << 24U;
    const std::size_t vocabulary = embedding_weight.shape()[0];
    const std::size_t hidden_size = embedding_weight.shape()[1];
    if (vocabulary > kLargestExactlyAddressableVocab) {
        throw std::invalid_argument("F32 token ID representation cannot exactly address this vocabulary");
    }
    for (std::size_t token_index = 0; token_index < token_ids.element_count(); ++token_index) {
        const float raw_id = token_ids.get(token_index);
        if (!std::isfinite(raw_id) || raw_id < 0.0F || std::trunc(raw_id) != raw_id ||
            static_cast<double>(raw_id) >= static_cast<double>(vocabulary)) {
            throw std::out_of_range("embedding_lookup received a non-integral or out-of-range token ID");
        }
    }
    const std::size_t batch = token_ids.shape()[0];
    const std::size_t sequence = token_ids.shape()[1];
    Tensor result = Tensor::allocate({batch, sequence, hidden_size}, DataType::F32,
                                     output_memory(embedding_weight, &token_ids));
    for (std::size_t token_index = 0; token_index < token_ids.element_count(); ++token_index) {
        const std::size_t token_id = static_cast<std::size_t>(token_ids.get(token_index));
        for (std::size_t feature = 0; feature < hidden_size; ++feature) {
            result.set(token_index * hidden_size + feature,
                       embedding_weight.get(token_id * hidden_size + feature));
        }
    }
    return result;
}

Tensor add(const Tensor& lhs, const Tensor& rhs) {
    return broadcast_binary(lhs, rhs, [](const float a, const float b) { return a + b; });
}

Tensor residual_add(const Tensor& lhs, const Tensor& rhs) {
    require_valid(lhs, "residual");
    require_valid(rhs, "residual update");
    if (lhs.shape() != rhs.shape()) {
        throw std::invalid_argument("residual_add requires identical tensor shapes");
    }
    Tensor result = Tensor::allocate(lhs.shape(), DataType::F32,
                                     output_memory(lhs, &rhs));
    for (std::size_t index = 0; index < result.element_count(); ++index) {
        result.set(index, lhs.get(index) + rhs.get(index));
    }
    return result;
}

Tensor contiguous_copy(const Tensor& input) {
    require_valid(input, "input");
    Tensor result = Tensor::allocate(input.shape(), input.type(), input.memory_manager());
    if (input.element_count() == 0) {
        return result;
    }
    if (input.is_contiguous()) {
        const std::size_t byte_count =
            input.element_count() * data_type_size(input.type());
        std::memcpy(result.data(), input.data(), byte_count);
        return result;
    }
    for (std::size_t index = 0; index < input.element_count(); ++index) {
        result.set(index, input.get(index));
    }
    return result;
}

Tensor multiply(const Tensor& lhs, const Tensor& rhs) {
    return broadcast_binary(lhs, rhs, [](const float a, const float b) { return a * b; });
}

Tensor scale(const Tensor& input, const float factor) {
    require_valid(input, "input");
    Tensor result = Tensor::allocate(input.shape(), DataType::F32,
                                     input.memory_manager());
    for (std::size_t i = 0; i < input.element_count(); ++i) {
        result.set(i, input.get(i) * factor);
    }
    return result;
}

Tensor silu(const Tensor& input) {
    require_valid(input, "input");
    Tensor result = Tensor::allocate(input.shape(), DataType::F32,
                                     input.memory_manager());
    for (std::size_t i = 0; i < input.element_count(); ++i) {
        const float value = input.get(i);
        if (std::isinf(value) && value < 0.0F) {
            result.set(i, 0.0F);
            continue;
        }
        float sigmoid = 0.0F;
        if (value >= 0.0F) {
            sigmoid = 1.0F / (1.0F + std::exp(-value));
        } else {
            const float exponential = std::exp(value);
            sigmoid = exponential / (1.0F + exponential);
        }
        result.set(i, value * sigmoid);
    }
    return result;
}

Tensor rms_norm(const Tensor& input, const Tensor& weight, const float epsilon) {
    require_valid(input, "input");
    require_valid(weight, "weight");
    if (input.rank() == 0) {
        throw std::invalid_argument("rms_norm input must have rank at least one");
    }
    if (weight.rank() != 1 || weight.shape()[0] != input.shape().back()) {
        throw std::invalid_argument("rms_norm weight must match the last input dimension");
    }
    if (!std::isfinite(epsilon) || epsilon <= 0.0F) {
        throw std::invalid_argument("rms_norm epsilon must be finite and greater than zero");
    }

    Tensor result = Tensor::allocate(input.shape(), DataType::F32,
                                     output_memory(input, &weight));
    const std::size_t width = input.shape().back();
    if (input.element_count() == 0 || width == 0) {
        return result;
    }
    const std::size_t rows = input.element_count() / width;
    for (std::size_t row = 0; row < rows; ++row) {
        double sum_squares = 0.0;
        const std::size_t start = row * width;
        for (std::size_t column = 0; column < width; ++column) {
            const double value = static_cast<double>(input.get(start + column));
            sum_squares += value * value;
        }
        const float mean_square = static_cast<float>(sum_squares / static_cast<double>(width));
        const float inverse_rms = 1.0F / std::sqrt(mean_square + epsilon);
        for (std::size_t column = 0; column < width; ++column) {
            result.set(start + column,
                       input.get(start + column) * inverse_rms * weight.get(column));
        }
    }
    return result;
}

Tensor reduce_sum(const Tensor& input,
                  const std::size_t axis,
                  const bool keep_dimensions) {
    require_valid(input, "input");
    if (input.rank() == 0 || axis >= input.rank()) {
        throw std::out_of_range("reduce_sum axis is out of range");
    }

    const std::size_t outer = dimension_product(input.shape(), 0, axis);
    const std::size_t width = input.shape()[axis];
    const std::size_t inner = dimension_product(input.shape(), axis + 1, input.rank());
    std::vector<std::size_t> output_shape = input.shape();
    if (keep_dimensions) {
        output_shape[axis] = 1;
    } else {
        output_shape.erase(output_shape.begin() + static_cast<std::ptrdiff_t>(axis));
    }
    Tensor result = Tensor::allocate(std::move(output_shape), DataType::F32,
                                     input.memory_manager());

    for (std::size_t outer_index = 0; outer_index < outer; ++outer_index) {
        for (std::size_t inner_index = 0; inner_index < inner; ++inner_index) {
            double accumulator = 0.0;
            for (std::size_t axis_index = 0; axis_index < width; ++axis_index) {
                const std::size_t input_index =
                    (outer_index * width + axis_index) * inner + inner_index;
                accumulator += static_cast<double>(input.get(input_index));
            }
            result.set(outer_index * inner + inner_index,
                       static_cast<float>(accumulator));
        }
    }
    return result;
}

Tensor softmax(const Tensor& input, const std::size_t axis) {
    require_valid(input, "input");
    if (input.rank() == 0 || axis >= input.rank()) {
        throw std::out_of_range("softmax axis is out of range");
    }
    Tensor result = Tensor::allocate(input.shape(), DataType::F32,
                                     input.memory_manager());
    const std::size_t width = input.shape()[axis];
    if (input.element_count() == 0 || width == 0) {
        return result;
    }
    const std::size_t outer = dimension_product(input.shape(), 0, axis);
    const std::size_t inner = dimension_product(input.shape(), axis + 1, input.rank());

    for (std::size_t outer_index = 0; outer_index < outer; ++outer_index) {
        for (std::size_t inner_index = 0; inner_index < inner; ++inner_index) {
            float maximum = -std::numeric_limits<float>::infinity();
            bool has_nan = false;
            std::size_t positive_infinities = 0;
            for (std::size_t axis_index = 0; axis_index < width; ++axis_index) {
                const std::size_t index =
                    (outer_index * width + axis_index) * inner + inner_index;
                const float value = input.get(index);
                has_nan = has_nan || std::isnan(value);
                if (value == std::numeric_limits<float>::infinity()) {
                    ++positive_infinities;
                }
                if (value > maximum) {
                    maximum = value;
                }
            }

            if (has_nan) {
                const float nan_value = std::numeric_limits<float>::quiet_NaN();
                for (std::size_t axis_index = 0; axis_index < width; ++axis_index) {
                    result.set((outer_index * width + axis_index) * inner + inner_index,
                               nan_value);
                }
                continue;
            }
            if (positive_infinities != 0) {
                const float probability = 1.0F / static_cast<float>(positive_infinities);
                for (std::size_t axis_index = 0; axis_index < width; ++axis_index) {
                    const std::size_t index =
                        (outer_index * width + axis_index) * inner + inner_index;
                    result.set(index,
                               input.get(index) == std::numeric_limits<float>::infinity()
                                   ? probability : 0.0F);
                }
                continue;
            }
            if (maximum == -std::numeric_limits<float>::infinity()) {
                const float probability = 1.0F / static_cast<float>(width);
                for (std::size_t axis_index = 0; axis_index < width; ++axis_index) {
                    result.set((outer_index * width + axis_index) * inner + inner_index,
                               probability);
                }
                continue;
            }

            double denominator = 0.0;
            for (std::size_t axis_index = 0; axis_index < width; ++axis_index) {
                const std::size_t index =
                    (outer_index * width + axis_index) * inner + inner_index;
                denominator += std::exp(static_cast<double>(input.get(index) - maximum));
            }
            const double inverse_denominator = 1.0 / denominator;
            for (std::size_t axis_index = 0; axis_index < width; ++axis_index) {
                const std::size_t index =
                    (outer_index * width + axis_index) * inner + inner_index;
                const double exponential =
                    std::exp(static_cast<double>(input.get(index) - maximum));
                result.set(index, static_cast<float>(exponential * inverse_denominator));
            }
        }
    }
    return result;
}

double sum(const Tensor& input) {
    require_valid(input, "input");
    double accumulator = 0.0;
    for (std::size_t i = 0; i < input.element_count(); ++i) {
        accumulator += static_cast<double>(input.get(i));
    }
    return accumulator;
}

}  // namespace jarvis::tensor::ops
