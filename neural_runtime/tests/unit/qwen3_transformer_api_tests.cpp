#include "jarvis/model/qwen3_transformer.h"
#include "jarvis/tensor/ops.h"
#include "jarvis/tensor/tensor.h"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <iostream>
#include <limits>
#include <span>
#include <source_location>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using jarvis::tensor::DataType;
using jarvis::tensor::Tensor;

int failures = 0;

#define CHECK(condition)                                                            \
    do {                                                                            \
        if (!(condition)) {                                                         \
            std::cerr << __FILE__ << ':' << __LINE__ << ": CHECK failed: "         \
                      << #condition << '\n';                                       \
            ++failures;                                                             \
        }                                                                           \
    } while (false)

void check_close(const float actual,
                 const float expected,
                 const float tolerance = 1e-6F,
                 const std::source_location location = std::source_location::current()) {
    if (!std::isfinite(actual) || !std::isfinite(expected) ||
        std::abs(actual - expected) > tolerance) {
        std::cerr << __FILE__ << ':' << location.line() << ": expected "
                  << expected << ", got " << actual
                  << " (tolerance " << tolerance << ")\n";
        ++failures;
    }
}

template <typename Function>
void expect_throw(Function&& function, const char* description) {
    try {
        std::forward<Function>(function)();
        std::cerr << "Expected exception was not thrown: " << description << '\n';
        ++failures;
    } catch (const std::invalid_argument&) {
    } catch (const std::out_of_range&) {
    } catch (const std::domain_error&) {
    } catch (const std::exception& error) {
        std::cerr << "Wrong exception for " << description << ": " << error.what() << '\n';
        ++failures;
    }
}

Tensor make_tensor(const std::vector<std::size_t>& shape,
                   const std::span<const float> values,
                   const DataType type = DataType::F32) {
    Tensor result = Tensor::allocate(shape, type);
    if (result.element_count() != values.size()) {
        throw std::runtime_error("test tensor shape/value count mismatch");
    }
    for (std::size_t index = 0; index < values.size(); ++index) {
        result.set(index, values[index]);
    }
    return result;
}

void compare_tensors(const Tensor& actual,
                     const Tensor& expected,
                     const float tolerance = 1e-6F) {
    CHECK(actual.shape() == expected.shape());
    CHECK(actual.type() == expected.type());
    if (actual.shape() != expected.shape()) {
        return;
    }
    for (std::size_t index = 0; index < actual.element_count(); ++index) {
        check_close(actual.get(index), expected.get(index), tolerance);
    }
}

std::size_t reference_position(const std::span<const std::size_t> positions,
                               const std::size_t batch,
                               const std::size_t index,
                               const std::size_t sequence_length,
                               const std::size_t default_offset) {
    if (positions.empty()) {
        return default_offset + index;
    }
    return positions.size() == sequence_length
        ? positions[index]
        : positions[batch * sequence_length + index];
}

bool reference_key_allowed(const jarvis::model::Qwen3AttentionMask& mask,
                           const std::size_t batch,
                           const std::size_t query_index,
                           const std::size_t key_index,
                           const std::size_t query_length,
                           const std::size_t key_length) {
    if (!mask.key_padding_mask.empty()) {
        const std::size_t padding_index = mask.key_padding_mask.size() == key_length
            ? key_index
            : batch * key_length + key_index;
        if (mask.key_padding_mask[padding_index] == 0U) {
            return false;
        }
    }
    const std::size_t query_offset = key_length >= query_length
        ? key_length - query_length
        : 0U;
    std::size_t query_position = 0U;
    if (!mask.query_position_ids.empty()) {
        query_position = reference_position(
            mask.query_position_ids, batch, query_index, query_length, 0U);
    } else if (key_length >= query_length && !mask.key_position_ids.empty()) {
        query_position = reference_position(
            mask.key_position_ids, batch, query_offset + query_index, key_length, 0U);
    } else {
        query_position = query_offset + query_index;
    }
    const std::size_t key_position = reference_position(
        mask.key_position_ids, batch, key_index, key_length, 0U);
    return key_position <= query_position;
}

Tensor scalar_reference_attention(const Tensor& query,
                                  const Tensor& key,
                                  const Tensor& value,
                                  const jarvis::model::Qwen3AttentionMask& mask) {
    const std::size_t batch_size = query.shape()[0];
    const std::size_t query_heads = query.shape()[1];
    const std::size_t query_length = query.shape()[2];
    const std::size_t head_dim = query.shape()[3];
    const std::size_t key_heads = key.shape()[1];
    const std::size_t key_length = key.shape()[2];
    const std::size_t heads_per_kv = query_heads / key_heads;
    const float scale = 1.0F / std::sqrt(static_cast<float>(head_dim));
    Tensor output = Tensor::allocate({batch_size, query_heads, query_length, head_dim});
    for (std::size_t batch = 0U; batch < batch_size; ++batch) {
        for (std::size_t query_head = 0U; query_head < query_heads; ++query_head) {
            const std::size_t kv_head = query_head / heads_per_kv;
            for (std::size_t query_position = 0U; query_position < query_length;
                 ++query_position) {
                std::vector<float> row_scores(key_length, 0.0F);
                std::vector<std::uint8_t> allowed(key_length, 0U);
                std::size_t allowed_count = 0U;
                std::size_t positive_infinity_count = 0U;
                float maximum = -std::numeric_limits<float>::infinity();
                for (std::size_t key_position = 0U; key_position < key_length;
                     ++key_position) {
                    if (!reference_key_allowed(mask, batch, query_position, key_position,
                                               query_length, key_length)) {
                        continue;
                    }
                    double dot = 0.0;
                    const std::size_t query_offset =
                        ((batch * query_heads + query_head) * query_length + query_position) *
                        head_dim;
                    const std::size_t key_offset =
                        ((batch * key_heads + kv_head) * key_length + key_position) * head_dim;
                    for (std::size_t dimension = 0U; dimension < head_dim; ++dimension) {
                        dot += static_cast<double>(query.get(query_offset + dimension)) *
                               static_cast<double>(key.get(key_offset + dimension));
                    }
                    const float score = static_cast<float>(dot * static_cast<double>(scale));
                    if (std::isnan(score)) {
                        throw std::domain_error("independent attention reference found an unmasked NaN");
                    }
                    row_scores[key_position] = score;
                    allowed[key_position] = 1U;
                    ++allowed_count;
                    if (score == std::numeric_limits<float>::infinity()) {
                        ++positive_infinity_count;
                    }
                    maximum = std::max(maximum, score);
                }

                std::vector<float> probabilities(key_length, 0.0F);
                if (positive_infinity_count != 0U) {
                    const float probability =
                        1.0F / static_cast<float>(positive_infinity_count);
                    for (std::size_t key_position = 0U; key_position < key_length;
                         ++key_position) {
                        if (allowed[key_position] != 0U &&
                            row_scores[key_position] == std::numeric_limits<float>::infinity()) {
                            probabilities[key_position] = probability;
                        }
                    }
                } else if (allowed_count != 0U &&
                           maximum == -std::numeric_limits<float>::infinity()) {
                    const float probability = 1.0F / static_cast<float>(allowed_count);
                    for (std::size_t key_position = 0U; key_position < key_length;
                         ++key_position) {
                        if (allowed[key_position] != 0U) {
                            probabilities[key_position] = probability;
                        }
                    }
                } else if (allowed_count != 0U) {
                    double denominator = 0.0;
                    for (std::size_t key_position = 0U; key_position < key_length;
                         ++key_position) {
                        if (allowed[key_position] != 0U) {
                            denominator += std::exp(static_cast<double>(
                                row_scores[key_position] - maximum));
                        }
                    }
                    for (std::size_t key_position = 0U; key_position < key_length;
                         ++key_position) {
                        if (allowed[key_position] != 0U) {
                            probabilities[key_position] = static_cast<float>(
                                std::exp(static_cast<double>(
                                    row_scores[key_position] - maximum)) / denominator);
                        }
                    }
                }

                for (std::size_t dimension = 0U; dimension < head_dim; ++dimension) {
                    float accumulator = 0.0F;
                    for (std::size_t key_position = 0U; key_position < key_length;
                         ++key_position) {
                        if (probabilities[key_position] == 0.0F) {
                            continue;
                        }
                        const std::size_t value_offset =
                            ((batch * key_heads + kv_head) * key_length + key_position) *
                                head_dim +
                            dimension;
                        accumulator += probabilities[key_position] * value.get(value_offset);
                    }
                    const std::size_t output_offset =
                        ((batch * query_heads + query_head) * query_length + query_position) *
                            head_dim +
                        dimension;
                    output.set(output_offset, accumulator);
                }
            }
        }
    }
    return output;
}

void test_rope_noncontiguous_f32_and_bf16() {
    constexpr std::array<float, 16> query_values{{
        0.5F, -0.25F, 1.0F, 2.0F,
        -0.75F, 0.125F, 0.5F, -1.0F,
        1.5F, 0.25F, -0.5F, 0.75F,
        -1.25F, 2.0F, 0.25F, -0.125F}};
    constexpr std::array<float, 8> key_values{{
        0.25F, 0.5F, -1.0F, 0.75F,
        1.0F, -0.5F, 0.125F, 1.5F}};
    const std::array<std::size_t, 2> positions{{0U, 1U}};

    for (const DataType type : {DataType::F32, DataType::BF16}) {
        Tensor query_base = make_tensor({1, 2, 2, 4}, query_values, type);
        Tensor key_storage = Tensor::allocate({1, 2, 1, 8}, type);
        Tensor key = key_storage.view({1, 2, 1, 4}, {16, 8, 16, 2});
        for (std::size_t index = 0; index < key_values.size(); ++index) {
            key.set(index, key_values[index]);
        }
        Tensor query = query_base.transpose(1, 2);
        CHECK(query.shape() == std::vector<std::size_t>({1, 2, 2, 4}));
        CHECK(key.shape() == std::vector<std::size_t>({1, 2, 1, 4}));
        CHECK(!query.is_contiguous());
        CHECK(!key.is_contiguous());
        const Tensor original_query = jarvis::tensor::ops::contiguous_copy(query);
        const Tensor original_key = jarvis::tensor::ops::contiguous_copy(key);
        const auto embeddings = jarvis::model::qwen3_rope_embeddings(
            1U, 2U, 4U, 10000.0, positions);
        Tensor expected_query = jarvis::tensor::ops::contiguous_copy(original_query);
        Tensor expected_key = jarvis::tensor::ops::contiguous_copy(original_key);

        const auto transform = [&](Tensor& values, const std::size_t heads) {
            for (std::size_t sequence = 0; sequence < 2U; ++sequence) {
                const std::size_t token_offset = sequence * heads * 4U;
                const std::size_t table_offset = sequence * 4U;
                for (std::size_t head = 0; head < heads; ++head) {
                    const std::size_t offset = token_offset + head * 4U;
                    for (std::size_t index = 0; index < 2U; ++index) {
                        const float first = values.get(offset + index);
                        const float second = values.get(offset + index + 2U);
                        const float cosine = embeddings.cosine.get(table_offset + index);
                        const float sine = embeddings.sine.get(table_offset + index);
                        values.set(offset + index, first * cosine - second * sine);
                        values.set(offset + index + 2U,
                                   second * cosine + first * sine);
                    }
                }
            }
        };
        transform(expected_query, 2U);
        transform(expected_key, 1U);

        jarvis::model::apply_qwen3_rope_in_place(query, key, embeddings);
        compare_tensors(query, expected_query, type == DataType::BF16 ? 0.0F : 1e-6F);
        compare_tensors(key, expected_key, type == DataType::BF16 ? 0.0F : 1e-6F);
        CHECK(query.type() == type && key.type() == type);
    }
}

void test_gqa_noncontiguous_views() {
    constexpr std::array<float, 8> query_values{{
        1.0F, 0.0F, 0.0F, 1.0F,
        0.5F, 0.5F, -0.5F, 1.0F}};
    constexpr std::array<float, 4> key_values{{1.0F, 0.0F, 0.0F, 1.0F}};
    constexpr std::array<float, 4> value_values{{2.0F, 4.0F, 6.0F, 8.0F}};
    const Tensor query = make_tensor({1, 2, 2, 2}, query_values).transpose(1, 2);
    const Tensor key = make_tensor({1, 1, 2, 2}, key_values).transpose(2, 3);
    const Tensor value = make_tensor({1, 1, 2, 2}, value_values).transpose(2, 3);
    CHECK(!query.is_contiguous() && !key.is_contiguous() && !value.is_contiguous());

    const Tensor scores = jarvis::model::qwen3_grouped_query_attention_scores(query, key);
    CHECK(scores.shape() == std::vector<std::size_t>({1, 2, 2, 2}));
    const auto strided = jarvis::model::qwen3_grouped_query_attention(
        query, key, value, {}, true);
    const auto contiguous = jarvis::model::qwen3_grouped_query_attention(
        jarvis::tensor::ops::contiguous_copy(query),
        jarvis::tensor::ops::contiguous_copy(key),
        jarvis::tensor::ops::contiguous_copy(value), {}, true);
    compare_tensors(strided.probabilities, contiguous.probabilities, 0.0F);
    compare_tensors(strided.output, contiguous.output, 0.0F);
    CHECK(strided.output.shape() == std::vector<std::size_t>({1, 2, 2, 2}));
    const Tensor bf16_query = make_tensor({1, 2, 2, 2}, query_values, DataType::BF16)
                                  .transpose(1, 2);
    const Tensor bf16_key = make_tensor({1, 1, 2, 2}, key_values, DataType::BF16)
                                .transpose(2, 3);
    const Tensor bf16_value = make_tensor({1, 1, 2, 2}, value_values, DataType::BF16)
                                  .transpose(2, 3);
    const auto bf16_attention = jarvis::model::qwen3_grouped_query_attention(
        bf16_query, bf16_key, bf16_value, {}, true);
    compare_tensors(bf16_attention.probabilities, strided.probabilities, 0.0F);
    compare_tensors(bf16_attention.output, strided.output, 0.0F);
    // With default causal positions, the first token can only see key zero.
    check_close(strided.probabilities.get(0), 1.0F, 0.0F);
    check_close(strided.probabilities.get(1), 0.0F, 0.0F);
    check_close(strided.output.get(0), 2.0F, 0.0F);
    check_close(strided.output.get(1), 6.0F, 0.0F);
}

void test_online_attention_tiles_masks_gqa_and_strides() {
    constexpr std::size_t batch_size = 2U;
    constexpr std::size_t query_heads = 4U;
    constexpr std::size_t key_heads = 2U;
    constexpr std::size_t query_length = 9U;
    constexpr std::size_t key_length = 131U;
    constexpr std::size_t head_dim = 4U;

    Tensor query_base = Tensor::allocate(
        {batch_size, query_length, query_heads, head_dim});
    Tensor key_base = Tensor::allocate(
        {batch_size, key_heads, head_dim, key_length});
    Tensor value_base = Tensor::allocate(
        {batch_size, key_heads, head_dim, key_length});
    for (std::size_t batch = 0U; batch < batch_size; ++batch) {
        for (std::size_t position = 0U; position < query_length; ++position) {
            for (std::size_t head = 0U; head < query_heads; ++head) {
                for (std::size_t dimension = 0U; dimension < head_dim; ++dimension) {
                    const std::size_t index =
                        (((batch * query_length + position) * query_heads + head) * head_dim) +
                        dimension;
                    query_base.set(index, 0.25F * std::sin(static_cast<float>(index + 3U) * 0.11F));
                }
            }
        }
        for (std::size_t head = 0U; head < key_heads; ++head) {
            for (std::size_t dimension = 0U; dimension < head_dim; ++dimension) {
                for (std::size_t position = 0U; position < key_length; ++position) {
                    const std::size_t index =
                        (((batch * key_heads + head) * head_dim + dimension) * key_length) +
                        position;
                    key_base.set(index, 0.4F * std::cos(static_cast<float>(index + 1U) * 0.07F));
                    value_base.set(index, 0.3F * std::sin(static_cast<float>(index + 5U) * 0.13F));
                }
            }
        }
    }
    const Tensor query = query_base.transpose(1U, 2U);
    const Tensor key = key_base.transpose(2U, 3U);
    const Tensor value = value_base.transpose(2U, 3U);
    CHECK(!query.is_contiguous() && !key.is_contiguous() && !value.is_contiguous());

    std::vector<std::size_t> query_positions(batch_size * query_length);
    std::vector<std::size_t> key_positions(batch_size * key_length);
    std::vector<std::uint8_t> padding(batch_size * key_length, 1U);
    for (std::size_t position = 0U; position < query_length; ++position) {
        query_positions[position] = 122U + position;
        query_positions[query_length + position] = 60U + position;
    }
    for (std::size_t position = 0U; position < key_length; ++position) {
        key_positions[position] = position;
        key_positions[key_length + position] = position / 2U;
        padding[position] = position % 7U == 0U ? 0U : 1U;
        padding[key_length + position] = position % 5U == 0U ? 0U : 1U;
    }
    const jarvis::model::Qwen3AttentionMask mask{
        query_positions, key_positions, padding};
    const auto dense = jarvis::model::qwen3_grouped_query_attention(
        query, key, value, mask, true);
    const auto online = jarvis::model::qwen3_grouped_query_attention(
        query, key, value, mask, false);
    CHECK(dense.probabilities.valid());
    CHECK(!online.probabilities.valid());
    const Tensor independent = scalar_reference_attention(query, key, value, mask);
    compare_tensors(online.output, dense.output, 2e-5F);
    compare_tensors(online.output, independent, 2e-5F);

    const auto dense_default_positions = jarvis::model::qwen3_grouped_query_attention(
        query, key, value, {}, true);
    const auto online_default_positions = jarvis::model::qwen3_grouped_query_attention(
        query, key, value, {}, false);
    const Tensor independent_default_positions =
        scalar_reference_attention(query, key, value, {});
    compare_tensors(online_default_positions.output,
                    dense_default_positions.output, 2e-5F);
    compare_tensors(online_default_positions.output,
                    independent_default_positions, 2e-5F);
}

void test_online_attention_extreme_scores_and_fully_masked_rows() {
    const std::array<float, 4> large_query_values{{10000.0F, 0.0F, 10000.0F, 0.0F}};
    const std::array<float, 8> large_key_values{{
        10000.0F, 0.0F, 9999.0F, 0.0F, -10000.0F, 0.0F, 0.0F, 0.0F}};
    const std::array<float, 8> large_value_values{{1.0F, 2.0F, 3.0F, 4.0F,
                                                   -5.0F, -6.0F, 7.0F, 8.0F}};
    const Tensor large_query = make_tensor({1U, 2U, 1U, 2U}, large_query_values);
    const Tensor large_key = make_tensor({1U, 1U, 4U, 2U}, large_key_values);
    const Tensor large_value = make_tensor({1U, 1U, 4U, 2U}, large_value_values);
    const auto dense_large = jarvis::model::qwen3_grouped_query_attention(
        large_query, large_key, large_value, {}, true);
    const auto online_large = jarvis::model::qwen3_grouped_query_attention(
        large_query, large_key, large_value, {}, false);
    compare_tensors(online_large.output, dense_large.output, 2e-5F);

    const std::array<float, 4> ordinary_query_values{{1.0F, 0.0F, 1.0F, 0.0F}};
    const std::array<float, 8> infinite_key_values{{
        std::numeric_limits<float>::infinity(), 0.0F,
        std::numeric_limits<float>::infinity(), 0.0F,
        1.0F, 0.0F, -std::numeric_limits<float>::infinity(), 0.0F}};
    const std::array<float, 8> infinite_value_values{{2.0F, 4.0F, 6.0F, 8.0F,
                                                       100.0F, 200.0F, -10.0F, -20.0F}};
    const Tensor ordinary_query = make_tensor({1U, 2U, 1U, 2U}, ordinary_query_values);
    const Tensor infinite_key = make_tensor({1U, 1U, 4U, 2U}, infinite_key_values);
    const Tensor infinite_value = make_tensor({1U, 1U, 4U, 2U}, infinite_value_values);
    const auto dense_infinite = jarvis::model::qwen3_grouped_query_attention(
        ordinary_query, infinite_key, infinite_value, {}, true);
    const auto online_infinite = jarvis::model::qwen3_grouped_query_attention(
        ordinary_query, infinite_key, infinite_value, {}, false);
    compare_tensors(online_infinite.output, dense_infinite.output, 1e-6F);
    check_close(online_infinite.output.get(0U), 4.0F, 0.0F);
    check_close(online_infinite.output.get(1U), 6.0F, 0.0F);

    const std::array<float, 4> negative_infinity_key_values{{
        -std::numeric_limits<float>::infinity(), 0.0F,
        -std::numeric_limits<float>::infinity(), 0.0F}};
    const std::array<float, 4> negative_infinity_value_values{{2.0F, 4.0F, 6.0F, 8.0F}};
    const Tensor negative_infinity_key = make_tensor(
        {1U, 1U, 2U, 2U}, negative_infinity_key_values);
    const Tensor negative_infinity_value = make_tensor(
        {1U, 1U, 2U, 2U}, negative_infinity_value_values);
    const auto dense_negative_infinity = jarvis::model::qwen3_grouped_query_attention(
        ordinary_query, negative_infinity_key, negative_infinity_value, {}, true);
    const auto online_negative_infinity = jarvis::model::qwen3_grouped_query_attention(
        ordinary_query, negative_infinity_key, negative_infinity_value, {}, false);
    compare_tensors(online_negative_infinity.output, dense_negative_infinity.output, 1e-6F);
    check_close(online_negative_infinity.output.get(0U), 4.0F, 0.0F);
    check_close(online_negative_infinity.output.get(1U), 6.0F, 0.0F);

    const float large_average = 2.5e38F;
    const std::array<float, 1> scalar_query_values{{1.0F}};
    const std::array<float, 2> equal_key_values{{0.0F, 0.0F}};
    const std::array<float, 2> large_scalar_values{{large_average, large_average}};
    const Tensor scalar_query = make_tensor({1U, 1U, 1U, 1U}, scalar_query_values);
    const Tensor equal_keys = make_tensor({1U, 1U, 2U, 1U}, equal_key_values);
    const Tensor large_values = make_tensor({1U, 1U, 2U, 1U}, large_scalar_values);
    const auto dense_large_value = jarvis::model::qwen3_grouped_query_attention(
        scalar_query, equal_keys, large_values, {}, true);
    const auto online_large_value = jarvis::model::qwen3_grouped_query_attention(
        scalar_query, equal_keys, large_values, {}, false);
    CHECK(std::isfinite(dense_large_value.output.get(0U)));
    CHECK(std::isfinite(online_large_value.output.get(0U)));
    check_close(dense_large_value.output.get(0U) / large_average, 1.0F, 1e-6F);
    check_close(online_large_value.output.get(0U) / large_average, 1.0F, 1e-6F);

    const std::array<float, 2> positive_infinity_scalar_keys{{
        std::numeric_limits<float>::infinity(),
        std::numeric_limits<float>::infinity()}};
    const Tensor positive_infinity_scalar_key = make_tensor(
        {1U, 1U, 2U, 1U}, positive_infinity_scalar_keys);
    const auto dense_positive_infinity_large_value =
        jarvis::model::qwen3_grouped_query_attention(
            scalar_query, positive_infinity_scalar_key, large_values, {}, true);
    const auto online_positive_infinity_large_value =
        jarvis::model::qwen3_grouped_query_attention(
            scalar_query, positive_infinity_scalar_key, large_values, {}, false);
    CHECK(std::isfinite(dense_positive_infinity_large_value.output.get(0U)));
    CHECK(std::isfinite(online_positive_infinity_large_value.output.get(0U)));
    check_close(dense_positive_infinity_large_value.output.get(0U) / large_average,
                1.0F, 1e-6F);
    check_close(online_positive_infinity_large_value.output.get(0U) / large_average,
                1.0F, 1e-6F);

    const std::array<float, 2> negative_infinity_scalar_keys{{
        -std::numeric_limits<float>::infinity(),
        -std::numeric_limits<float>::infinity()}};
    const Tensor negative_infinity_scalar_key = make_tensor(
        {1U, 1U, 2U, 1U}, negative_infinity_scalar_keys);
    const auto dense_negative_infinity_large_value =
        jarvis::model::qwen3_grouped_query_attention(
            scalar_query, negative_infinity_scalar_key, large_values, {}, true);
    const auto online_negative_infinity_large_value =
        jarvis::model::qwen3_grouped_query_attention(
            scalar_query, negative_infinity_scalar_key, large_values, {}, false);
    CHECK(std::isfinite(dense_negative_infinity_large_value.output.get(0U)));
    CHECK(std::isfinite(online_negative_infinity_large_value.output.get(0U)));
    check_close(dense_negative_infinity_large_value.output.get(0U) / large_average,
                1.0F, 1e-6F);
    check_close(online_negative_infinity_large_value.output.get(0U) / large_average,
                1.0F, 1e-6F);

    const std::array<float, 4> finite_key_values{{1.0F, 0.0F, 2.0F, 0.0F}};
    const std::array<float, 4> finite_value_values{{3.0F, 5.0F, 7.0F, 9.0F}};
    const std::array<std::uint8_t, 2> fully_masked{{0U, 0U}};
    const Tensor finite_key = make_tensor({1U, 1U, 2U, 2U}, finite_key_values);
    const Tensor finite_value = make_tensor({1U, 1U, 2U, 2U}, finite_value_values);
    const jarvis::model::Qwen3AttentionMask all_masked{{}, {}, fully_masked};
    const auto dense_masked = jarvis::model::qwen3_grouped_query_attention(
        ordinary_query, finite_key, finite_value, all_masked, true);
    const auto online_masked = jarvis::model::qwen3_grouped_query_attention(
        ordinary_query, finite_key, finite_value, all_masked, false);
    compare_tensors(online_masked.output, dense_masked.output, 0.0F);
    for (std::size_t index = 0U; index < online_masked.output.element_count(); ++index) {
        check_close(online_masked.output.get(index), 0.0F, 0.0F);
    }
    for (std::size_t index = 0U; index < dense_masked.probabilities.element_count(); ++index) {
        check_close(dense_masked.probabilities.get(index), 0.0F, 0.0F);
    }

    const std::array<float, 4> masked_nan_key_values{{
        std::numeric_limits<float>::quiet_NaN(), 0.0F, 1.0F, 0.0F}};
    const std::array<float, 4> masked_nonfinite_value_values{{
        std::numeric_limits<float>::quiet_NaN(),
        std::numeric_limits<float>::infinity(), 3.0F, 5.0F}};
    const Tensor masked_nan_key = make_tensor({1U, 1U, 2U, 2U}, masked_nan_key_values);
    const Tensor masked_nonfinite_values = make_tensor(
        {1U, 1U, 2U, 2U}, masked_nonfinite_value_values);
    const std::array<std::uint8_t, 2> mask_nan_key{{0U, 1U}};
    const jarvis::model::Qwen3AttentionMask skip_nan_key{{}, {}, mask_nan_key};
    const auto dense_skip_nan = jarvis::model::qwen3_grouped_query_attention(
        ordinary_query, masked_nan_key, masked_nonfinite_values, skip_nan_key, true);
    const auto online_skip_nan = jarvis::model::qwen3_grouped_query_attention(
        ordinary_query, masked_nan_key, masked_nonfinite_values, skip_nan_key, false);
    compare_tensors(online_skip_nan.output, dense_skip_nan.output, 0.0F);
    check_close(online_skip_nan.output.get(0U), 3.0F, 0.0F);
    check_close(online_skip_nan.output.get(1U), 5.0F, 0.0F);

    const auto dense_all_masked_nonfinite = jarvis::model::qwen3_grouped_query_attention(
        ordinary_query, masked_nan_key, masked_nonfinite_values, all_masked, true);
    const auto online_all_masked_nonfinite = jarvis::model::qwen3_grouped_query_attention(
        ordinary_query, masked_nan_key, masked_nonfinite_values, all_masked, false);
    compare_tensors(online_all_masked_nonfinite.output, dense_all_masked_nonfinite.output, 0.0F);
    for (std::size_t index = 0U; index < online_all_masked_nonfinite.output.element_count();
         ++index) {
        check_close(online_all_masked_nonfinite.output.get(index), 0.0F, 0.0F);
    }

    const std::array<std::uint8_t, 2> unmasked_keys{{1U, 1U}};
    const jarvis::model::Qwen3AttentionMask expose_nan_key{{}, {}, unmasked_keys};
    expect_throw([&] {
        (void)jarvis::model::qwen3_grouped_query_attention(
            ordinary_query, masked_nan_key, masked_nonfinite_values, expose_nan_key, false);
    }, "online attention rejects an unmasked NaN score");
}

void test_mask_positions_padding_and_stable_softmax() {
    Tensor scores = Tensor::allocate({1, 1, 2, 4});
    const std::array<std::size_t, 4> key_positions{{10U, 11U, 12U, 13U}};
    jarvis::model::qwen3_causal_masked_softmax_in_place(
        scores, jarvis::model::Qwen3AttentionMask{{}, key_positions, {}});
    for (std::size_t index = 0; index < 3U; ++index) {
        check_close(scores.get(index), 1.0F / 3.0F, 1e-6F);
    }
    check_close(scores.get(3), 0.0F, 0.0F);
    for (std::size_t index = 4U; index < 8U; ++index) {
        check_close(scores.get(index), 0.25F, 1e-6F);
    }

    Tensor batch_scores = Tensor::allocate({2, 1, 1, 3});
    const std::array<std::size_t, 2> query_positions{{1U, 2U}};
    const std::array<std::size_t, 3> batch_key_positions{{0U, 1U, 2U}};
    const std::array<std::uint8_t, 6> padding{{1U, 1U, 1U, 0U, 1U, 0U}};
    jarvis::model::qwen3_causal_masked_softmax_in_place(
        batch_scores, jarvis::model::Qwen3AttentionMask{
            query_positions, batch_key_positions, padding});
    check_close(batch_scores.get(0), 0.5F, 0.0F);
    check_close(batch_scores.get(1), 0.5F, 0.0F);
    check_close(batch_scores.get(2), 0.0F, 0.0F);
    check_close(batch_scores.get(3), 0.0F, 0.0F);
    check_close(batch_scores.get(4), 1.0F, 0.0F);
    check_close(batch_scores.get(5), 0.0F, 0.0F);

    // The softmax mutator also honors a transposed/non-contiguous score view.
    Tensor score_storage = Tensor::allocate({1, 1, 2, 4});
    Tensor strided_scores = score_storage.view({1, 1, 2, 2}, {8, 8, 4, 2});
    CHECK(!strided_scores.is_contiguous());
    for (std::size_t index = 0; index < strided_scores.element_count(); ++index) {
        strided_scores.set(index, 0.0F);
    }
    jarvis::model::qwen3_causal_masked_softmax_in_place(strided_scores);
    check_close(strided_scores.get(0), 1.0F, 0.0F);
    check_close(strided_scores.get(1), 0.0F, 0.0F);
    check_close(strided_scores.get(2), 0.5F, 0.0F);
    check_close(strided_scores.get(3), 0.5F, 0.0F);

    const std::array<float, 3> large_values{{10000.0F, 9999.0F, -10000.0F}};
    Tensor large = make_tensor({1, 1, 1, 3}, large_values);
    jarvis::model::qwen3_causal_masked_softmax_in_place(large);
    check_close(large.get(0), 0.7310586F, 2e-6F);
    check_close(large.get(1), 0.2689414F, 2e-6F);
    check_close(large.get(2), 0.0F, 0.0F);

    const std::array<float, 2> infinities{{
        std::numeric_limits<float>::infinity(),
        std::numeric_limits<float>::infinity()}};
    Tensor positive_infinity = make_tensor({1, 1, 1, 2}, infinities);
    jarvis::model::qwen3_causal_masked_softmax_in_place(positive_infinity);
    check_close(positive_infinity.get(0), 0.5F, 0.0F);
    check_close(positive_infinity.get(1), 0.5F, 0.0F);

    const std::array<float, 2> negative_infinities{{
        -std::numeric_limits<float>::infinity(),
        -std::numeric_limits<float>::infinity()}};
    Tensor all_negative_infinity = make_tensor({1, 1, 1, 2}, negative_infinities);
    jarvis::model::qwen3_causal_masked_softmax_in_place(all_negative_infinity);
    check_close(all_negative_infinity.get(0), 0.5F, 0.0F);
    check_close(all_negative_infinity.get(1), 0.5F, 0.0F);

    const std::array<float, 2> nan_values{{
        std::numeric_limits<float>::quiet_NaN(), 0.0F}};
    Tensor nan_scores = make_tensor({1, 1, 1, 2}, nan_values);
    expect_throw([&] {
        jarvis::model::qwen3_causal_masked_softmax_in_place(nan_scores);
    }, "masked softmax rejects an unmasked NaN");
}

void test_masked_nan_and_validation() {
    const std::array<float, 2> nan_values{{
        std::numeric_limits<float>::quiet_NaN(), 0.0F}};
    Tensor masked_nan = make_tensor({1, 1, 1, 2}, nan_values);
    const std::array<std::uint8_t, 2> padding{{0U, 1U}};
    jarvis::model::qwen3_causal_masked_softmax_in_place(
        masked_nan, jarvis::model::Qwen3AttentionMask{{}, {}, padding});
    check_close(masked_nan.get(0), 0.0F, 0.0F);
    check_close(masked_nan.get(1), 1.0F, 0.0F);

    const std::array<float, 8> query_values{{1, 0, 0, 1, 1, 1, 0, 1}};
    const std::array<float, 4> key_values{{1, 0, 0, 1}};
    const std::array<float, 4> value_values{{1, 2, 3, 4}};
    const Tensor query = make_tensor({1, 2, 2, 2}, query_values);
    const Tensor key = make_tensor({1, 1, 2, 2}, key_values);
    const Tensor value = make_tensor({1, 1, 2, 2}, value_values);
    const std::array<std::size_t, 1> wrong_positions{{0U}};
    expect_throw([&] {
        (void)jarvis::model::qwen3_grouped_query_attention(
            query, key, value,
            jarvis::model::Qwen3AttentionMask{wrong_positions, {}, {}}, false);
    }, "attention rejects an invalid position-ID shape");

    const Tensor bad_key = make_tensor({1, 3, 2, 2},
        std::array<float, 12>{{1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1}});
    expect_throw([&] {
        (void)jarvis::model::qwen3_grouped_query_attention_scores(query, bad_key);
    }, "GQA rejects a non-divisible query/KV head count");

    const std::array<float, 8> rope_query_values{{1, 2, 3, 4, 5, 6, 7, 8}};
    expect_throw([&] {
        (void)jarvis::model::qwen3_rope_embeddings(1, 2, 3, 10000.0);
    }, "RoPE rejects an odd head dimension");
    expect_throw([&] {
        (void)jarvis::model::qwen3_rope_embeddings(
            1, 2, 4, 10000.0, wrong_positions);
    }, "RoPE rejects malformed position IDs");
    bool overflow_rejected = false;
    try {
        (void)jarvis::model::qwen3_rope_embeddings(
            std::numeric_limits<std::size_t>::max(), 2U, 2U, 10000.0);
    } catch (const std::overflow_error&) {
        overflow_rejected = true;
    }
    CHECK(overflow_rejected);

    Tensor query_for_rope = make_tensor({1, 2, 2, 2}, rope_query_values);
    const std::array<float, 2> rope_key_values{{1, 2}};
    Tensor key_for_rope = make_tensor({1, 1, 1, 2}, rope_key_values);
    auto embeddings = jarvis::model::qwen3_rope_embeddings(1, 2, 2, 10000.0);
    expect_throw([&] {
        jarvis::model::apply_qwen3_rope_in_place(query_for_rope, key_for_rope, embeddings);
    }, "RoPE rejects different Q/K sequence shapes");

    Tensor malformed_scores = Tensor::allocate({1, 1, 1, 2}, DataType::BF16);
    expect_throw([&] {
        jarvis::model::qwen3_causal_masked_softmax_in_place(malformed_scores);
    }, "masked softmax requires F32 scores");
}

}  // namespace

int main() {
    try {
        test_rope_noncontiguous_f32_and_bf16();
        test_gqa_noncontiguous_views();
        test_online_attention_tiles_masks_gqa_and_strides();
        test_online_attention_extreme_scores_and_fully_masked_rows();
        test_mask_positions_padding_and_stable_softmax();
        test_masked_nan_and_validation();
    } catch (const std::exception& error) {
        std::cerr << "Unexpected Qwen3 Transformer API-test exception: "
                  << error.what() << '\n';
        return 1;
    }
    if (failures != 0) {
        std::cerr << failures << " Qwen3 Transformer API check(s) failed\n";
        return 1;
    }
    std::cout << "Qwen3 Transformer API edge checks passed.\n";
    return 0;
}
