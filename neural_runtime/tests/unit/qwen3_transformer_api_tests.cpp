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
