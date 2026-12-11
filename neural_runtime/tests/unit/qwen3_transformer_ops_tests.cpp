#include "jarvis/memory/memory_manager.h"
#include "jarvis/tensor/ops.h"
#include "jarvis/tensor/tensor.h"

#include <array>
#include <cmath>
#include <cstddef>
#include <exception>
#include <initializer_list>
#include <iostream>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

int failures = 0;

#define CHECK(condition)                                                            \
    do {                                                                            \
        if (!(condition)) {                                                         \
            std::cerr << __FILE__ << ':' << __LINE__ << ": CHECK failed: "         \
                      << #condition << '\n';                                       \
            ++failures;                                                             \
        }                                                                           \
    } while (false)

#define CHECK_NEAR(actual, expected, tolerance)                                     \
    do {                                                                            \
        const double check_actual = static_cast<double>(actual);                    \
        const double check_expected = static_cast<double>(expected);                \
        if (!std::isfinite(check_actual) ||                                         \
            std::abs(check_actual - check_expected) > static_cast<double>(tolerance)) { \
            std::cerr << __FILE__ << ':' << __LINE__ << ": expected "             \
                      << check_expected << ", got " << check_actual << '\n';       \
            ++failures;                                                             \
        }                                                                           \
    } while (false)

template <typename Exception, typename Function>
void check_throws(Function&& function, const char* description) {
    try {
        function();
        std::cerr << "Expected exception was not thrown: " << description << '\n';
        ++failures;
    } catch (const Exception&) {
    } catch (const std::exception& error) {
        std::cerr << "Wrong exception for " << description << ": " << error.what() << '\n';
        ++failures;
    }
}

jarvis::tensor::Tensor make_tensor(std::vector<std::size_t> shape,
                                   std::initializer_list<float> values) {
    return jarvis::tensor::Tensor::from_f32(
        std::move(shape), std::span<const float>(values.begin(), values.size()));
}

void test_rank_three_linear_and_views() {
    using namespace jarvis::tensor;
    using namespace jarvis::tensor::ops;

    const Tensor weight = make_tensor({2, 3}, {1.0F, 2.0F, 3.0F,
                                               -1.0F, 0.5F, 2.0F});
    const Tensor input = make_tensor({2, 2, 3}, {
        1.0F, 0.0F, 2.0F, -1.0F, 3.0F, 1.0F,
        2.0F, 2.0F, 2.0F, 0.0F, -2.0F, 1.0F});
    const Tensor actual = linear(weight, input);
    const float expected[] = {7.0F, 3.0F, 8.0F, 4.5F,
                              12.0F, 3.0F, -1.0F, 1.0F};
    CHECK(actual.shape() == std::vector<std::size_t>({2, 2, 2}));
    CHECK(actual.type() == DataType::F32);
    for (std::size_t index = 0; index < actual.element_count(); ++index) {
        CHECK_NEAR(actual.get(index), expected[index], 1e-6);
    }

    const Tensor base = make_tensor({2, 3, 4}, {
        1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12,
        13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24});
    const Tensor strided_input = base.transpose(1, 2); // [2,4,3], non-contiguous
    const Tensor strided_weight = make_tensor({3, 2}, {
        1.0F, -1.0F, 2.0F, 0.5F, -0.25F, 3.0F}).transpose(0, 1);
    CHECK(strided_input.shape() == std::vector<std::size_t>({2, 4, 3}));
    CHECK(!strided_input.is_contiguous());
    CHECK(!strided_weight.is_contiguous());
    const Tensor strided_output = linear(strided_weight, strided_input);
    CHECK(strided_output.shape() == std::vector<std::size_t>({2, 4, 2}));
    for (std::size_t row = 0; row < 8; ++row) {
        for (std::size_t out = 0; out < 2; ++out) {
            float reference = 0.0F;
            for (std::size_t in = 0; in < 3; ++in) {
                reference += strided_weight.get(out * 3 + in) *
                             strided_input.get(row * 3 + in);
            }
            CHECK_NEAR(strided_output.get(row * 2 + out), reference, 1e-6);
        }
    }

    Tensor bf16_weight = Tensor::allocate({2, 3}, DataType::BF16);
    const float bf16_values[] = {0.5F, -1.0F, 2.0F, 1.5F, 0.25F, -0.5F};
    for (std::size_t index = 0; index < 6; ++index) {
        bf16_weight.set(index, bf16_values[index]);
    }
    const Tensor bf16_projection = linear(bf16_weight, input);
    const Tensor bf16_reference = linear_reference(bf16_weight, input);
    CHECK(bf16_projection.shape() == std::vector<std::size_t>({2, 2, 2}));
    for (std::size_t index = 0; index < bf16_projection.element_count(); ++index) {
        CHECK_NEAR(bf16_projection.get(index), bf16_reference.get(index), 0.0);
    }

    std::vector<float> long_weight_values(7U * 13U);
    std::vector<float> long_input_values(2U * 3U * 13U);
    for (std::size_t index = 0; index < long_weight_values.size(); ++index) {
        long_weight_values[index] = static_cast<float>(static_cast<int>((index * 7U) % 17U) - 8) * 0.03125F;
    }
    for (std::size_t index = 0; index < long_input_values.size(); ++index) {
        long_input_values[index] = static_cast<float>(static_cast<int>((index * 11U) % 19U) - 9) * 0.0625F;
    }
    const Tensor long_weight = Tensor::from_f32({7, 13}, long_weight_values);
    const Tensor long_input = Tensor::from_f32({2, 3, 13}, long_input_values);
    const Tensor dispatched = linear(long_weight, long_input);
    const Tensor reference = linear_reference(long_weight, long_input);
    CHECK(dispatched.shape() == std::vector<std::size_t>({2, 3, 7}));
    for (std::size_t index = 0; index < dispatched.element_count(); ++index) {
        CHECK_NEAR(dispatched.get(index), reference.get(index), 3e-6);
    }

    check_throws<std::invalid_argument>(
        [&] { (void)linear(weight, make_tensor({2}, {1, 2})); },
        "linear rejects mismatched input width");
    check_throws<std::invalid_argument>(
        [&] { (void)linear(weight, make_tensor({}, {1})); },
        "linear rejects rank-zero input");
}

void test_embedding_lookup() {
    using namespace jarvis::tensor;
    using namespace jarvis::tensor::ops;

    auto memory = std::make_shared<jarvis::memory::MemoryManager>(256);
    const std::array<float, 12> embedding_values{{
        0.0F, 0.5F, 1.0F, 1.5F, 2.0F, 2.5F,
        3.0F, 3.5F, 4.0F, 4.5F, 5.0F, 5.5F}};
    const Tensor embedding = Tensor::from_f32({4, 3}, embedding_values, memory);
    const Tensor ids = make_tensor({2, 2}, {2.0F, 0.0F, 3.0F, 1.0F});
    const Tensor hidden = embedding_lookup(embedding, ids);
    const float expected[] = {3.0F, 3.5F, 4.0F, 0.0F, 0.5F, 1.0F,
                              4.5F, 5.0F, 5.5F, 1.5F, 2.0F, 2.5F};
    CHECK(hidden.shape() == std::vector<std::size_t>({2, 2, 3}));
    CHECK(hidden.type() == DataType::F32);
    CHECK(memory->used_bytes() == 96U);
    for (std::size_t index = 0; index < hidden.element_count(); ++index) {
        CHECK_NEAR(hidden.get(index), expected[index], 0.0);
    }
    {
        Tensor bf16_embedding = Tensor::allocate({4, 3}, DataType::BF16);
        for (std::size_t index = 0; index < bf16_embedding.element_count(); ++index) {
            bf16_embedding.set(index, static_cast<float>(index) * 0.5F);
        }
        const Tensor bf16_hidden = embedding_lookup(bf16_embedding, ids);
        CHECK(bf16_hidden.type() == DataType::F32);
        CHECK_NEAR(bf16_hidden.get(0), 3.0, 0.0);
        CHECK_NEAR(bf16_hidden.get(11), 2.5, 0.0);
    }

    const Tensor id_base = make_tensor({2, 3}, {0, 1, 2, 3, 2, 1});
    const Tensor strided_ids = id_base.transpose(0, 1);
    const Tensor strided_hidden = embedding_lookup(embedding, strided_ids);
    CHECK(strided_hidden.shape() == std::vector<std::size_t>({3, 2, 3}));
    CHECK_NEAR(strided_hidden.get(0), 0.0, 0.0);
    CHECK_NEAR(strided_hidden.get(3), 4.5, 0.0);
    CHECK_NEAR(strided_hidden.get(15), 1.5, 0.0);

    check_throws<std::out_of_range>(
        [&] { (void)embedding_lookup(embedding, make_tensor({1, 1}, {4.0F})); },
        "embedding rejects ID equal to vocabulary size");
    check_throws<std::out_of_range>(
        [&] { (void)embedding_lookup(embedding, make_tensor({1, 1}, {-1.0F})); },
        "embedding rejects negative ID");
    check_throws<std::out_of_range>(
        [&] { (void)embedding_lookup(embedding, make_tensor({1, 1}, {1.5F})); },
        "embedding rejects fractional ID");
    check_throws<std::out_of_range>(
        [&] {
            const std::array<float, 1> bad_value{{std::numeric_limits<float>::quiet_NaN()}};
            const Tensor bad = Tensor::from_f32({1, 1}, bad_value);
            (void)embedding_lookup(embedding, bad);
        },
        "embedding rejects NaN ID");
    check_throws<std::invalid_argument>(
        [&] {
            const Tensor bad = Tensor::allocate({1, 1}, DataType::BF16);
            (void)embedding_lookup(embedding, bad);
        },
        "embedding rejects inexact BF16 token IDs");
}

void test_residual_and_contiguous_copy() {
    using namespace jarvis::tensor;
    using namespace jarvis::tensor::ops;

    const Tensor lhs = make_tensor({2, 2}, {1, 2, 3, 4});
    const Tensor rhs = make_tensor({2, 2}, {-1, 0.5F, 2, 3});
    const Tensor result = residual_add(lhs, rhs);
    CHECK(result.shape() == lhs.shape());
    const float expected[] = {0, 2.5F, 5, 7};
    for (std::size_t index = 0; index < result.element_count(); ++index) {
        CHECK_NEAR(result.get(index), expected[index], 0.0);
    }
    check_throws<std::invalid_argument>(
        [&] { (void)residual_add(make_tensor({2, 1}, {1, 2}), make_tensor({1, 2}, {3, 4})); },
        "residual addition rejects broadcast-only shape match");

    const Tensor source = make_tensor({2, 3}, {1, 2, 3, 4, 5, 6});
    const Tensor transposed = source.transpose(0, 1);
    Tensor copy = contiguous_copy(transposed);
    CHECK(copy.is_contiguous());
    CHECK(copy.shape() == std::vector<std::size_t>({3, 2}));
    CHECK(copy.type() == transposed.type());
    CHECK(copy.data() != transposed.data());
    for (std::size_t index = 0; index < copy.element_count(); ++index) {
        CHECK_NEAR(copy.get(index), transposed.get(index), 0.0);
    }
    copy.set(0, -100.0F);
    CHECK_NEAR(source.get(0), 1.0, 0.0);

    Tensor bf16 = Tensor::allocate({2, 2}, DataType::BF16);
    bf16.set(0, 1.0F);
    bf16.set(1, 1.5F);
    bf16.set(2, 2.0F);
    bf16.set(3, 2.5F);
    const Tensor bf16_copy = contiguous_copy(bf16.transpose(0, 1));
    CHECK(bf16_copy.type() == DataType::BF16);
    CHECK(bf16_copy.is_contiguous());
    CHECK_NEAR(bf16_copy.get(1), 2.0, 0.0);
}

}  // namespace

int main() {
    try {
        test_rank_three_linear_and_views();
        test_embedding_lookup();
        test_residual_and_contiguous_copy();
    } catch (const std::exception& error) {
        std::cerr << "Unexpected tensor op test exception: " << error.what() << '\n';
        return 1;
    }
    if (failures != 0) {
        std::cerr << failures << " Qwen3 transformer op check(s) failed\n";
        return 1;
    }
    std::cout << "Qwen3 transformer tensor-op checks passed.\n";
    return 0;
}
