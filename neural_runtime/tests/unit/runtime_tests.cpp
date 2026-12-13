#include "jarvis/backend/cpu/cpu_features.h"
#include "jarvis/memory/memory_manager.h"
#include "jarvis/runtime/runtime.h"
#include "jarvis/tensor/ops.h"
#include "jarvis/tensor/tensor.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <initializer_list>
#include <iostream>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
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
        if (std::abs(check_actual - check_expected) > static_cast<double>(tolerance)) { \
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

void test_allocation_and_views() {
    using jarvis::tensor::DataType;
    using jarvis::tensor::Tensor;

    Tensor input = make_tensor({2, 3}, {1, 2, 3, 4, 5, 6});
    CHECK(input.valid());
    CHECK(input.rank() == 2);
    CHECK(input.element_count() == 6);
    CHECK(input.type() == DataType::F32);
    CHECK(input.is_contiguous());
    CHECK(reinterpret_cast<std::uintptr_t>(input.data()) %
              jarvis::tensor::kTensorAlignment == 0);

    Tensor transposed = input.transpose(0, 1);
    CHECK(transposed.shape() == std::vector<std::size_t>({3, 2}));
    CHECK(!transposed.is_contiguous());
    const float expected[] = {1, 4, 2, 5, 3, 6};
    for (std::size_t i = 0; i < 6; ++i) {
        CHECK_NEAR(transposed.get(i), expected[i], 0.0);
    }
    transposed.set(1, 40.0F);
    CHECK_NEAR(input.get(3), 40.0, 0.0);
    check_throws<std::invalid_argument>(
        [&] { (void)transposed.reshape({6}); }, "reshape of non-contiguous view");
    check_throws<std::out_of_range>(
        [&] { (void)input.transpose(0, 2); }, "transpose axis bounds");
    check_throws<std::out_of_range>(
        [&] { (void)input.view({4}, {1}, 4); }, "view cannot escape parent interval");

    Tensor reshaped = input.reshape({3, 2});
    CHECK(reshaped.is_contiguous());
    CHECK(reshaped.shape() == std::vector<std::size_t>({3, 2}));
    CHECK_NEAR(reshaped.get(5), 6.0, 0.0);

    Tensor empty = Tensor::allocate({2, 0, 4});
    CHECK(empty.valid());
    CHECK(empty.element_count() == 0);
    CHECK(empty.data() == nullptr);
}

void test_little_endian_tensor_import() {
    using jarvis::tensor::DataType;
    using jarvis::tensor::Tensor;

    const std::vector<std::byte> f32_bytes{
        std::byte{0x00}, std::byte{0x00}, std::byte{0x80}, std::byte{0x3f}};
    const Tensor f32 = Tensor::from_little_endian_bytes({1}, DataType::F32, f32_bytes);
    CHECK(f32.type() == DataType::F32);
    CHECK(f32.get(0) == 1.0F);

    const std::vector<std::byte> bf16_bytes{
        std::byte{0xc0}, std::byte{0x3f}, std::byte{0x20}, std::byte{0x40}};
    const Tensor bf16 = Tensor::from_little_endian_bytes({2}, DataType::BF16, bf16_bytes);
    CHECK(bf16.type() == DataType::BF16);
    CHECK(bf16.get(0) == 1.5F);
    CHECK(bf16.get(1) == 2.5F);

    check_throws<std::invalid_argument>(
        [&] { (void)Tensor::from_little_endian_bytes({2}, DataType::F32, f32_bytes); },
        "little-endian payload length must match tensor shape and dtype");
    check_throws<std::invalid_argument>(
        [&] {
            (void)Tensor::from_little_endian_bytes(
                {1}, static_cast<DataType>(255), f32_bytes);
        },
        "little-endian import rejects unsupported dtypes");

    const Tensor empty = Tensor::from_little_endian_bytes(
        {0, 4}, DataType::F32, std::span<const std::byte>{});
    CHECK(empty.valid());
    CHECK(empty.shape() == std::vector<std::size_t>({0, 4}));
    CHECK(empty.element_count() == 0);
}

void test_bf16_and_memory_budget() {
    using jarvis::memory::MemoryManager;
    using jarvis::tensor::DataType;
    using jarvis::tensor::Tensor;

    auto memory = std::make_shared<MemoryManager>(64);
    {
        Tensor tensor = Tensor::allocate({16}, DataType::F32, memory);
        CHECK(memory->used_bytes() == 64);
        CHECK(memory->peak_used_bytes() == 64);
        CHECK(tensor.storage_bytes() == 64);
        Tensor view = tensor.view({4}, {1}, 12);
        CHECK(view.element_count() == 4);
        check_throws<std::bad_alloc>(
            [&] { (void)Tensor::allocate({1}, DataType::F32, memory); },
            "allocation must honor memory budget");
        CHECK(memory->allocation_failures() == 1U);
    }
    CHECK(memory->used_bytes() == 0);
    CHECK(memory->peak_used_bytes() == 64U);

    Tensor bf16 = Tensor::allocate({3}, DataType::BF16);
    bf16.set(0, 1.0F);
    bf16.set(1, 1.00390625F);  // halfway: ties to the even BF16 mantissa
    bf16.set(2, 1.01171875F);  // halfway: rounds to the next even mantissa
    CHECK_NEAR(bf16.get(0), 1.0, 0.0);
    CHECK_NEAR(bf16.get(1), 1.0, 0.0);
    CHECK_NEAR(bf16.get(2), 1.015625, 0.0);

    Tensor bf16_lhs = Tensor::allocate({1, 2}, DataType::BF16);
    bf16_lhs.set(0, 1.5F);
    bf16_lhs.set(1, 2.5F);
    Tensor bf16_rhs = make_tensor({2, 1}, {2.0F, 4.0F});
    const Tensor bf16_product = jarvis::tensor::ops::matmul(bf16_lhs, bf16_rhs);
    CHECK_NEAR(bf16_product.get(0), 13.0, 0.0);

    Tensor special = Tensor::allocate({2}, DataType::BF16);
    special.set(0, std::numeric_limits<float>::infinity());
    special.set(1, std::numeric_limits<float>::quiet_NaN());
    CHECK(std::isinf(special.get(0)));
    CHECK(std::isnan(special.get(1)));
}

void test_tensor_ops() {
    using namespace jarvis::tensor;
    using namespace jarvis::tensor::ops;

    Tensor lhs = make_tensor({2, 3}, {1, 2, 3, 4, 5, 6});
    Tensor rhs = make_tensor({3, 2}, {7, 8, 9, 10, 11, 12});
    Tensor product = matmul(lhs, rhs);
    const float expected_product[] = {58, 64, 139, 154};
    CHECK(product.shape() == std::vector<std::size_t>({2, 2}));
    for (std::size_t i = 0; i < 4; ++i) {
        CHECK_NEAR(product.get(i), expected_product[i], 1e-5);
    }

    Tensor transposed_lhs = lhs.transpose(0, 1);
    Tensor vector = make_tensor({2, 1}, {1, 10});
    Tensor transposed_product = matmul(transposed_lhs, vector);
    CHECK_NEAR(transposed_product.get(0), 41.0, 0.0);
    CHECK_NEAR(transposed_product.get(1), 52.0, 0.0);
    CHECK_NEAR(transposed_product.get(2), 63.0, 0.0);

    Tensor add_result = add(make_tensor({2}, {1, 2}), make_tensor({2}, {3, 4}));
    CHECK_NEAR(add_result.get(0), 4.0, 0.0);
    CHECK_NEAR(add_result.get(1), 6.0, 0.0);
    check_throws<std::invalid_argument>(
        [&] { (void)add(make_tensor({2}, {1, 2}), make_tensor({3}, {3, 4, 5})); },
        "add incompatible broadcast dimensions");

    Tensor activation = silu(make_tensor({3}, {-1.0F, 0.0F, 1.0F}));
    CHECK_NEAR(activation.get(0), -0.26894143, 1e-6);
    CHECK_NEAR(activation.get(1), 0.0, 0.0);
    CHECK_NEAR(activation.get(2), 0.73105858, 1e-6);

    Tensor normalized = rms_norm(make_tensor({2}, {3, 4}), make_tensor({2}, {1, 2}), 1e-6F);
    CHECK_NEAR(normalized.get(0), 0.8485281, 2e-6);
    CHECK_NEAR(normalized.get(1), 2.2627416, 3e-6);
    CHECK_NEAR(sum(make_tensor({3}, {1, 2, 3})), 6.0, 0.0);

    check_throws<std::invalid_argument>(
        [&] { (void)matmul(lhs, make_tensor({4, 1}, {1, 2, 3, 4})); },
        "matmul inner dimension mismatch");
    check_throws<std::invalid_argument>(
        [&] { (void)rms_norm(lhs, make_tensor({3}, {1, 1, 1}), 0.0F); },
        "RMSNorm epsilon validation");
}

void test_linear_and_matrix_kernel_parity() {
    using namespace jarvis::tensor;
    using namespace jarvis::tensor::ops;

    std::vector<float> lhs_values(5U * 13U);
    std::vector<float> rhs_values(13U * 19U);
    for (std::size_t index = 0; index < lhs_values.size(); ++index) {
        lhs_values[index] = static_cast<float>(static_cast<int>((index * 7U) % 19U) - 9) * 0.03125F;
    }
    for (std::size_t index = 0; index < rhs_values.size(); ++index) {
        rhs_values[index] = static_cast<float>(static_cast<int>((index * 11U) % 23U) - 11) * 0.015625F;
    }
    Tensor lhs = Tensor::from_f32({5, 13}, lhs_values);
    Tensor rhs = Tensor::from_f32({13, 19}, rhs_values);
    const Tensor accelerated_product = matmul(lhs, rhs);
    const Tensor scalar_product = matmul_reference(lhs, rhs);
    CHECK(accelerated_product.shape() == std::vector<std::size_t>({5, 19}));
    for (std::size_t index = 0; index < scalar_product.element_count(); ++index) {
        CHECK_NEAR(accelerated_product.get(index), scalar_product.get(index), 2e-6);
    }

    std::vector<float> weight_values(9U * 17U);
    std::vector<float> input_values(3U * 17U);
    for (std::size_t index = 0; index < weight_values.size(); ++index) {
        weight_values[index] = static_cast<float>(static_cast<int>((index * 5U) % 17U) - 8) * 0.0625F;
    }
    for (std::size_t index = 0; index < input_values.size(); ++index) {
        input_values[index] = static_cast<float>(static_cast<int>((index * 13U) % 29U) - 14) * 0.03125F;
    }
    Tensor weight = Tensor::from_f32({9, 17}, weight_values);
    Tensor input = Tensor::from_f32({3, 17}, input_values);
    const Tensor accelerated_linear = linear(weight, input);
    const Tensor scalar_linear = linear_reference(weight, input);
    CHECK(accelerated_linear.shape() == std::vector<std::size_t>({3, 9}));
    for (std::size_t index = 0; index < scalar_linear.element_count(); ++index) {
        CHECK_NEAR(accelerated_linear.get(index), scalar_linear.get(index), 2e-6);
    }

    Tensor single_input = Tensor::from_f32(
        {17}, std::span<const float>(input_values.data(), 17));
    const Tensor single_output = linear(weight, single_input);
    CHECK(single_output.shape() == std::vector<std::size_t>({9}));
    for (std::size_t index = 0; index < 9; ++index) {
        CHECK_NEAR(single_output.get(index), scalar_linear.get(index), 2e-6);
    }

    Tensor bf16_weight = Tensor::allocate({2, 9}, DataType::BF16);
    Tensor bf16_input = Tensor::allocate({9}, DataType::BF16);
    for (std::size_t index = 0; index < bf16_weight.element_count(); ++index) {
        bf16_weight.set(index, static_cast<float>(static_cast<int>(index) - 5) * 0.125F);
    }
    for (std::size_t index = 0; index < bf16_input.element_count(); ++index) {
        bf16_input.set(index, static_cast<float>(static_cast<int>(index) - 4) * 0.25F);
    }
    const Tensor bf16_result = linear(bf16_weight, bf16_input);
    const Tensor bf16_reference = linear_reference(bf16_weight, bf16_input);
    for (std::size_t index = 0; index < 2; ++index) {
        CHECK_NEAR(bf16_result.get(index), bf16_reference.get(index), 0.0);
    }

    Tensor transposed_weight = Tensor::from_f32({17, 9}, weight_values).transpose(0, 1);
    const Tensor strided_linear = linear(transposed_weight, single_input);
    const Tensor strided_reference = linear_reference(transposed_weight, single_input);
    for (std::size_t index = 0; index < 9; ++index) {
        CHECK_NEAR(strided_linear.get(index), strided_reference.get(index), 0.0);
    }

    check_throws<std::invalid_argument>(
        [&] { (void)linear(weight, make_tensor({16}, {1, 2, 3, 4, 5, 6, 7, 8,
                                                      9, 10, 11, 12, 13, 14, 15, 16})); },
        "linear input dimension mismatch");
    Tensor rank_three_input = Tensor::allocate({1, 1, 17});
    const Tensor rank_three_output = linear(weight, rank_three_input);
    CHECK(rank_three_output.shape() == std::vector<std::size_t>({1, 1, 9}));
    for (std::size_t index = 0; index < rank_three_output.element_count(); ++index) {
        CHECK_NEAR(rank_three_output.get(index), 0.0, 0.0);
    }

    const auto cpu = jarvis::backend::cpu::detect_cpu_features();
    if (jarvis::backend::cpu::avx2_fma_kernels_available()) {
        CHECK(cpu.os_avx_state && cpu.avx2 && cpu.fma3);
    }
}

void test_broadcast_reduction_and_softmax() {
    using namespace jarvis::tensor;
    using namespace jarvis::tensor::ops;

    Tensor columns = make_tensor({2, 1}, {1.0F, 2.0F});
    Tensor row = make_tensor({1, 3}, {10.0F, 20.0F, 30.0F});
    Tensor broadcast_sum = add(columns, row);
    CHECK(broadcast_sum.shape() == std::vector<std::size_t>({2, 3}));
    const float expected_sum[] = {11, 21, 31, 12, 22, 32};
    for (std::size_t i = 0; i < 6; ++i) {
        CHECK_NEAR(broadcast_sum.get(i), expected_sum[i], 0.0);
    }

    Tensor broadcast_product = multiply(columns, row);
    const float expected_product[] = {10, 20, 30, 20, 40, 60};
    for (std::size_t i = 0; i < 6; ++i) {
        CHECK_NEAR(broadcast_product.get(i), expected_product[i], 0.0);
    }
    Tensor scalar = make_tensor({}, {2.0F});
    Tensor scalar_sum = add(scalar, columns);
    CHECK(scalar_sum.shape() == columns.shape());
    CHECK_NEAR(scalar_sum.get(0), 3.0, 0.0);
    CHECK_NEAR(scalar_sum.get(1), 4.0, 0.0);
    Tensor scaled = scale(row, 0.5F);
    CHECK_NEAR(scaled.get(0), 5.0, 0.0);
    CHECK_NEAR(scaled.get(2), 15.0, 0.0);

    Tensor input = make_tensor({2, 3}, {1, 2, 3, 4, 5, 6});
    Tensor sum_axis0 = reduce_sum(input, 0);
    CHECK(sum_axis0.shape() == std::vector<std::size_t>({3}));
    CHECK_NEAR(sum_axis0.get(0), 5.0, 0.0);
    CHECK_NEAR(sum_axis0.get(1), 7.0, 0.0);
    CHECK_NEAR(sum_axis0.get(2), 9.0, 0.0);
    Tensor sum_axis1 = reduce_sum(input, 1);
    CHECK(sum_axis1.shape() == std::vector<std::size_t>({2}));
    CHECK_NEAR(sum_axis1.get(0), 6.0, 0.0);
    CHECK_NEAR(sum_axis1.get(1), 15.0, 0.0);
    Tensor kept = reduce_sum(input, 1, true);
    CHECK(kept.shape() == std::vector<std::size_t>({2, 1}));
    CHECK_NEAR(kept.get(1), 15.0, 0.0);
    Tensor empty_reduction = reduce_sum(Tensor::allocate({2, 0, 3}), 1);
    CHECK(empty_reduction.shape() == std::vector<std::size_t>({2, 3}));
    for (std::size_t i = 0; i < empty_reduction.element_count(); ++i) {
        CHECK_NEAR(empty_reduction.get(i), 0.0, 0.0);
    }

    Tensor probabilities = softmax(make_tensor({2, 3}, {1, 2, 3, 0, 0, 0}), 1);
    CHECK_NEAR(probabilities.get(0), 0.09003057, 1e-6);
    CHECK_NEAR(probabilities.get(1), 0.24472847, 1e-6);
    CHECK_NEAR(probabilities.get(2), 0.66524096, 1e-6);
    CHECK_NEAR(probabilities.get(3), 1.0 / 3.0, 1e-6);
    CHECK_NEAR(sum(reduce_sum(probabilities, 1)), 2.0, 1e-6);

    Tensor large_logits = softmax(make_tensor({2}, {1000, 1001}), 0);
    CHECK_NEAR(large_logits.get(0), 0.26894143, 1e-6);
    CHECK_NEAR(large_logits.get(1), 0.73105858, 1e-6);
    Tensor infinities = softmax(make_tensor(
        {4}, {0.0F, std::numeric_limits<float>::infinity(),
              std::numeric_limits<float>::infinity(), 0.0F}), 0);
    CHECK_NEAR(infinities.get(0), 0.0, 0.0);
    CHECK_NEAR(infinities.get(1), 0.5, 0.0);
    CHECK_NEAR(infinities.get(2), 0.5, 0.0);
    CHECK_NEAR(infinities.get(3), 0.0, 0.0);

    const float negative_infinity = -std::numeric_limits<float>::infinity();
    Tensor all_negative_infinities = softmax(
        make_tensor({2}, {negative_infinity, negative_infinity}), 0);
    CHECK_NEAR(all_negative_infinities.get(0), 0.5, 0.0);
    CHECK_NEAR(all_negative_infinities.get(1), 0.5, 0.0);
    Tensor nan_row = softmax(
        make_tensor({2}, {std::numeric_limits<float>::quiet_NaN(), 0.0F}), 0);
    CHECK(std::isnan(nan_row.get(0)));
    CHECK(std::isnan(nan_row.get(1)));
}

void test_overflow_and_runtime_status() {
    using jarvis::tensor::Tensor;
    check_throws<std::overflow_error>(
        [] { (void)Tensor::allocate({std::numeric_limits<std::size_t>::max(), 2}); },
        "tensor shape overflow");

    jarvis::runtime::Runtime runtime({4096});
    CHECK(std::string(runtime.active_backend()) == "scalar");
    CHECK(!runtime.model_loaded());
    const std::string status = runtime.status_json();
    CHECK(status.find("\"state\":\"initialized\"") != std::string::npos);
    CHECK(status.find("\"model_loaded\":false") != std::string::npos);
    CHECK(status.find("\"memory_limit_bytes\":4096") != std::string::npos);
    const std::string kernel_status = std::string("\"avx2_fma_kernels_available\":") +
        (jarvis::backend::cpu::avx2_fma_kernels_available() ? "true" : "false");
    CHECK(status.find(kernel_status) != std::string::npos);
    (void)jarvis::backend::cpu::detect_cpu_features();
}

}  // namespace

int main() {
    test_allocation_and_views();
    test_little_endian_tensor_import();
    test_bf16_and_memory_budget();
    test_tensor_ops();
    test_linear_and_matrix_kernel_parity();
    test_broadcast_reduction_and_softmax();
    test_overflow_and_runtime_status();
    if (failures != 0) {
        std::cerr << failures << " native test(s) failed\n";
        return 1;
    }
    std::cout << "All native runtime tests passed.\n"
              << "AVX2/FMA kernels "
              << (jarvis::backend::cpu::avx2_fma_kernels_available()
                      ? "available for eligible F32 inputs.\n"
                      : "unavailable; scalar fallback remains active.\n");
    return 0;
}
