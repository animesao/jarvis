#include "jarvis/backend/cpu/cpu_features.h"
#include "jarvis/tensor/ops.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <functional>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <utility>
#include <string>
#include <vector>

namespace {

using jarvis::tensor::Tensor;
using Operation = std::function<Tensor()>;

std::vector<float> make_values(const std::size_t count, const std::size_t seed) {
    std::vector<float> values(count);
    for (std::size_t index = 0; index < count; ++index) {
        const std::size_t residue = (index * (seed * 2U + 3U) + seed) % 127U;
        values[index] = static_cast<float>(static_cast<int>(residue) - 63) / 127.0F;
    }
    return values;
}

float maximum_absolute_error(const Tensor& lhs, const Tensor& rhs) {
    if (lhs.shape() != rhs.shape()) {
        throw std::runtime_error("benchmark correctness check: output shapes differ");
    }
    float maximum = 0.0F;
    for (std::size_t index = 0; index < lhs.element_count(); ++index) {
        const float a = lhs.get(index);
        const float b = rhs.get(index);
        if (!std::isfinite(a) || !std::isfinite(b)) {
            throw std::runtime_error("benchmark correctness check: non-finite output");
        }
        maximum = std::max(maximum, std::abs(a - b));
    }
    return maximum;
}

double median(std::vector<double> samples) {
    std::sort(samples.begin(), samples.end());
    const std::size_t middle = samples.size() / 2U;
    if (samples.size() % 2U != 0) {
        return samples[middle];
    }
    return (samples[middle - 1U] + samples[middle]) * 0.5;
}

double measure_median_ms(const Operation& operation,
                         const std::size_t warmups,
                         const std::size_t repeats,
                         const std::size_t iterations,
                         Tensor& final_output) {
    for (std::size_t index = 0; index < warmups; ++index) {
        final_output = operation();
    }
    std::vector<double> samples;
    samples.reserve(repeats);
    for (std::size_t repeat = 0; repeat < repeats; ++repeat) {
        const auto start = std::chrono::steady_clock::now();
        for (std::size_t iteration = 0; iteration < iterations; ++iteration) {
            final_output = operation();
        }
        const auto finish = std::chrono::steady_clock::now();
        const double elapsed_ms = std::chrono::duration<double, std::milli>(
            finish - start).count();
        samples.push_back(elapsed_ms / static_cast<double>(iterations));
    }
    return median(std::move(samples));
}

void run_case(const std::string& name,
              const Operation& optimized,
              const Operation& reference,
              const std::size_t warmups,
              const std::size_t repeats,
              const std::size_t iterations) {
    const Tensor optimized_check = optimized();
    const Tensor reference_check = reference();
    const float max_error = maximum_absolute_error(optimized_check, reference_check);
    if (max_error > 2.0e-4F) {
        throw std::runtime_error(name + " parity check failed; max abs error=" +
                                 std::to_string(max_error));
    }

    Tensor optimized_output;
    Tensor reference_output;
    const double optimized_ms = measure_median_ms(
        optimized, warmups, repeats, iterations, optimized_output);
    const double reference_ms = measure_median_ms(
        reference, warmups, repeats, iterations, reference_output);
    const double speedup = reference_ms / optimized_ms;
    const double checksum = jarvis::tensor::ops::sum(optimized_output);

    std::cout << std::fixed << std::setprecision(3)
              << name << ":\n"
              << "  public dispatch median:      " << optimized_ms << " ms\n"
              << "  scalar reference median:     " << reference_ms << " ms\n"
              << "  reference / dispatch ratio:   " << speedup << "x\n"
              << "  max abs parity error:        " << std::scientific
              << std::setprecision(6) << max_error << '\n'
              << std::fixed << std::setprecision(3)
              << "  output checksum:             " << checksum << '\n';
}

}  // namespace

int main() {
    constexpr std::size_t warmups = 2;
    constexpr std::size_t repeats = 5;
    constexpr std::size_t iterations = 5;

    try {
        const bool fast_kernels = jarvis::backend::cpu::avx2_fma_kernels_available();
        std::cout << "Kernel benchmark (synthetic F32 tensors; no model inference)\n"
                  << "AVX2/FMA fast path: " << (fast_kernels ? "available" : "unavailable")
                  << "\nWarmups: " << warmups << ", repeats: " << repeats
                  << ", operations per repeat: " << iterations << "\n\n";

        constexpr std::size_t matmul_rows = 64;
        constexpr std::size_t matmul_inner = 256;
        constexpr std::size_t matmul_columns = 384;
        const auto lhs_values = make_values(matmul_rows * matmul_inner, 7);
        const auto rhs_values = make_values(matmul_inner * matmul_columns, 13);
        const Tensor lhs = Tensor::from_f32({matmul_rows, matmul_inner}, lhs_values);
        const Tensor rhs = Tensor::from_f32({matmul_inner, matmul_columns}, rhs_values);
        run_case(
            "matmul [64, 256] x [256, 384]",
            [&] { return jarvis::tensor::ops::matmul(lhs, rhs); },
            [&] { return jarvis::tensor::ops::matmul_reference(lhs, rhs); },
            warmups, repeats, iterations);

        constexpr std::size_t linear_rows = 4;
        constexpr std::size_t linear_outputs = 2048;
        constexpr std::size_t linear_inputs = 512;
        const auto weight_values = make_values(linear_outputs * linear_inputs, 19);
        const auto input_values = make_values(linear_rows * linear_inputs, 23);
        const Tensor weight = Tensor::from_f32({linear_outputs, linear_inputs}, weight_values);
        const Tensor input = Tensor::from_f32({linear_rows, linear_inputs}, input_values);
        run_case(
            "linear [4, 512] -> [4, 2048]",
            [&] { return jarvis::tensor::ops::linear(weight, input); },
            [&] { return jarvis::tensor::ops::linear_reference(weight, input); },
            warmups, repeats, iterations);
    } catch (const std::exception& error) {
        std::cerr << "Benchmark failed: " << error.what() << '\n';
        return 1;
    }
    return 0;
}
