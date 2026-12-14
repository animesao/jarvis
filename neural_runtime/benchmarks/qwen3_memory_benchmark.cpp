#include "jarvis/memory/memory_manager.h"
#include "jarvis/model/qwen3_transformer.h"
#include "jarvis/tensor/tensor.h"
#include "qwen3_cache_internal.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#ifndef JARVIS_BENCHMARK_BUILD_TYPE
#define JARVIS_BENCHMARK_BUILD_TYPE "unknown"
#endif
#ifndef JARVIS_BENCHMARK_COMPILER_ID
#define JARVIS_BENCHMARK_COMPILER_ID "unknown"
#endif
#ifndef JARVIS_BENCHMARK_COMPILER_VERSION
#define JARVIS_BENCHMARK_COMPILER_VERSION "unknown"
#endif

namespace {

using jarvis::memory::MemoryManager;
using jarvis::model::Qwen3AttentionMask;
using jarvis::model::Qwen3AttentionResult;
using jarvis::tensor::DataType;
using jarvis::tensor::Tensor;

struct Options final {
    std::size_t batch{1U};
    std::size_t query_heads{8U};
    std::size_t kv_heads{2U};
    std::size_t head_dim{32U};
    std::size_t query_length{64U};
    std::size_t key_length{512U};
    std::size_t kv_tokens{512U};
    std::size_t layers{2U};
    std::size_t warmups{1U};
    std::size_t samples{3U};
};

std::size_t checked_multiply(const std::size_t lhs, const std::size_t rhs,
                             const char* const label) {
    if (rhs != 0U && lhs > std::numeric_limits<std::size_t>::max() / rhs) {
        throw std::overflow_error(std::string(label) + " overflows size_t");
    }
    return lhs * rhs;
}

std::size_t parse_size(const std::string_view text, const char* const label,
                       const bool allow_zero = false) {
    if (text.empty()) {
        throw std::invalid_argument(std::string("missing value for ") + label);
    }
    std::size_t value = 0U;
    for (const char character : text) {
        if (character < '0' || character > '9') {
            throw std::invalid_argument(std::string("invalid integer for ") + label);
        }
        const std::size_t digit = static_cast<std::size_t>(character - '0');
        if (value > (std::numeric_limits<std::size_t>::max() - digit) / 10U) {
            throw std::out_of_range(std::string(label) + " overflows size_t");
        }
        value = value * 10U + digit;
    }
    if (!allow_zero && value == 0U) {
        throw std::invalid_argument(std::string(label) + " must be nonzero");
    }
    return value;
}

Options parse_options(const int argc, char** argv) {
    Options options;
    for (int index = 1; index < argc; ++index) {
        const std::string_view flag(argv[index]);
        if (index + 1 >= argc) {
            throw std::invalid_argument("benchmark option is missing its value");
        }
        const std::string_view value(argv[++index]);
        if (flag == "--batch") {
            options.batch = parse_size(value, "--batch");
        } else if (flag == "--query-heads") {
            options.query_heads = parse_size(value, "--query-heads");
        } else if (flag == "--kv-heads") {
            options.kv_heads = parse_size(value, "--kv-heads");
        } else if (flag == "--head-dim") {
            options.head_dim = parse_size(value, "--head-dim");
        } else if (flag == "--query-length") {
            options.query_length = parse_size(value, "--query-length");
        } else if (flag == "--key-length") {
            options.key_length = parse_size(value, "--key-length");
        } else if (flag == "--kv-tokens") {
            options.kv_tokens = parse_size(value, "--kv-tokens");
        } else if (flag == "--layers") {
            options.layers = parse_size(value, "--layers");
        } else if (flag == "--warmups") {
            options.warmups = parse_size(value, "--warmups", true);
        } else if (flag == "--samples") {
            options.samples = parse_size(value, "--samples");
        } else {
            throw std::invalid_argument("unknown benchmark option: " + std::string(flag));
        }
    }
    if (options.query_heads % options.kv_heads != 0U) {
        throw std::invalid_argument("--query-heads must be divisible by --kv-heads");
    }
    if (options.kv_tokens > std::numeric_limits<std::size_t>::max() -
                                jarvis::model::detail::kKVCacheSegmentTokens) {
        throw std::out_of_range("--kv-tokens leaves no room for checked context slack");
    }
    return options;
}

float deterministic_value(const std::size_t index, const std::uint32_t seed) noexcept {
    std::uint32_t bits = static_cast<std::uint32_t>(index) ^ (seed * 0x9e3779b9U);
    bits ^= bits >> 16U;
    bits *= 0x7feb352dU;
    bits ^= bits >> 15U;
    bits *= 0x846ca68bU;
    bits ^= bits >> 16U;
    const std::int32_t centered = static_cast<std::int32_t>(bits & 0xffffU) - 32768;
    return static_cast<float>(centered) / 131072.0F;
}

Tensor make_filled_tensor(const std::vector<std::size_t>& shape,
                          const std::shared_ptr<MemoryManager>& memory,
                          const std::uint32_t seed) {
    Tensor result = Tensor::allocate(shape, DataType::F32, memory);
    for (std::size_t index = 0U; index < result.element_count(); ++index) {
        result.set(index, deterministic_value(index, seed));
    }
    return result;
}

struct AttentionMeasurement final {
    double elapsed_ms{0.0};
    std::size_t transient_peak_bytes{0U};
    std::vector<float> output;
};

AttentionMeasurement measure_attention(const Options& options, const bool dense,
                                       const bool capture_output) {
    auto memory = std::make_shared<MemoryManager>();
    Tensor query = make_filled_tensor(
        {options.batch, options.query_heads, options.query_length, options.head_dim},
        memory, 0x1234U);
    Tensor key = make_filled_tensor(
        {options.batch, options.kv_heads, options.key_length, options.head_dim},
        memory, 0x5678U);
    Tensor value = make_filled_tensor(
        {options.batch, options.kv_heads, options.key_length, options.head_dim},
        memory, 0x9abcU);
    const std::size_t input_bytes = memory->used_bytes();
    const auto start = std::chrono::steady_clock::now();
    Qwen3AttentionResult result = jarvis::model::qwen3_grouped_query_attention(
        query, key, value, Qwen3AttentionMask{}, dense);
    const auto stop = std::chrono::steady_clock::now();
    if (!result.output.valid() || (dense != result.probabilities.valid())) {
        throw std::runtime_error("attention benchmark received an unexpected output shape");
    }
    const std::size_t peak = memory->peak_used_bytes();
    if (peak < input_bytes) {
        throw std::runtime_error("attention benchmark manager peak is below its inputs");
    }
    AttentionMeasurement measurement;
    measurement.elapsed_ms = std::chrono::duration<double, std::milli>(stop - start).count();
    measurement.transient_peak_bytes = peak - input_bytes;
    if (capture_output) {
        measurement.output.reserve(result.output.element_count());
        for (std::size_t index = 0U; index < result.output.element_count(); ++index) {
            measurement.output.push_back(result.output.get(index));
        }
    }
    return measurement;
}

double median(std::vector<double> values) {
    if (values.empty()) {
        throw std::invalid_argument("cannot compute a median from no samples");
    }
    std::sort(values.begin(), values.end());
    const std::size_t middle = values.size() / 2U;
    if (values.size() % 2U != 0U) {
        return values[middle];
    }
    return (values[middle - 1U] + values[middle]) / 2.0;
}

struct CacheMeasurement final {
    double elapsed_ms{0.0};
    std::size_t peak_bytes{0U};
    std::size_t final_bytes{0U};
};

Tensor append_dense_cache(const Tensor& past, const Tensor& current,
                          const std::shared_ptr<MemoryManager>& memory) {
    const std::size_t batch = past.shape()[0];
    const std::size_t heads = past.shape()[1];
    const std::size_t past_length = past.shape()[2];
    const std::size_t head_dim = past.shape()[3];
    const std::size_t current_length = current.shape()[2];
    if (past.shape()[0] != current.shape()[0] ||
        past.shape()[1] != current.shape()[1] ||
        past.shape()[3] != current.shape()[3] ||
        current_length > std::numeric_limits<std::size_t>::max() - past_length) {
        throw std::invalid_argument("benchmark dense-cache shapes are incompatible");
    }
    const std::size_t total_length = past_length + current_length;
    Tensor result = Tensor::allocate(
        {batch, heads, total_length, head_dim}, DataType::F32, memory);
    for (std::size_t batch_index = 0U; batch_index < batch; ++batch_index) {
        for (std::size_t head = 0U; head < heads; ++head) {
            for (std::size_t position = 0U; position < total_length; ++position) {
                const bool use_current = position >= past_length;
                const std::size_t source_position = use_current ? position - past_length : position;
                const Tensor& source = use_current ? current : past;
                const std::size_t source_length = use_current ? current_length : past_length;
                for (std::size_t dimension = 0U; dimension < head_dim; ++dimension) {
                    const std::size_t source_offset =
                        ((batch_index * heads + head) * source_length + source_position) *
                            head_dim +
                        dimension;
                    const std::size_t destination_offset =
                        ((batch_index * heads + head) * total_length + position) * head_dim +
                        dimension;
                    result.set(destination_offset, source.get(source_offset));
                }
            }
        }
    }
    return result;
}

std::pair<Tensor, Tensor> make_current_kv(const Options& options,
                                         const std::shared_ptr<MemoryManager>& memory,
                                         const std::size_t layer,
                                         const std::size_t token) {
    const std::uint32_t seed = static_cast<std::uint32_t>(layer * 997U + token * 31U + 7U);
    Tensor key = make_filled_tensor(
        {options.batch, options.kv_heads, 1U, options.head_dim}, memory, seed);
    Tensor value = make_filled_tensor(
        {options.batch, options.kv_heads, 1U, options.head_dim}, memory, seed ^ 0xa5a5U);
    return {std::move(key), std::move(value)};
}

CacheMeasurement measure_dense_cache(const Options& options) {
    auto memory = std::make_shared<MemoryManager>();
    std::vector<Tensor> cache_keys(options.layers);
    std::vector<Tensor> cache_values(options.layers);
    const auto start = std::chrono::steady_clock::now();
    for (std::size_t token = 0U; token < options.kv_tokens; ++token) {
        std::vector<Tensor> next_keys;
        std::vector<Tensor> next_values;
        next_keys.reserve(options.layers);
        next_values.reserve(options.layers);
        for (std::size_t layer = 0U; layer < options.layers; ++layer) {
            auto [current_key, current_value] = make_current_kv(options, memory, layer, token);
            if (token == 0U) {
                next_keys.push_back(std::move(current_key));
                next_values.push_back(std::move(current_value));
            } else {
                next_keys.push_back(append_dense_cache(cache_keys[layer], current_key, memory));
                next_values.push_back(append_dense_cache(cache_values[layer], current_value, memory));
            }
        }
        cache_keys = std::move(next_keys);
        cache_values = std::move(next_values);
    }
    const auto stop = std::chrono::steady_clock::now();
    return CacheMeasurement{
        std::chrono::duration<double, std::milli>(stop - start).count(),
        memory->peak_used_bytes(), memory->used_bytes()};
}

CacheMeasurement measure_chunked_cache(const Options& options) {
    auto memory = std::make_shared<MemoryManager>();
    std::vector<std::vector<Tensor>> cache_keys(options.layers);
    std::vector<std::vector<Tensor>> cache_values(options.layers);
    std::vector<std::vector<std::size_t>> segment_lengths(options.layers);
    const std::size_t maximum_length = options.kv_tokens +
                                       jarvis::model::detail::kKVCacheSegmentTokens;
    const auto start = std::chrono::steady_clock::now();
    for (std::size_t token = 0U; token < options.kv_tokens; ++token) {
        std::vector<std::vector<Tensor>> next_keys(options.layers);
        std::vector<std::vector<Tensor>> next_values(options.layers);
        std::vector<std::vector<std::size_t>> next_lengths(options.layers);
        for (std::size_t layer = 0U; layer < options.layers; ++layer) {
            auto [current_key, current_value] = make_current_kv(options, memory, layer, token);
            jarvis::model::detail::append_cache_segments(
                current_key, current_value, cache_keys[layer], cache_values[layer],
                segment_lengths[layer], token, maximum_length, memory,
                next_keys[layer], next_values[layer], next_lengths[layer]);
        }
        cache_keys = std::move(next_keys);
        cache_values = std::move(next_values);
        segment_lengths = std::move(next_lengths);
    }
    const auto stop = std::chrono::steady_clock::now();
    return CacheMeasurement{
        std::chrono::duration<double, std::milli>(stop - start).count(),
        memory->peak_used_bytes(), memory->used_bytes()};
}

double max_absolute_delta(const std::vector<float>& lhs, const std::vector<float>& rhs) {
    if (lhs.size() != rhs.size()) {
        throw std::runtime_error("attention benchmark outputs have different element counts");
    }
    double maximum = 0.0;
    for (std::size_t index = 0U; index < lhs.size(); ++index) {
        if (!std::isfinite(lhs[index]) || !std::isfinite(rhs[index])) {
            throw std::runtime_error("attention benchmark produced a non-finite output");
        }
        maximum = std::max(maximum, std::abs(static_cast<double>(lhs[index]) - rhs[index]));
    }
    return maximum;
}

void run(const Options& options) {
    std::vector<double> dense_attention_ms;
    std::vector<double> online_attention_ms;
    std::vector<double> dense_cache_ms;
    std::vector<double> chunked_cache_ms;
    std::size_t dense_attention_peak = 0U;
    std::size_t online_attention_peak = 0U;
    std::size_t dense_cache_peak = 0U;
    std::size_t dense_cache_final = 0U;
    std::size_t chunked_cache_peak = 0U;
    std::size_t chunked_cache_final = 0U;
    std::vector<float> dense_output;
    std::vector<float> online_output;

    for (std::size_t warmup = 0U; warmup < options.warmups; ++warmup) {
        (void)measure_attention(options, true, false);
        (void)measure_attention(options, false, false);
        (void)measure_dense_cache(options);
        (void)measure_chunked_cache(options);
    }
    for (std::size_t sample = 0U; sample < options.samples; ++sample) {
        const AttentionMeasurement dense = measure_attention(options, true, sample == 0U);
        const AttentionMeasurement online = measure_attention(options, false, sample == 0U);
        dense_attention_ms.push_back(dense.elapsed_ms);
        online_attention_ms.push_back(online.elapsed_ms);
        dense_attention_peak = std::max(dense_attention_peak, dense.transient_peak_bytes);
        online_attention_peak = std::max(online_attention_peak, online.transient_peak_bytes);
        if (sample == 0U) {
            dense_output = dense.output;
            online_output = online.output;
        }
        const CacheMeasurement dense_cache = measure_dense_cache(options);
        const CacheMeasurement chunked_cache = measure_chunked_cache(options);
        dense_cache_ms.push_back(dense_cache.elapsed_ms);
        chunked_cache_ms.push_back(chunked_cache.elapsed_ms);
        dense_cache_peak = std::max(dense_cache_peak, dense_cache.peak_bytes);
        dense_cache_final = dense_cache.final_bytes;
        chunked_cache_peak = std::max(chunked_cache_peak, chunked_cache.peak_bytes);
        chunked_cache_final = chunked_cache.final_bytes;
    }

    const std::size_t score_elements = checked_multiply(
        checked_multiply(options.batch, options.query_heads, "attention scores"),
        checked_multiply(options.query_length, options.key_length, "attention scores"),
        "attention scores");
    const std::size_t dense_score_bytes = checked_multiply(
        score_elements, sizeof(float), "dense attention score bytes");
    const std::size_t output_elements = checked_multiply(
        checked_multiply(options.batch, options.query_heads, "attention output"),
        checked_multiply(options.query_length, options.head_dim, "attention output"),
        "attention output");
    const std::size_t output_bytes = checked_multiply(
        output_elements, sizeof(float), "attention output bytes");
    const std::size_t cache_bytes_per_token = checked_multiply(
        checked_multiply(
            checked_multiply(options.batch, options.layers, "cache bytes per token"),
            options.kv_heads, "cache bytes per token"),
        checked_multiply(options.head_dim, 2U * sizeof(float), "cache bytes per token"),
        "cache bytes per token");
    const std::size_t dense_cache_payload = checked_multiply(
        cache_bytes_per_token, options.kv_tokens, "dense cache payload");
    const double delta = max_absolute_delta(dense_output, online_output);

#if defined(_WIN32)
    constexpr const char* platform = "windows";
#elif defined(__APPLE__)
    constexpr const char* platform = "macos";
#elif defined(__linux__)
    constexpr const char* platform = "linux";
#else
    constexpr const char* platform = "unknown";
#endif

    std::cout << "{\n"
              << "  \"scope\":\"deterministic synthetic native attention/cache microbenchmarks; no model readiness or production inference claim\",\n"
              << "  \"environment\":{\"platform\":\"" << platform
              << "\",\"compiler\":\"" << JARVIS_BENCHMARK_COMPILER_ID << ' '
              << JARVIS_BENCHMARK_COMPILER_VERSION << "\",\"build_type\":\""
              << JARVIS_BENCHMARK_BUILD_TYPE << "\",\"warmups\":" << options.warmups
              << ",\"samples\":" << options.samples << "},\n"
              << "  \"attention\":{\"batch\":" << options.batch
              << ",\"query_heads\":" << options.query_heads
              << ",\"kv_heads\":" << options.kv_heads
              << ",\"head_dim\":" << options.head_dim
              << ",\"query_length\":" << options.query_length
              << ",\"key_length\":" << options.key_length
              << ",\"before_dense_median_ms\":" << median(dense_attention_ms)
              << ",\"after_online_median_ms\":" << median(online_attention_ms)
              << ",\"max_abs_output_delta\":" << delta
              << ",\"dense_score_probability_tensor_bytes\":" << dense_score_bytes
              << ",\"online_score_probability_tensor_bytes\":0"
              << ",\"output_tensor_bytes\":" << output_bytes
              << ",\"before_transient_accounted_tensor_peak_bytes\":"
              << dense_attention_peak
              << ",\"after_transient_accounted_tensor_peak_bytes\":"
              << online_attention_peak << "},\n"
              << "  \"kv_cache\":{\"batch\":" << options.batch
              << ",\"kv_heads\":" << options.kv_heads
              << ",\"head_dim\":" << options.head_dim
              << ",\"layers\":" << options.layers
              << ",\"tokens\":" << options.kv_tokens
              << ",\"segment_capacity_tokens\":"
              << jarvis::model::detail::kKVCacheSegmentTokens
              << ",\"before_dense_append_median_ms\":" << median(dense_cache_ms)
              << ",\"after_chunked_append_median_ms\":" << median(chunked_cache_ms)
              << ",\"dense_cache_payload_bytes\":" << dense_cache_payload
              << ",\"before_accounted_tensor_peak_bytes\":" << dense_cache_peak
              << ",\"after_accounted_tensor_peak_bytes\":" << chunked_cache_peak
              << ",\"before_final_accounted_tensor_bytes\":" << dense_cache_final
              << ",\"after_final_accounted_tensor_bytes\":" << chunked_cache_final
              << "},\n"
              << "  \"accounting\":\"MemoryManager Tensor payload only; results exclude model weights, activations, ordinary vector and O(D) online accumulator scratch, allocator overhead, and RSS\"\n"
              << "}\n";
}

}  // namespace

int main(int argc, char** argv) {
    try {
        run(parse_options(argc, argv));
    } catch (const std::exception& error) {
        std::cerr << "Qwen3 memory benchmark failed: " << error.what() << '\n';
        return 2;
    }
    return 0;
}
