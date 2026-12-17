#include "jarvis/memory/memory_manager.h"
#include "jarvis/model/qwen3_checkpoint.h"
#include "jarvis/model/qwen3_model.h"
#include "jarvis/model/qwen3_transformer.h"
#include "jarvis/model/qwen3_weights.h"
#include "jarvis/tensor/tensor.h"

#include "transformer_fixture_helpers.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

using jarvis::model::Qwen3Checkpoint;
using jarvis::model::Qwen3Config;
using jarvis::model::Qwen3KVCache;
using jarvis::model::Qwen3Model;
using jarvis::model::Qwen3ModelError;
using jarvis::model::Qwen3SamplingOptions;
using jarvis::model::Qwen3TokenGenerator;
using jarvis::model::Qwen3Weights;
using jarvis::tensor::DataType;
using jarvis::tensor::Tensor;

#ifndef JARVIS_QWEN3_MODEL_NUMPY_GOLDEN_FILE
#error "JARVIS_QWEN3_MODEL_NUMPY_GOLDEN_FILE must point to the checked-in NumPy fixture"
#endif

int failures = 0;
std::atomic<unsigned long long> directory_counter{0};

#define CHECK(condition)                                                                           \
    do {                                                                                           \
        if (!(condition)) {                                                                        \
            std::cerr << __FILE__ << ':' << __LINE__ << ": CHECK failed: " << #condition << '\n';  \
            ++failures;                                                                            \
        }                                                                                          \
    } while (false)

class TemporaryModelDirectory final {
public:
    TemporaryModelDirectory() {
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        const auto id = directory_counter.fetch_add(1, std::memory_order_relaxed);
        path_ = std::filesystem::temp_directory_path() /
                ("jarvis_qwen3_model_" + std::to_string(stamp) + "_" + std::to_string(id));
        std::filesystem::create_directories(path_);
        if (!std::filesystem::is_directory(path_)) {
            throw std::runtime_error("could not create synthetic model directory");
        }
    }
    TemporaryModelDirectory(const TemporaryModelDirectory&) = delete;
    TemporaryModelDirectory& operator=(const TemporaryModelDirectory&) = delete;
    ~TemporaryModelDirectory() {
        std::error_code ignored;
        std::filesystem::remove_all(path_, ignored);
    }
    [[nodiscard]] const std::filesystem::path& path() const noexcept { return path_; }

private:
    std::filesystem::path path_;
};

enum class Precision {
    F32,
    BF16,
    Mixed,
};

struct SyntheticWeight final {
    std::string name;
    std::vector<std::size_t> shape;
    std::vector<float> values;
    DataType type{DataType::F32};
};

struct BuiltModel final {
    Qwen3Model model;
    std::vector<SyntheticWeight> weights;
};

void write_text(const std::filesystem::path& path, const std::string& text) {
    std::ofstream output(path, std::ios::binary | std::ios::trunc);
    if (!output) {
        throw std::runtime_error("could not create synthetic config file");
    }
    output.write(text.data(), static_cast<std::streamsize>(text.size()));
    output.close();
    if (!output) {
        throw std::runtime_error("could not write synthetic config file");
    }
}

std::uint32_t stable_hash(const std::string_view text) noexcept {
    std::uint32_t hash = 2166136261U;
    for (const unsigned char character : text) {
        hash = (hash ^ character) * 16777619U;
    }
    return hash;
}

bool is_norm_weight(const std::string_view name) noexcept {
    return name.find("norm.weight") != std::string_view::npos;
}

DataType weight_type(const Precision precision, const std::size_t index) noexcept {
    if (precision == Precision::BF16 || (precision == Precision::Mixed && index % 3U == 1U)) {
        return DataType::BF16;
    }
    return DataType::F32;
}

SyntheticWeight make_weight(std::string name, std::vector<std::size_t> shape,
                            const std::size_t index, const Precision precision) {
    std::size_t count = 1U;
    for (const std::size_t dimension : shape) {
        if (dimension != 0U && count > std::numeric_limits<std::size_t>::max() / dimension) {
            throw std::runtime_error("synthetic weight element count overflow");
        }
        count *= dimension;
    }
    const std::uint32_t salt = stable_hash(name);
    std::vector<float> values(count);
    for (std::size_t element = 0U; element < count; ++element) {
        const std::size_t mixed = element * 7U + static_cast<std::size_t>(salt % 19U) + index * 3U;
        if (is_norm_weight(name)) {
            const int centered = static_cast<int>(mixed % 9U) - 4;
            // These binary fractions are exactly representable in BF16 too.
            values[element] = 1.0F + static_cast<float>(centered) / 128.0F;
        } else {
            const int centered = static_cast<int>(mixed % 11U) - 5;
            values[element] = static_cast<float>(centered) / 32.0F;
        }
    }
    return SyntheticWeight{std::move(name), std::move(shape), std::move(values),
                           weight_type(precision, index)};
}

std::vector<SyntheticWeight> make_weights(const Precision precision,
                                          const bool tie_word_embeddings) {
    std::vector<SyntheticWeight> weights;
    const auto append = [&weights, precision](std::string name, std::vector<std::size_t> shape) {
        const std::size_t index = weights.size();
        weights.push_back(make_weight(std::move(name), std::move(shape), index, precision));
    };

    append("model.embed_tokens.weight", {7U, 4U});
    append("model.norm.weight", {4U});
    for (std::size_t layer = 0U; layer < 2U; ++layer) {
        const std::string prefix = "model.layers." + std::to_string(layer) + ".";
        const std::string attention = prefix + "self_attn.";
        const std::string mlp = prefix + "mlp.";
        append(prefix + "input_layernorm.weight", {4U});
        append(prefix + "post_attention_layernorm.weight", {4U});
        append(attention + "q_proj.weight", {4U, 4U});
        append(attention + "k_proj.weight", {2U, 4U});
        append(attention + "v_proj.weight", {2U, 4U});
        append(attention + "o_proj.weight", {4U, 4U});
        append(attention + "q_norm.weight", {2U});
        append(attention + "k_norm.weight", {2U});
        append(mlp + "gate_proj.weight", {6U, 4U});
        append(mlp + "up_proj.weight", {6U, 4U});
        append(mlp + "down_proj.weight", {4U, 6U});
    }
    if (!tie_word_embeddings) {
        append("lm_head.weight", {7U, 4U});
    }
    return weights;
}

std::size_t tensor_element_count(const std::vector<std::size_t>& shape) {
    std::size_t count = 1U;
    for (const std::size_t dimension : shape) {
        if (dimension == 0U) {
            return 0U;
        }
        if (count > std::numeric_limits<std::size_t>::max() / dimension) {
            throw std::runtime_error("synthetic shape element count overflow");
        }
        count *= dimension;
    }
    return count;
}

std::size_t weight_bytes(const std::vector<SyntheticWeight>& weights) {
    std::size_t total = 0U;
    for (const SyntheticWeight& weight : weights) {
        const std::size_t width = jarvis::tensor::data_type_size(weight.type);
        const std::size_t count = tensor_element_count(weight.shape);
        if (count > std::numeric_limits<std::size_t>::max() / width ||
            count * width > std::numeric_limits<std::size_t>::max() - total) {
            throw std::runtime_error("synthetic weight byte count overflow");
        }
        total += count * width;
    }
    return total;
}

void append_u16_le(std::vector<std::byte>& output, const std::uint16_t value) {
    output.push_back(static_cast<std::byte>(value & 0xffU));
    output.push_back(static_cast<std::byte>((value >> 8U) & 0xffU));
}

void append_u32_le(std::vector<std::byte>& output, const std::uint32_t value) {
    for (unsigned int shift = 0U; shift < 32U; shift += 8U) {
        output.push_back(static_cast<std::byte>((value >> shift) & 0xffU));
    }
}

std::uint16_t float_to_bf16(const float value) noexcept {
    std::uint32_t bits = std::bit_cast<std::uint32_t>(value);
    const std::uint32_t exponent = bits & 0x7f800000U;
    const std::uint32_t mantissa = bits & 0x007fffffU;
    if (exponent == 0x7f800000U && mantissa != 0U) {
        return static_cast<std::uint16_t>((bits >> 16U) | 0x0040U);
    }
    bits += 0x7fffU + ((bits >> 16U) & 1U);
    return static_cast<std::uint16_t>(bits >> 16U);
}

std::size_t write_safetensors(const std::filesystem::path& path,
                              const std::vector<SyntheticWeight>& weights) {
    std::string header = "{";
    std::vector<std::byte> data;
    for (std::size_t index = 0U; index < weights.size(); ++index) {
        const SyntheticWeight& weight = weights[index];
        if (tensor_element_count(weight.shape) != weight.values.size()) {
            throw std::runtime_error("synthetic weight shape/value count mismatch");
        }
        if (index != 0U) {
            header.push_back(',');
        }
        const std::size_t begin = data.size();
        header += '"' + weight.name + "\":{\"dtype\":\"";
        header += weight.type == DataType::BF16 ? "BF16\"" : "F32\"";
        header += ",\"shape\":[";
        for (std::size_t dimension = 0U; dimension < weight.shape.size(); ++dimension) {
            if (dimension != 0U) {
                header.push_back(',');
            }
            header += std::to_string(weight.shape[dimension]);
        }
        header += "],\"data_offsets\":[" + std::to_string(begin) + ',';
        for (const float value : weight.values) {
            if (weight.type == DataType::BF16) {
                append_u16_le(data, float_to_bf16(value));
            } else {
                append_u32_le(data, std::bit_cast<std::uint32_t>(value));
            }
        }
        header += std::to_string(data.size()) + "]}";
    }
    header.push_back('}');
    while (header.size() % 8U != 0U) {
        header.push_back(' ');
    }

    std::ofstream output(path, std::ios::binary | std::ios::trunc);
    if (!output) {
        throw std::runtime_error("could not create synthetic Safetensors file");
    }
    const std::uint64_t header_size = static_cast<std::uint64_t>(header.size());
    for (unsigned int shift = 0U; shift < 64U; shift += 8U) {
        output.put(static_cast<char>((header_size >> shift) & 0xffU));
    }
    output.write(header.data(), static_cast<std::streamsize>(header.size()));
    if (!data.empty()) {
        output.write(reinterpret_cast<const char*>(data.data()),
                     static_cast<std::streamsize>(data.size()));
    }
    output.close();
    if (!output) {
        throw std::runtime_error("could not write synthetic Safetensors file");
    }
    return data.size();
}

std::string config_json(const bool tie_word_embeddings,
                        const std::size_t max_position_embeddings = 12U) {
    return std::string(R"json({
  "model_type":"qwen3",
  "architectures":["Qwen3ForCausalLM"],
  "hidden_size":4,
  "intermediate_size":6,
  "num_hidden_layers":2,
  "num_attention_heads":2,
  "num_key_value_heads":1,
  "head_dim":2,
  "vocab_size":7,
  "rms_norm_eps":0.00001,
  "rope_theta":10000.0,
  "max_position_embeddings":)json") + std::to_string(max_position_embeddings) + R"json(,
  "hidden_act":"silu",
  "tie_word_embeddings":)json" +
           (tie_word_embeddings ? "true" : "false") + R"json(,
  "attention_bias":false,
  "attention_dropout":0.0,
  "use_sliding_window":false,
  "partial_rotary_factor":1.0,
  "rope_scaling":null
})json";
}

BuiltModel build_model(const Precision precision, const bool tie_word_embeddings,
                       std::shared_ptr<jarvis::memory::MemoryManager> memory = {},
                       const bool zero_tied_logits = false,
                       const std::size_t max_position_embeddings = 12U) {
    TemporaryModelDirectory directory;
    write_text(directory.path() / "config.json",
               config_json(tie_word_embeddings, max_position_embeddings));
    std::vector<SyntheticWeight> fixture_weights = make_weights(precision, tie_word_embeddings);
    if (zero_tied_logits) {
        if (!tie_word_embeddings) {
            throw std::invalid_argument("zero_tied_logits requires tied word embeddings");
        }
        const auto embedding =
            std::find_if(fixture_weights.begin(), fixture_weights.end(), [](const auto& weight) {
                return weight.name == "model.embed_tokens.weight";
            });
        if (embedding == fixture_weights.end()) {
            throw std::runtime_error("synthetic fixture is missing its embedding table");
        }
        std::fill(embedding->values.begin(), embedding->values.end(), 0.0F);
    }
    (void)write_safetensors(directory.path() / "model.safetensors", fixture_weights);
    const Qwen3Checkpoint checkpoint = Qwen3Checkpoint::open(directory.path());
    Qwen3Weights weights = Qwen3Weights::load(checkpoint, std::move(memory));
    CHECK(weights.config().num_hidden_layers == 2U);
    CHECK(weights.config().num_key_value_heads == 1U);
    CHECK(weights.config().num_attention_heads == 2U);
    CHECK(weights.tensor_count() == 25U);
    bool saw_f32_weight = false;
    bool saw_bf16_weight = false;
    for (const SyntheticWeight& fixture_weight : fixture_weights) {
        CHECK(weights.get(fixture_weight.name).type() == fixture_weight.type);
        saw_f32_weight = saw_f32_weight || fixture_weight.type == DataType::F32;
        saw_bf16_weight = saw_bf16_weight || fixture_weight.type == DataType::BF16;
    }
    CHECK(saw_f32_weight == (precision != Precision::BF16));
    CHECK(saw_bf16_weight == (precision != Precision::F32));
    if (tie_word_embeddings) {
        CHECK(weights.get("model.embed_tokens.weight").data() ==
              weights.get("lm_head.weight").data());
    } else {
        CHECK(weights.get("model.embed_tokens.weight").data() !=
              weights.get("lm_head.weight").data());
    }
    return BuiltModel{Qwen3Model(std::move(weights)), std::move(fixture_weights)};
}

const SyntheticWeight& find_weight(const std::vector<SyntheticWeight>& weights,
                                   const std::string_view name) {
    for (const SyntheticWeight& weight : weights) {
        if (weight.name == name) {
            return weight;
        }
    }
    if (name == "lm_head.weight") {
        return find_weight(weights, "model.embed_tokens.weight");
    }
    throw std::runtime_error("synthetic reference is missing weight '" + std::string(name) + "'");
}

float reference_linear_value(const SyntheticWeight& weight, const std::span<const float> input_row,
                             const std::size_t output_index) {
    const std::size_t input_width = weight.shape[1];
    float accumulator = 0.0F;
    const std::size_t weight_offset = output_index * input_width;
    for (std::size_t index = 0U; index < input_width; ++index) {
        accumulator += weight.values[weight_offset + index] * input_row[index];
    }
    return accumulator;
}

std::vector<float> reference_linear(const SyntheticWeight& weight, const std::vector<float>& input,
                                    const std::size_t rows) {
    const std::size_t input_width = weight.shape[1];
    const std::size_t output_width = weight.shape[0];
    if (input.size() != rows * input_width) {
        throw std::runtime_error("independent linear reference received malformed input");
    }
    std::vector<float> output(rows * output_width, 0.0F);
    for (std::size_t row = 0U; row < rows; ++row) {
        const std::span<const float> input_row(input.data() + row * input_width, input_width);
        for (std::size_t feature = 0U; feature < output_width; ++feature) {
            output[row * output_width + feature] =
                reference_linear_value(weight, input_row, feature);
        }
    }
    return output;
}

std::vector<float> reference_rms_norm(const std::vector<float>& input, const std::size_t rows,
                                      const std::size_t width, const SyntheticWeight& weight,
                                      const float epsilon) {
    std::vector<float> output(input.size(), 0.0F);
    for (std::size_t row = 0U; row < rows; ++row) {
        double squares = 0.0;
        const std::size_t offset = row * width;
        for (std::size_t column = 0U; column < width; ++column) {
            const double value = static_cast<double>(input[offset + column]);
            squares += value * value;
        }
        const float mean_square = static_cast<float>(squares / static_cast<double>(width));
        const float inverse_rms = 1.0F / std::sqrt(mean_square + epsilon);
        for (std::size_t column = 0U; column < width; ++column) {
            output[offset + column] = input[offset + column] * inverse_rms * weight.values[column];
        }
    }
    return output;
}

std::vector<float> reference_forward(const std::span<const std::size_t> token_ids,
                                     const Qwen3Config& config,
                                     const std::vector<SyntheticWeight>& weights) {
    const std::size_t sequence = token_ids.size();
    const std::size_t hidden_size = config.hidden_size;
    const std::size_t query_heads = config.num_attention_heads;
    const std::size_t kv_heads = config.num_key_value_heads;
    const std::size_t head_dim = config.head_dim;
    const std::size_t query_width = query_heads * head_dim;
    const float epsilon = static_cast<float>(config.rms_norm_eps);
    const SyntheticWeight& embeddings = find_weight(weights, "model.embed_tokens.weight");

    std::vector<float> hidden(sequence * hidden_size, 0.0F);
    for (std::size_t position = 0U; position < sequence; ++position) {
        for (std::size_t feature = 0U; feature < hidden_size; ++feature) {
            hidden[position * hidden_size + feature] =
                embeddings.values[token_ids[position] * hidden_size + feature];
        }
    }

    for (std::size_t layer = 0U; layer < config.num_hidden_layers; ++layer) {
        const std::string prefix = "model.layers." + std::to_string(layer) + ".";
        const std::string attention = prefix + "self_attn.";
        const std::string mlp = prefix + "mlp.";
        const std::vector<float> normalized =
            reference_rms_norm(hidden, sequence, hidden_size,
                               find_weight(weights, prefix + "input_layernorm.weight"), epsilon);
        std::vector<float> query = reference_linear(
            find_weight(weights, attention + "q_proj.weight"), normalized, sequence);
        std::vector<float> key = reference_linear(find_weight(weights, attention + "k_proj.weight"),
                                                  normalized, sequence);
        std::vector<float> value = reference_linear(
            find_weight(weights, attention + "v_proj.weight"), normalized, sequence);
        query = reference_rms_norm(query, sequence * query_heads, head_dim,
                                   find_weight(weights, attention + "q_norm.weight"), epsilon);
        key = reference_rms_norm(key, sequence * kv_heads, head_dim,
                                 find_weight(weights, attention + "k_norm.weight"), epsilon);

        const std::size_t half_dim = head_dim / 2U;
        for (std::size_t position = 0U; position < sequence; ++position) {
            for (std::size_t head = 0U; head < query_heads; ++head) {
                const std::size_t offset = (position * query_heads + head) * head_dim;
                for (std::size_t index = 0U; index < half_dim; ++index) {
                    const float exponent =
                        static_cast<float>(2U * index) / static_cast<float>(head_dim);
                    const float theta = static_cast<float>(config.rope_theta);
                    const float inverse_frequency = 1.0F / std::pow(theta, exponent);
                    const float phase = static_cast<float>(position) * inverse_frequency;
                    const float cosine = std::cos(phase);
                    const float sine = std::sin(phase);
                    const float first = query[offset + index];
                    const float second = query[offset + half_dim + index];
                    query[offset + index] = first * cosine - second * sine;
                    query[offset + half_dim + index] = second * cosine + first * sine;
                }
            }
            for (std::size_t head = 0U; head < kv_heads; ++head) {
                const std::size_t offset = (position * kv_heads + head) * head_dim;
                for (std::size_t index = 0U; index < half_dim; ++index) {
                    const float exponent =
                        static_cast<float>(2U * index) / static_cast<float>(head_dim);
                    const float theta = static_cast<float>(config.rope_theta);
                    const float inverse_frequency = 1.0F / std::pow(theta, exponent);
                    const float phase = static_cast<float>(position) * inverse_frequency;
                    const float cosine = std::cos(phase);
                    const float sine = std::sin(phase);
                    const float first = key[offset + index];
                    const float second = key[offset + half_dim + index];
                    key[offset + index] = first * cosine - second * sine;
                    key[offset + half_dim + index] = second * cosine + first * sine;
                }
            }
        }

        std::vector<float> attended(sequence * query_width, 0.0F);
        const std::size_t group_size = query_heads / kv_heads;
        const float scale = 1.0F / std::sqrt(static_cast<float>(head_dim));
        std::vector<float> scores(sequence, 0.0F);
        for (std::size_t head = 0U; head < query_heads; ++head) {
            const std::size_t kv_head = head / group_size;
            for (std::size_t query_position = 0U; query_position < sequence; ++query_position) {
                const std::size_t query_offset = (query_position * query_heads + head) * head_dim;
                float maximum = -std::numeric_limits<float>::infinity();
                for (std::size_t key_position = 0U; key_position <= query_position;
                     ++key_position) {
                    const std::size_t key_offset = (key_position * kv_heads + kv_head) * head_dim;
                    float dot = 0.0F;
                    for (std::size_t dimension = 0U; dimension < head_dim; ++dimension) {
                        dot += query[query_offset + dimension] * key[key_offset + dimension];
                    }
                    scores[key_position] = dot * scale;
                    maximum = std::max(maximum, scores[key_position]);
                }
                double denominator = 0.0;
                for (std::size_t key_position = 0U; key_position <= query_position;
                     ++key_position) {
                    denominator += std::exp(static_cast<double>(scores[key_position] - maximum));
                }
                for (std::size_t dimension = 0U; dimension < head_dim; ++dimension) {
                    float accumulator = 0.0F;
                    for (std::size_t key_position = 0U; key_position <= query_position;
                         ++key_position) {
                        const double probability =
                            std::exp(static_cast<double>(scores[key_position] - maximum)) /
                            denominator;
                        const std::size_t value_offset =
                            (key_position * kv_heads + kv_head) * head_dim;
                        accumulator +=
                            static_cast<float>(probability) * value[value_offset + dimension];
                    }
                    attended[(query_position * query_heads + head) * head_dim + dimension] =
                        accumulator;
                }
            }
        }
        std::vector<float> projected =
            reference_linear(find_weight(weights, attention + "o_proj.weight"), attended, sequence);
        for (std::size_t index = 0U; index < hidden.size(); ++index) {
            projected[index] += hidden[index];
        }
        std::vector<float> post_normalized = reference_rms_norm(
            projected, sequence, hidden_size,
            find_weight(weights, prefix + "post_attention_layernorm.weight"), epsilon);
        const std::vector<float> gate = reference_linear(
            find_weight(weights, mlp + "gate_proj.weight"), post_normalized, sequence);
        const std::vector<float> up = reference_linear(find_weight(weights, mlp + "up_proj.weight"),
                                                       post_normalized, sequence);
        std::vector<float> gated(gate.size(), 0.0F);
        for (std::size_t index = 0U; index < gate.size(); ++index) {
            const float sigmoid = gate[index] >= 0.0F
                                      ? 1.0F / (1.0F + std::exp(-gate[index]))
                                      : std::exp(gate[index]) / (1.0F + std::exp(gate[index]));
            gated[index] = gate[index] * sigmoid * up[index];
        }
        std::vector<float> feed_forward =
            reference_linear(find_weight(weights, mlp + "down_proj.weight"), gated, sequence);
        for (std::size_t index = 0U; index < hidden.size(); ++index) {
            hidden[index] = projected[index] + feed_forward[index];
        }
    }

    const std::vector<float> final_normalized = reference_rms_norm(
        hidden, sequence, hidden_size, find_weight(weights, "model.norm.weight"), epsilon);
    return reference_linear(find_weight(weights, "lm_head.weight"), final_normalized, sequence);
}

std::size_t reference_argmax(const std::span<const float> logits) {
    std::size_t best = 0U;
    for (std::size_t index = 1U; index < logits.size(); ++index) {
        if (logits[index] > logits[best]) {
            best = index;
        }
    }
    return best;
}

std::vector<std::size_t> reference_generate(const std::span<const std::size_t> prompt,
                                            const std::size_t max_new_tokens,
                                            const std::optional<std::size_t> eos,
                                            const Qwen3Config& config,
                                            const std::vector<SyntheticWeight>& weights) {
    std::vector<std::size_t> context(prompt.begin(), prompt.end());
    std::vector<std::size_t> generated;
    for (std::size_t step = 0U; step < max_new_tokens; ++step) {
        const std::vector<float> logits = reference_forward(context, config, weights);
        const std::size_t next = reference_argmax(std::span<const float>(
            logits.data() + (context.size() - 1U) * config.vocab_size, config.vocab_size));
        generated.push_back(next);
        context.push_back(next);
        if (eos && next == *eos) {
            break;
        }
    }
    return generated;
}

Tensor token_tensor(const std::span<const std::size_t> token_ids,
                    const std::size_t batch_size = 1U) {
    if (batch_size == 0U || token_ids.size() % batch_size != 0U) {
        throw std::invalid_argument("test token IDs do not form a rectangular batch");
    }
    std::vector<float> values;
    values.reserve(token_ids.size());
    for (const std::size_t token_id : token_ids) {
        values.push_back(static_cast<float>(token_id));
    }
    return Tensor::from_f32({batch_size, token_ids.size() / batch_size}, values);
}

void check_close(const float actual, const float expected, const double absolute_tolerance = 2e-5,
                 const double relative_tolerance = 2e-5) {
    if (!std::isfinite(actual) || !std::isfinite(expected) ||
        std::abs(static_cast<double>(actual) - static_cast<double>(expected)) >
            absolute_tolerance + relative_tolerance * std::abs(static_cast<double>(expected))) {
        std::cerr << "independent Qwen3 model reference mismatch: expected " << expected << ", got "
                  << actual << '\n';
        ++failures;
    }
}

void compare_tensor_to_values(const Tensor& actual, const std::vector<std::size_t>& expected_shape,
                              const std::vector<float>& expected,
                              const double absolute_tolerance = 2e-5,
                              const double relative_tolerance = 2e-5) {
    CHECK(actual.valid());
    CHECK(actual.type() == DataType::F32);
    CHECK(actual.shape() == expected_shape);
    CHECK(actual.element_count() == expected.size());
    if (!actual.valid() || actual.element_count() != expected.size()) {
        return;
    }
    for (std::size_t index = 0U; index < expected.size(); ++index) {
        check_close(actual.get(index), expected[index], absolute_tolerance, relative_tolerance);
    }
}

void compare_logits_slice(const Tensor& actual, const Tensor& full,
                          const std::size_t full_start_position) {
    CHECK(actual.rank() == 3U && full.rank() == 3U);
    CHECK(actual.shape()[0] == 1U && full.shape()[0] == 1U);
    CHECK(actual.shape()[2] == full.shape()[2]);
    if (actual.rank() != 3U || full.rank() != 3U || actual.shape()[2] != full.shape()[2]) {
        return;
    }
    const std::size_t vocabulary = actual.shape()[2];
    CHECK(full_start_position + actual.shape()[1] <= full.shape()[1]);
    for (std::size_t position = 0U; position < actual.shape()[1]; ++position) {
        for (std::size_t token = 0U; token < vocabulary; ++token) {
            check_close(actual.get(position * vocabulary + token),
                        full.get((full_start_position + position) * vocabulary + token), 2e-5,
                        2e-5);
        }
    }
}

template <typename Exception, typename Function>
void expect_exception(Function&& function, const std::string_view description,
                      const std::string_view message_part = {}) {
    try {
        std::forward<Function>(function)();
        std::cerr << "Expected exception was not thrown: " << description << '\n';
        ++failures;
    } catch (const Exception& error) {
        if (!message_part.empty() &&
            std::string_view(error.what()).find(message_part) == std::string_view::npos) {
            std::cerr << "Exception message did not include expected text for " << description
                      << ": " << error.what() << '\n';
            ++failures;
        }
    } catch (const std::exception& error) {
        std::cerr << "Wrong exception for " << description << ": " << error.what() << '\n';
        ++failures;
    }
}

void compare_numpy_model_fixture(
    const Tensor& actual,
    const jarvis_test::JsonValue& fixture,
    const std::span<const std::size_t> token_ids,
    const Qwen3Config& config) {
    const auto& root = jarvis_test::object(fixture, "NumPy model fixture root");
    const auto& provenance = jarvis_test::object(
        jarvis_test::member(root, "provenance"), "NumPy fixture provenance");
    CHECK(jarvis::model::detail::as_string(
              jarvis_test::member(provenance, "fixture_kind"), "fixture kind") ==
          "synthetic-only; not derived from an official checkpoint");
    CHECK(jarvis::model::detail::as_string(
              jarvis_test::member(provenance, "reference"), "reference implementation") ==
          "Independent NumPy scalar implementation of a two-layer synthetic Qwen3 forward pass");
    CHECK(jarvis::model::detail::as_string(
              jarvis_test::member(provenance, "generator"), "fixture generator") ==
          "tools/generate_qwen3_numpy_model_golden.py");
    CHECK(jarvis::model::detail::as_string(
              jarvis_test::member(provenance, "generator_version"), "generator version") ==
          "1.0.0");
    CHECK(jarvis::model::detail::as_string(
              jarvis_test::member(provenance, "numpy_version"), "NumPy version") == "2.2.6");
    CHECK(jarvis::model::detail::as_string(
              jarvis_test::member(provenance, "weight_formula"), "synthetic weight formula") ==
          "FNV-1a(name) and stable element index, using exactly representable binary fractions");

    const auto& fixture_config = jarvis_test::object(
        jarvis_test::member(root, "config"), "NumPy fixture config");
    CHECK(jarvis::model::detail::as_string(
              jarvis_test::member(fixture_config, "model_type"), "model_type") == "qwen3");
    CHECK(jarvis::model::detail::as_bool(
              jarvis_test::member(fixture_config, "tie_word_embeddings"),
              "tie_word_embeddings"));
    CHECK(jarvis_test::number(
              jarvis_test::member(fixture_config, "hidden_size"), "hidden_size") ==
          static_cast<double>(config.hidden_size));
    CHECK(jarvis_test::number(
              jarvis_test::member(fixture_config, "intermediate_size"), "intermediate_size") ==
          static_cast<double>(config.intermediate_size));
    CHECK(jarvis_test::number(
              jarvis_test::member(fixture_config, "num_hidden_layers"), "num_hidden_layers") ==
          static_cast<double>(config.num_hidden_layers));
    CHECK(jarvis_test::number(
              jarvis_test::member(fixture_config, "num_attention_heads"),
              "num_attention_heads") == static_cast<double>(config.num_attention_heads));
    CHECK(jarvis_test::number(
              jarvis_test::member(fixture_config, "num_key_value_heads"),
              "num_key_value_heads") == static_cast<double>(config.num_key_value_heads));
    CHECK(jarvis_test::number(
              jarvis_test::member(fixture_config, "head_dim"), "head_dim") ==
          static_cast<double>(config.head_dim));
    CHECK(jarvis_test::number(
              jarvis_test::member(fixture_config, "vocab_size"), "vocab_size") ==
          static_cast<double>(config.vocab_size));
    CHECK(jarvis_test::number(
              jarvis_test::member(fixture_config, "rms_norm_eps"), "rms_norm_eps") ==
          config.rms_norm_eps);
    CHECK(jarvis_test::number(
              jarvis_test::member(fixture_config, "rope_theta"), "rope_theta") ==
          config.rope_theta);

    const auto& fixture_input = jarvis_test::object(
        jarvis_test::member(root, "input_token_ids"), "NumPy fixture token IDs");
    CHECK(jarvis_test::sizes(
              jarvis_test::member(fixture_input, "shape"), "token ID shape") ==
          std::vector<std::size_t>({1U, token_ids.size()}));
    CHECK(jarvis_test::sizes(
              jarvis_test::member(fixture_input, "values"), "token IDs") ==
          std::vector<std::size_t>(token_ids.begin(), token_ids.end()));

    const auto& tolerance = jarvis_test::object(
        jarvis_test::member(provenance, "float32_tolerance"), "NumPy float32 tolerance");
    const double absolute_tolerance = jarvis_test::number(
        jarvis_test::member(tolerance, "absolute"), "absolute tolerance");
    const double relative_tolerance = jarvis_test::number(
        jarvis_test::member(tolerance, "relative"), "relative tolerance");
    CHECK(absolute_tolerance == 2e-5);
    CHECK(relative_tolerance == 2e-5);
    const auto& expected_logits = jarvis_test::object(
        jarvis_test::member(root, "expected_logits"), "NumPy expected logits");
    CHECK(jarvis::model::detail::as_string(
              jarvis_test::member(expected_logits, "dtype"), "NumPy logits dtype") == "F32");
    const std::vector<std::size_t> expected_shape = jarvis_test::sizes(
        jarvis_test::member(expected_logits, "shape"), "logit shape");
    CHECK(expected_shape ==
          std::vector<std::size_t>({1U, token_ids.size(), config.vocab_size}));
    compare_tensor_to_values(
        actual, expected_shape,
        jarvis_test::floats(jarvis_test::member(expected_logits, "values"), "logit values"),
        absolute_tolerance, relative_tolerance);
}

void test_full_model_reference(
    const Precision precision,
    const bool tied_embeddings,
    const jarvis_test::JsonValue& numpy_fixture) {
    BuiltModel built = build_model(precision, tied_embeddings);
    CHECK(built.model.config().num_hidden_layers == 2U);
    CHECK(built.model.config().hidden_size == 4U);
    CHECK(built.model.config().max_position_embeddings == 12U);
    const std::array<std::size_t, 4> token_ids{{1U, 2U, 5U, 3U}};
    const Tensor input = token_tensor(token_ids);
    const Tensor logits = built.model.forward(input);
    const std::vector<float> expected =
        reference_forward(token_ids, built.model.config(), built.weights);
    compare_tensor_to_values(logits, {1U, token_ids.size(), 7U}, expected);
    if (precision == Precision::F32 && tied_embeddings) {
        compare_numpy_model_fixture(logits, numpy_fixture, token_ids, built.model.config());
    }

    const std::array<std::size_t, 4> different_future{{1U, 2U, 6U, 4U}};
    const Tensor alternate = built.model.forward(token_tensor(different_future));
    for (std::size_t position = 0U; position < 2U; ++position) {
        for (std::size_t token = 0U; token < 7U; ++token) {
            check_close(logits.get(position * 7U + token), alternate.get(position * 7U + token),
                        1e-6, 1e-6);
        }
    }

    // Exercise batched configured embedding and decoder shapes in addition to
    // the single-sequence reference comparison above.
    const std::array<std::size_t, 4> batch_ids{{1U, 2U, 4U, 5U}};
    const Tensor batch_logits = built.model.forward(token_tensor(batch_ids, 2U));
    CHECK(batch_logits.shape() == std::vector<std::size_t>({2U, 2U, 7U}));
}

void test_kv_cache_and_generation(const Precision precision, const bool tied_embeddings) {
    BuiltModel built = build_model(precision, tied_embeddings);
    const std::array<std::size_t, 5> token_ids{{1U, 2U, 5U, 3U, 4U}};
    const Tensor full_logits = built.model.forward(token_tensor(token_ids));
    const std::vector<float> expected =
        reference_forward(token_ids, built.model.config(), built.weights);
    compare_tensor_to_values(full_logits, {1U, token_ids.size(), 7U}, expected);

    Qwen3KVCache chunk_cache = built.model.create_cache();
    const std::array<std::size_t, 2> prompt{{1U, 2U}};
    const Tensor prompt_logits = built.model.forward(token_tensor(prompt), &chunk_cache);
    CHECK(chunk_cache.sequence_length() == 2U);
    compare_logits_slice(prompt_logits, full_logits, 0U);
    const std::array<std::size_t, 3> continuation{{5U, 3U, 4U}};
    const Tensor continuation_logits =
        built.model.forward(token_tensor(continuation), &chunk_cache);
    CHECK(chunk_cache.sequence_length() == token_ids.size());
    compare_logits_slice(continuation_logits, full_logits, prompt.size());

    Qwen3KVCache token_cache = built.model.create_cache();
    for (std::size_t position = 0U; position < token_ids.size(); ++position) {
        const std::array<std::size_t, 1> next{{token_ids[position]}};
        const Tensor step_logits = built.model.forward(token_tensor(next), &token_cache);
        CHECK(token_cache.sequence_length() == position + 1U);
        compare_logits_slice(step_logits, full_logits, position);
    }

    const std::array<std::size_t, 2> generation_prompt{{1U, 2U}};
    const std::vector<std::size_t> expected_tokens = reference_generate(
        generation_prompt, 4U, std::nullopt, built.model.config(), built.weights);
    const std::vector<std::size_t> generated = built.model.generate_greedy(generation_prompt, 4U);
    CHECK(generated == expected_tokens);
    CHECK(built.model.generate_greedy(generation_prompt, 4U) == generated);
    CHECK(built.model.generate_greedy(generation_prompt, 0U).empty());
    CHECK(!generated.empty());
    if (!generated.empty()) {
        const std::vector<std::size_t> stopped =
            built.model.generate_greedy(generation_prompt, 4U, generated.front());
        CHECK(stopped == std::vector<std::size_t>({generated.front()}));
    }

    chunk_cache.reset();
    CHECK(chunk_cache.sequence_length() == 0U);
    const Tensor reset_logits = built.model.forward(token_tensor(prompt), &chunk_cache);
    compare_logits_slice(reset_logits, full_logits, 0U);
}

void test_chunked_cache_multiblock_reset_and_destruction() {
    auto memory = std::make_shared<jarvis::memory::MemoryManager>();
    BuiltModel built = build_model(Precision::F32, true, memory, false, 160U);
    std::vector<std::size_t> token_ids(140U);
    for (std::size_t position = 0U; position < token_ids.size(); ++position) {
        token_ids[position] = (position * 3U + 1U) % built.model.config().vocab_size;
    }
    Tensor full_logits = built.model.forward(token_tensor(token_ids));
    compare_tensor_to_values(
        full_logits, {1U, token_ids.size(), built.model.config().vocab_size},
        reference_forward(token_ids, built.model.config(), built.weights));
    const std::size_t actual_weight_bytes = memory->used_bytes() - full_logits.storage_bytes();
    const std::size_t expected_weight_bytes = weight_bytes(make_weights(Precision::F32, true));
    CHECK(actual_weight_bytes == expected_weight_bytes);
    const std::size_t baseline_with_logits = memory->used_bytes();

    Qwen3KVCache cache = built.model.create_cache();
    {
        const Tensor prefix_logits = built.model.forward(
            token_tensor(std::span<const std::size_t>(token_ids).first(65U)), &cache);
        CHECK(cache.sequence_length() == 65U);
        compare_logits_slice(prefix_logits, full_logits, 0U);
    }
    {
        const Tensor block_logits = built.model.forward(
            token_tensor(std::span<const std::size_t>(token_ids).subspan(65U, 64U)), &cache);
        CHECK(cache.sequence_length() == 129U);
        compare_logits_slice(block_logits, full_logits, 65U);
    }
    {
        const Tensor partial_logits = built.model.forward(
            token_tensor(std::span<const std::size_t>(token_ids).subspan(129U, 10U)), &cache);
        CHECK(cache.sequence_length() == 139U);
        compare_logits_slice(partial_logits, full_logits, 129U);
    }
    {
        const Tensor tail_logits = built.model.forward(
            token_tensor(std::span<const std::size_t>(token_ids).subspan(139U, 1U)), &cache);
        CHECK(cache.sequence_length() == token_ids.size());
        compare_logits_slice(tail_logits, full_logits, 139U);
    }
    CHECK(memory->used_bytes() > baseline_with_logits);

    cache.reset();
    CHECK(cache.sequence_length() == 0U);
    CHECK(memory->used_bytes() == baseline_with_logits);
    {
        const Tensor reinitialized_logits = built.model.forward(
            token_tensor(std::span<const std::size_t>(token_ids).first(3U)), &cache);
        CHECK(cache.sequence_length() == 3U);
        compare_logits_slice(reinitialized_logits, full_logits, 0U);
    }
    cache.reset();
    CHECK(memory->used_bytes() == baseline_with_logits);
    {
        Qwen3KVCache destroyed_cache = built.model.create_cache();
        (void)built.model.forward(
            token_tensor(std::span<const std::size_t>(token_ids).first(65U)),
            &destroyed_cache);
        CHECK(destroyed_cache.sequence_length() == 65U);
        CHECK(memory->used_bytes() > baseline_with_logits);
    }
    CHECK(memory->used_bytes() == baseline_with_logits);
}

void test_chunked_cache_append_failure_is_transactional() {
    const std::vector<SyntheticWeight> fixture_weights = make_weights(Precision::F32, true);
    const std::size_t expected_weight_bytes = weight_bytes(fixture_weights);
    auto calibration_memory = std::make_shared<jarvis::memory::MemoryManager>();
    BuiltModel calibration = build_model(Precision::F32, true, calibration_memory, false, 32U);
    const std::array<std::size_t, 1> first_token{{1U}};
    const std::array<std::size_t, 1> second_token{{2U}};
    Qwen3KVCache calibration_cache = calibration.model.create_cache();
    (void)calibration.model.forward(token_tensor(first_token), &calibration_cache);
    const std::size_t first_step_peak = calibration_memory->peak_used_bytes();
    (void)calibration.model.forward(token_tensor(second_token), &calibration_cache);
    const std::size_t two_step_peak = calibration_memory->peak_used_bytes();
    CHECK(calibration_memory->used_bytes() >= expected_weight_bytes);
    CHECK(two_step_peak > first_step_peak + 1U);
    if (two_step_peak <= first_step_peak + 1U) {
        return;
    }
    calibration_cache.reset();

    const std::size_t constrained_limit = two_step_peak - 1U;
    CHECK(constrained_limit > expected_weight_bytes);
    auto constrained_memory =
        std::make_shared<jarvis::memory::MemoryManager>(constrained_limit);
    BuiltModel constrained = build_model(
        Precision::F32, true, constrained_memory, false, 32U);
    Qwen3KVCache cache = constrained.model.create_cache();
    (void)constrained.model.forward(token_tensor(first_token), &cache);
    CHECK(cache.sequence_length() == 1U);
    const std::size_t committed_bytes = constrained_memory->used_bytes();
    try {
        (void)constrained.model.forward(token_tensor(second_token), &cache);
        std::cerr << "Expected chunked KV-cache growth to fail under the calibrated budget\n";
        ++failures;
    } catch (const std::exception&) {
    }
    CHECK(cache.sequence_length() == 1U);
    CHECK(constrained_memory->used_bytes() == committed_bytes);
    CHECK(constrained_memory->allocation_failures() != 0U);
    cache.reset();
    CHECK(cache.sequence_length() == 0U);
    CHECK(constrained_memory->used_bytes() == expected_weight_bytes);
}

void test_incremental_generation_and_cancellation() {
    BuiltModel built = build_model(Precision::F32, true);
    const auto memory = built.model.memory_manager();
    const std::size_t weight_bytes = memory->used_bytes();
    const std::array<std::size_t, 2> prompt{{1U, 2U}};
    const std::vector<std::size_t> expected = reference_generate(
        prompt, 4U, std::nullopt, built.model.config(), built.weights);
    auto generator = built.model.create_greedy_generator(
        std::vector<std::size_t>(prompt.begin(), prompt.end()), 4U);
    std::atomic_bool cancellation_requested{false};
    std::vector<std::size_t> actual;
    std::size_t token_id = 0U;
    while (generator.next_token(token_id, cancellation_requested)) {
        actual.push_back(token_id);
        CHECK(actual.size() == generator.generated_token_count());
    }
    CHECK(actual == expected);
    CHECK(generator.state() == jarvis::model::Qwen3GenerationState::Completed);
    CHECK(generator.context_used() == prompt.size() + actual.size());
    CHECK(memory->used_bytes() == weight_bytes);

    auto eos_generator = built.model.create_greedy_generator(
        std::vector<std::size_t>(prompt.begin(), prompt.end()), 4U, expected.front());
    std::atomic_bool no_cancel{false};
    CHECK(eos_generator.next_token(token_id, no_cancel));
    CHECK(token_id == expected.front());
    CHECK(eos_generator.state() == jarvis::model::Qwen3GenerationState::Completed);
    CHECK(eos_generator.generated_token_count() == 1U);
    CHECK(memory->used_bytes() == weight_bytes);

    auto pre_cancelled = built.model.create_greedy_generator(
        std::vector<std::size_t>(prompt.begin(), prompt.end()), 4U);
    std::atomic_bool cancel_before_start{true};
    CHECK(!pre_cancelled.next_token(token_id, cancel_before_start));
    CHECK(pre_cancelled.state() == jarvis::model::Qwen3GenerationState::Cancelled);
    CHECK(pre_cancelled.generated_token_count() == 0U);
    CHECK(memory->used_bytes() == weight_bytes);

    auto cancelled_between_steps = built.model.create_greedy_generator(
        std::vector<std::size_t>(prompt.begin(), prompt.end()), 4U);
    std::atomic_bool cancel_after_first{false};
    CHECK(cancelled_between_steps.next_token(token_id, cancel_after_first));
    CHECK(token_id == expected.front());
    cancel_after_first.store(true, std::memory_order_release);
    CHECK(!cancelled_between_steps.next_token(token_id, cancel_after_first));
    CHECK(cancelled_between_steps.state() == jarvis::model::Qwen3GenerationState::Cancelled);
    CHECK(cancelled_between_steps.generated_token_count() == 1U);
    CHECK(cancelled_between_steps.context_used() == prompt.size() + 1U);
    CHECK(memory->used_bytes() == weight_bytes);

    auto empty_generation = built.model.create_greedy_generator(
        std::vector<std::size_t>(prompt.begin(), prompt.end()), 0U);
    CHECK(empty_generation.state() == jarvis::model::Qwen3GenerationState::Completed);
    CHECK(!empty_generation.next_token(token_id, no_cancel));
}

void test_greedy_ties_choose_lowest_id() {
    BuiltModel built = build_model(Precision::F32, true, {}, true);
    const std::array<std::size_t, 2> prompt{{3U, 1U}};
    const std::vector<std::size_t> generated = built.model.generate_greedy(prompt, 3U);
    CHECK(generated == std::vector<std::size_t>({0U, 0U, 0U}));
    CHECK(generated ==
          reference_generate(prompt, 3U, std::nullopt, built.model.config(), built.weights));
    CHECK(built.model.generate_greedy(prompt, 3U, 0U) == std::vector<std::size_t>({0U}));
}

void test_sampling_generation_and_validation() {
    BuiltModel built = build_model(Precision::F32, true, {}, true);
    const std::array<std::size_t, 2> prompt{{3U, 1U}};
    const auto collect = [](Qwen3TokenGenerator generator) {
        std::atomic_bool cancellation_requested{false};
        std::vector<std::size_t> generated;
        std::size_t token_id = 0U;
        while (generator.next_token(token_id, cancellation_requested)) {
            generated.push_back(token_id);
        }
        CHECK(generator.state() == jarvis::model::Qwen3GenerationState::Completed);
        return generated;
    };

    Qwen3SamplingOptions options;
    options.temperature = 1.0;
    options.seed = 123456789U;
    const std::vector<std::size_t> first = collect(built.model.create_generator(
        std::vector<std::size_t>(prompt.begin(), prompt.end()), 8U, std::nullopt, options));
    const std::vector<std::size_t> repeat = collect(built.model.create_generator(
        std::vector<std::size_t>(prompt.begin(), prompt.end()), 8U, std::nullopt, options));
    CHECK(first == repeat);
    CHECK(first.size() == 8U);
    CHECK(std::any_of(first.begin(), first.end(), [&](const std::size_t token) {
        return token != first.front();
    }));
    CHECK(std::all_of(first.begin(), first.end(), [&](const std::size_t token) {
        return token < built.model.config().vocab_size;
    }));

    options.top_k = 1U;
    const std::vector<std::size_t> top_k = collect(built.model.create_generator(
        std::vector<std::size_t>(prompt.begin(), prompt.end()), 8U, std::nullopt, options));
    CHECK(top_k == std::vector<std::size_t>(8U, 0U));

    BuiltModel ranked_model = build_model(Precision::F32, true);
    const std::size_t expected_best = ranked_model.model.generate_greedy(prompt, 1U).front();
    const std::vector<std::size_t> highest_only = collect(ranked_model.model.create_generator(
        std::vector<std::size_t>(prompt.begin(), prompt.end()), 1U, std::nullopt, options));
    CHECK(highest_only == std::vector<std::size_t>({expected_best}));
    options.top_k = 0U;
    options.top_p = 0.001;
    const std::vector<std::size_t> nucleus_best = collect(ranked_model.model.create_generator(
        std::vector<std::size_t>(prompt.begin(), prompt.end()), 1U, std::nullopt, options));
    CHECK(nucleus_best == std::vector<std::size_t>({expected_best}));

    options.top_k = 0U;
    options.top_p = 0.01;
    const std::vector<std::size_t> top_p_minimum = collect(built.model.create_generator(
        std::vector<std::size_t>(prompt.begin(), prompt.end()), 8U, std::nullopt, options));
    CHECK(top_p_minimum == std::vector<std::size_t>(8U, 0U));

    options.top_p = 0.5;
    const std::vector<std::size_t> nucleus = collect(built.model.create_generator(
        std::vector<std::size_t>(prompt.begin(), prompt.end()), 8U, std::nullopt, options));
    CHECK(nucleus.size() == 8U);
    CHECK(std::all_of(nucleus.begin(), nucleus.end(), [](const std::size_t token) {
        return token < 4U;
    }));

    options.temperature = 0.0;
    options.top_k = 1U;
    options.top_p = 0.01;
    const std::vector<std::size_t> zero_temperature = collect(built.model.create_generator(
        std::vector<std::size_t>(prompt.begin(), prompt.end()), 3U, std::nullopt, options));
    CHECK(zero_temperature == built.model.generate_greedy(prompt, 3U));

    options.temperature = -1.0;
    expect_exception<std::invalid_argument>(
        [&] {
            (void)built.model.create_generator(
                std::vector<std::size_t>(prompt.begin(), prompt.end()), 1U,
                std::nullopt, options);
        },
        "negative sampling temperature is rejected");
    options.temperature = std::numeric_limits<double>::infinity();
    expect_exception<std::invalid_argument>(
        [&] {
            (void)built.model.create_generator(
                std::vector<std::size_t>(prompt.begin(), prompt.end()), 1U,
                std::nullopt, options);
        },
        "infinite sampling temperature is rejected");
    options.temperature = 1.0;
    options.top_p = 0.0;
    expect_exception<std::invalid_argument>(
        [&] {
            (void)built.model.create_generator(
                std::vector<std::size_t>(prompt.begin(), prompt.end()), 1U,
                std::nullopt, options);
        },
        "zero top_p is rejected");
    options.top_p = std::numeric_limits<double>::quiet_NaN();
    expect_exception<std::invalid_argument>(
        [&] {
            (void)built.model.create_generator(
                std::vector<std::size_t>(prompt.begin(), prompt.end()), 1U,
                std::nullopt, options);
        },
        "NaN top_p is rejected");
}

void test_cache_validation_and_transactionality() {
    BuiltModel built = build_model(Precision::F32, true);
    const std::array<std::size_t, 2> prefix{{1U, 2U}};
    Qwen3KVCache cache = built.model.create_cache();
    (void)built.model.forward(token_tensor(prefix), &cache);
    CHECK(cache.sequence_length() == prefix.size());

    const std::array<float, 1> invalid_id{{7.0F}};
    expect_exception<std::out_of_range>(
        [&] { (void)built.model.forward(Tensor::from_f32({1U, 1U}, invalid_id), &cache); },
        "invalid token does not advance cache", "out-of-range");
    CHECK(cache.sequence_length() == prefix.size());

    const std::array<float, 1> fractional_id{{1.5F}};
    expect_exception<std::out_of_range>(
        [&] { (void)built.model.forward(Tensor::from_f32({1U, 1U}, fractional_id), &cache); },
        "fractional token ID is rejected");
    CHECK(cache.sequence_length() == prefix.size());

    Qwen3KVCache wrong_batch = built.model.create_cache(2U);
    expect_exception<std::invalid_argument>(
        [&] { (void)built.model.forward(token_tensor(prefix), &wrong_batch); },
        "cache batch size is fixed");
    CHECK(wrong_batch.sequence_length() == 0U);

    BuiltModel other_model = build_model(Precision::BF16, true);
    expect_exception<Qwen3ModelError>(
        [&] { (void)other_model.model.forward(token_tensor(prefix), &cache); },
        "cache cannot cross model instances", "different or expired model");
    CHECK(cache.sequence_length() == prefix.size());

    expect_exception<std::invalid_argument>(
        [&] { (void)built.model.forward(Tensor::allocate({1U, 0U})); },
        "empty sequence is rejected");
    const std::array<std::size_t, 13> too_long{};
    expect_exception<std::out_of_range>([&] { (void)built.model.forward(token_tensor(too_long)); },
                                        "model context length is enforced",
                                        "max_position_embeddings");
    expect_exception<std::invalid_argument>([&] { (void)built.model.create_cache(0U); },
                                            "cache batch size must be nonzero");
    expect_exception<std::invalid_argument>([&] { (void)built.model.generate_greedy({}, 1U); },
                                            "generation requires a prompt");
    expect_exception<std::out_of_range>([&] { (void)built.model.generate_greedy(prefix, 11U); },
                                        "generation context budget is enforced",
                                        "max_position_embeddings");
    expect_exception<std::out_of_range>([&] { (void)built.model.generate_greedy(prefix, 1U, 7U); },
                                        "EOS ID is validated");
}

void test_checkpoint_mapping_rejects_second_layer_errors() {
    {
        TemporaryModelDirectory directory;
        write_text(directory.path() / "config.json", config_json(true));
        std::vector<SyntheticWeight> weights = make_weights(Precision::F32, true);
        const auto missing = std::find_if(weights.begin(), weights.end(), [](const auto& weight) {
            return weight.name == "model.layers.1.self_attn.q_norm.weight";
        });
        CHECK(missing != weights.end());
        if (missing != weights.end()) {
            missing->name = "model.layers.1.self_attn.unexpected.weight";
        }
        (void)write_safetensors(directory.path() / "model.safetensors", weights);
        expect_exception<jarvis::model::Qwen3CheckpointError>(
            [&] { (void)Qwen3Checkpoint::open(directory.path()); },
            "checkpoint rejects an unmapped second-layer tensor",
            "model.layers.1.self_attn.q_norm.weight");
    }
    {
        TemporaryModelDirectory directory;
        write_text(directory.path() / "config.json", config_json(true));
        std::vector<SyntheticWeight> weights = make_weights(Precision::F32, true);
        weights.push_back(
            make_weight("unexpected.extra.weight", {1U}, weights.size(), Precision::F32));
        (void)write_safetensors(directory.path() / "model.safetensors", weights);
        expect_exception<jarvis::model::Qwen3CheckpointError>(
            [&] { (void)Qwen3Checkpoint::open(directory.path()); },
            "checkpoint rejects an extra tensor when a tied head is omitted",
            "unexpected tensor while tied lm_head.weight is omitted");
    }
    {
        TemporaryModelDirectory directory;
        write_text(directory.path() / "config.json", config_json(true));
        std::vector<SyntheticWeight> weights = make_weights(Precision::F32, true);
        const auto malformed = std::find_if(weights.begin(), weights.end(), [](const auto& weight) {
            return weight.name == "model.layers.1.self_attn.v_proj.weight";
        });
        CHECK(malformed != weights.end());
        if (malformed != weights.end()) {
            malformed->shape = {3U, 4U};
            malformed->values.resize(12U, 0.0F);
        }
        (void)write_safetensors(directory.path() / "model.safetensors", weights);
        expect_exception<jarvis::model::Qwen3CheckpointError>(
            [&] { (void)Qwen3Checkpoint::open(directory.path()); },
            "checkpoint rejects a wrong second-layer shape", "shape [3, 4]; expected [2, 4]");
    }
}

void test_failed_cached_forward_does_not_commit() {
    const std::vector<SyntheticWeight> fixture_weights = make_weights(Precision::F32, true);
    const std::size_t allocated_weight_bytes = weight_bytes(fixture_weights);
    constexpr std::size_t sequence = 2U;
    constexpr std::size_t embedding_bytes = sequence * 4U * sizeof(float);
    auto memory =
        std::make_shared<jarvis::memory::MemoryManager>(allocated_weight_bytes + embedding_bytes);
    BuiltModel built = build_model(Precision::F32, true, memory);
    CHECK(memory->used_bytes() == allocated_weight_bytes);
    Qwen3KVCache cache = built.model.create_cache();
    const std::array<std::size_t, sequence> token_ids{{1U, 2U}};
    expect_exception<jarvis::model::Qwen3TransformerError>(
        [&] { (void)built.model.forward(token_tensor(token_ids), &cache); },
        "layer memory exhaustion is surfaced");
    CHECK(cache.sequence_length() == 0U);
    CHECK(memory->used_bytes() == allocated_weight_bytes);

    auto generator = built.model.create_greedy_generator(
        std::vector<std::size_t>(token_ids.begin(), token_ids.end()), 1U);
    std::atomic_bool no_cancel{false};
    std::size_t token_id = 0U;
    expect_exception<Qwen3ModelError>(
        [&] { (void)generator.next_token(token_id, no_cancel); },
        "failed incremental generation is surfaced", "shared memory budget");
    CHECK(generator.state() == jarvis::model::Qwen3GenerationState::Failed);
    CHECK(generator.generated_token_count() == 0U);
    CHECK(memory->used_bytes() == allocated_weight_bytes);
}

}  // namespace

int main() {
    try {
        std::string numpy_fixture_text;
        const jarvis_test::JsonValue numpy_fixture = jarvis_test::parse_fixture(
            JARVIS_QWEN3_MODEL_NUMPY_GOLDEN_FILE, numpy_fixture_text);
        test_full_model_reference(Precision::F32, true, numpy_fixture);
        test_full_model_reference(Precision::BF16, false, numpy_fixture);
        test_full_model_reference(Precision::Mixed, true, numpy_fixture);
        test_kv_cache_and_generation(Precision::F32, true);
        test_kv_cache_and_generation(Precision::BF16, false);
        test_chunked_cache_multiblock_reset_and_destruction();
        test_chunked_cache_append_failure_is_transactional();
        test_incremental_generation_and_cancellation();
        test_greedy_ties_choose_lowest_id();
        test_sampling_generation_and_validation();
        test_cache_validation_and_transactionality();
        test_checkpoint_mapping_rejects_second_layer_errors();
        test_failed_cached_forward_does_not_commit();
    } catch (const std::exception& error) {
        std::cerr << "Unexpected Qwen3 full-model test exception: " << error.what() << '\n';
        return 1;
    }
    if (failures != 0) {
        std::cerr << failures << " Qwen3 full-model check(s) failed\n";
        return 1;
    }
    std::cout
        << "Synthetic multi-layer F32/BF16 Qwen3 model, cache, and generation tests passed.\n";
    return 0;
}
