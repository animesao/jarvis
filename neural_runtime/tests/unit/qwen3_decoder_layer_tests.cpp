#include "jarvis/memory/memory_manager.h"
#include "jarvis/model/qwen3_checkpoint.h"
#include "jarvis/model/qwen3_transformer.h"
#include "jarvis/model/qwen3_weights.h"
#include "jarvis/tensor/tensor.h"

#include "transformer_fixture_helpers.h"

#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#ifndef JARVIS_QWEN3_TRANSFORMER_GOLDEN_FILE
#error "JARVIS_QWEN3_TRANSFORMER_GOLDEN_FILE must point to the checked-in reference fixture"
#endif

namespace {

using jarvis::tensor::DataType;
using jarvis::tensor::Tensor;
using jarvis::model::Qwen3Checkpoint;
using jarvis::model::Qwen3DecoderLayer;
using jarvis::model::Qwen3TransformerError;
using jarvis::model::Qwen3Weights;
using jarvis::memory::MemoryManager;

int failures = 0;
std::atomic<unsigned long long> directory_counter{0};

#define CHECK(condition)                                                            \
    do {                                                                            \
        if (!(condition)) {                                                         \
            std::cerr << __FILE__ << ':' << __LINE__ << ": CHECK failed: "         \
                      << #condition << '\n';                                       \
            ++failures;                                                             \
        }                                                                           \
    } while (false)

class TemporaryModelDirectory final {
public:
    TemporaryModelDirectory() {
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        const auto id = directory_counter.fetch_add(1, std::memory_order_relaxed);
        path_ = std::filesystem::temp_directory_path() /
            ("jarvis_qwen3_decoder_" + std::to_string(stamp) + "_" + std::to_string(id));
        std::filesystem::create_directories(path_);
        if (!std::filesystem::is_directory(path_)) {
            throw std::runtime_error("could not create decoder test model directory");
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

struct FixtureWeight final {
    std::string name;
    std::vector<std::size_t> shape;
    std::vector<float> values;
};

void write_text(const std::filesystem::path& path, const std::string& text) {
    std::ofstream output(path, std::ios::binary | std::ios::trunc);
    if (!output) {
        throw std::runtime_error("could not create synthetic model file");
    }
    output.write(text.data(), static_cast<std::streamsize>(text.size()));
    output.close();
    if (!output) {
        throw std::runtime_error("could not write synthetic model file");
    }
}

std::vector<FixtureWeight> load_fixture_weights(const jarvis_test::JsonArray& specs) {
    std::vector<FixtureWeight> result;
    result.reserve(specs.size());
    for (const jarvis_test::JsonValue& item : specs) {
        const auto& spec = jarvis_test::object(item, "fixture weight specification");
        result.push_back(FixtureWeight{
            jarvis::model::detail::as_string(
                jarvis_test::member(spec, "name"), "weight name"),
            jarvis_test::sizes(jarvis_test::member(spec, "shape"), "weight shape"),
            jarvis_test::floats(jarvis_test::member(spec, "values"), "weight values")});
    }
    return result;
}

void append_u16_le(std::vector<std::byte>& output, const std::uint16_t value) {
    output.push_back(static_cast<std::byte>(value & 0xffU));
    output.push_back(static_cast<std::byte>((value >> 8U) & 0xffU));
}

void append_u32_le(std::vector<std::byte>& output, const std::uint32_t value) {
    for (unsigned int shift = 0; shift < 32U; shift += 8U) {
        output.push_back(static_cast<std::byte>((value >> shift) & 0xffU));
    }
}

std::size_t write_safetensors(const std::filesystem::path& path,
                              const std::vector<FixtureWeight>& weights,
                              const bool bf16) {
    std::string header = "{";
    std::vector<std::byte> data;
    for (std::size_t index = 0; index < weights.size(); ++index) {
        const FixtureWeight& item = weights[index];
        std::size_t expected_count = 1U;
        for (const std::size_t dimension : item.shape) {
            if (dimension != 0U &&
                expected_count > std::numeric_limits<std::size_t>::max() / dimension) {
                throw std::runtime_error("fixture weight shape overflow");
            }
            expected_count *= dimension;
        }
        if (expected_count != item.values.size()) {
            throw std::runtime_error("fixture weight shape and value count disagree");
        }
        if (index != 0U) {
            header.push_back(',');
        }
        const std::size_t begin = data.size();
        header += '"' + item.name + "\":{\"dtype\":\"";
        header += bf16 ? "BF16\"" : "F32\"";
        header += ",\"shape\":[";
        for (std::size_t dimension = 0; dimension < item.shape.size(); ++dimension) {
            if (dimension != 0U) {
                header.push_back(',');
            }
            header += std::to_string(item.shape[dimension]);
        }
        header += "],\"data_offsets\":[" + std::to_string(begin) + ',';

        if (bf16) {
            Tensor encoded = Tensor::allocate(item.shape, DataType::BF16);
            for (std::size_t value_index = 0; value_index < item.values.size(); ++value_index) {
                encoded.set(value_index, item.values[value_index]);
            }
            const auto* bytes = static_cast<const std::byte*>(encoded.data());
            for (std::size_t value_index = 0; value_index < item.values.size(); ++value_index) {
                std::uint16_t bits = 0;
                std::memcpy(&bits, bytes + value_index * sizeof(bits), sizeof(bits));
                append_u16_le(data, bits);
            }
        } else {
            for (const float value : item.values) {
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
    for (unsigned int shift = 0; shift < 64U; shift += 8U) {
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

void write_model_config(const std::filesystem::path& directory) {
    write_text(directory / "config.json", R"json({
  "model_type":"qwen3",
  "architectures":["Qwen3ForCausalLM"],
  "hidden_size":8,
  "intermediate_size":12,
  "num_hidden_layers":1,
  "num_attention_heads":4,
  "num_key_value_heads":2,
  "head_dim":4,
  "vocab_size":11,
  "rms_norm_eps":1e-6,
  "rope_theta":1000000.0,
  "max_position_embeddings":32,
  "hidden_act":"silu",
  "tie_word_embeddings":true,
  "attention_bias":false,
  "attention_dropout":0.0,
  "use_sliding_window":false,
  "partial_rotary_factor":1.0,
  "rope_scaling":null
})json");
}

std::size_t tensor_bytes(const FixtureWeight& weight, const bool bf16) {
    std::size_t count = 1U;
    for (const std::size_t dimension : weight.shape) {
        if (dimension != 0U &&
            count > std::numeric_limits<std::size_t>::max() / dimension) {
            throw std::runtime_error("fixture weight element count overflow");
        }
        count *= dimension;
    }
    const std::size_t item_size = bf16 ? sizeof(std::uint16_t) : sizeof(float);
    if (count > std::numeric_limits<std::size_t>::max() / item_size) {
        throw std::runtime_error("fixture weight byte count overflow");
    }
    return count * item_size;
}

std::size_t total_weight_bytes(const std::vector<FixtureWeight>& weights,
                               const bool bf16) {
    std::size_t total = 0U;
    for (const FixtureWeight& weight : weights) {
        const std::size_t bytes = tensor_bytes(weight, bf16);
        if (bytes > std::numeric_limits<std::size_t>::max() - total) {
            throw std::runtime_error("fixture total weight bytes overflow");
        }
        total += bytes;
    }
    return total;
}

std::vector<std::size_t> read_positions(const jarvis_test::JsonObject& inputs) {
    const auto& spec = jarvis_test::object(
        jarvis_test::member(inputs, "position_ids"), "position IDs");
    return jarvis_test::sizes(jarvis_test::member(spec, "values"), "position IDs");
}

std::vector<std::uint8_t> read_padding(const jarvis_test::JsonObject& inputs) {
    const auto& spec = jarvis_test::object(
        jarvis_test::member(inputs, "key_padding_mask"), "key padding mask");
    return jarvis_test::bytes(jarvis_test::member(spec, "values"), "key padding values");
}

void check_layer_output(const std::filesystem::path& directory,
                        const std::vector<FixtureWeight>& fixture_weights,
                        const jarvis_test::JsonObject& inputs,
                        const jarvis_test::JsonObject& expected,
                        const bool bf16,
                        const bool check_memory_budget = false) {
    write_model_config(directory);
    (void)write_safetensors(directory / "model.safetensors", fixture_weights, bf16);
    const Qwen3Checkpoint checkpoint = Qwen3Checkpoint::open(directory);
    CHECK(checkpoint.config().hidden_size == 8U);
    CHECK(checkpoint.config().intermediate_size == 12U);
    CHECK(checkpoint.config().num_attention_heads == 4U);
    CHECK(checkpoint.config().num_key_value_heads == 2U);
    CHECK(checkpoint.config().head_dim == 4U);

    const std::size_t bytes = total_weight_bytes(fixture_weights, bf16);
    const Tensor input_spec = jarvis_test::tensor(
        jarvis_test::member(inputs, "hidden_states"));
    const std::size_t input_bytes = input_spec.element_count() * sizeof(float);
    auto memory = std::make_shared<MemoryManager>(
        check_memory_budget ? bytes + input_bytes : 0U);
    Qwen3Weights weights = Qwen3Weights::load(checkpoint, memory);
    CHECK(weights.materialized_bytes() == bytes);
    CHECK(weights.memory_manager() == memory);
    CHECK(weights.tensor_count() == fixture_weights.size() + 1U); // tied head alias
    CHECK(weights.get("model.embed_tokens.weight").data() ==
          weights.get("lm_head.weight").data());
    CHECK(weights.get("model.embed_tokens.weight").type() ==
          (bf16 ? DataType::BF16 : DataType::F32));
    CHECK(memory->used_bytes() == bytes);

    if (check_memory_budget) {
        Tensor hidden = jarvis_test::tensor(
            jarvis_test::member(inputs, "hidden_states"), DataType::F32, memory);
        CHECK(memory->used_bytes() == bytes + input_bytes);
        try {
            (void)Qwen3DecoderLayer(0).forward(
                hidden, weights, read_positions(inputs), read_padding(inputs));
            std::cerr << "decoder layer ignored an exhausted shared memory budget\n";
            ++failures;
        } catch (const Qwen3TransformerError& error) {
            CHECK(std::string(error.what()).find("memory budget") != std::string::npos);
        }
        CHECK(memory->used_bytes() == bytes + input_bytes);
        return;
    }

    {
        Tensor hidden = jarvis_test::tensor(
            jarvis_test::member(inputs, "hidden_states"), DataType::F32, memory);
        const Tensor output = Qwen3DecoderLayer(0).forward(
            hidden, weights, read_positions(inputs), read_padding(inputs));
        CHECK(output.shape() == std::vector<std::size_t>({2, 3, 8}));
        CHECK(output.type() == DataType::F32);
        const char* expected_name = bf16
            ? "decoder_layer_output_bf16_weights" : "decoder_layer_output";
        try {
            jarvis_test::check_tensor(output, jarvis_test::member(expected, expected_name));
        } catch (const std::exception& error) {
            std::cerr << expected_name << ": " << error.what() << '\n';
            ++failures;
        }
        CHECK(memory->used_bytes() == bytes + input_bytes + output.storage_bytes());
    }
}

}  // namespace

int main() {
    try {
        std::string fixture_text;
        const jarvis_test::JsonValue fixture = jarvis_test::parse_fixture(
            JARVIS_QWEN3_TRANSFORMER_GOLDEN_FILE, fixture_text);
        const auto& root = jarvis_test::object(fixture, "Qwen3 transformer fixture");
        const auto& inputs = jarvis_test::object(
            jarvis_test::member(root, "inputs"), "fixture inputs");
        const auto& expected = jarvis_test::object(
            jarvis_test::member(root, "expected"), "fixture outputs");
        const auto& weight_specs = jarvis_test::array(
            jarvis_test::member(root, "weights"), "fixture model weights");
        const std::vector<FixtureWeight> weights = load_fixture_weights(weight_specs);

        {
            TemporaryModelDirectory directory;
            check_layer_output(directory.path(), weights, inputs, expected, false);
        }
        {
            TemporaryModelDirectory directory;
            check_layer_output(directory.path(), weights, inputs, expected, true);
        }
        {
            TemporaryModelDirectory directory;
            check_layer_output(directory.path(), weights, inputs, expected,
                               false, true);
        }
    } catch (const std::exception& error) {
        std::cerr << "Unexpected Qwen3 decoder test exception: " << error.what() << '\n';
        return 1;
    }
    if (failures != 0) {
        std::cerr << failures << " Qwen3 decoder-layer check(s) failed\n";
        return 1;
    }
    std::cout << "Synthetic F32/BF16 Qwen3 decoder-layer tests passed.\n";
    return 0;
}
