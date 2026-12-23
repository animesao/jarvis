#include "jarvis/api/c_api.h"
#include "jarvis/tokenizer/byte_encoder.h"
#include "jarvis/tokenizer/qwen3_tokenizer.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace {

int failures = 0;
std::atomic<unsigned long long> fixture_counter{0};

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
        const auto id = fixture_counter.fetch_add(1U, std::memory_order_relaxed);
        path_ = std::filesystem::temp_directory_path() /
                ("jarvis_c_api_model_" + std::to_string(stamp) + "_" + std::to_string(id));
        std::filesystem::create_directories(path_);
    }

    TemporaryModelDirectory(const TemporaryModelDirectory &) = delete;
    TemporaryModelDirectory &operator=(const TemporaryModelDirectory &) = delete;

    ~TemporaryModelDirectory() {
        std::error_code ignored;
        std::filesystem::remove_all(path_, ignored);
    }

    [[nodiscard]] const std::filesystem::path &path() const noexcept { return path_; }

  private:
    std::filesystem::path path_;
};

struct FixtureTensor final {
    std::string name;
    std::vector<std::size_t> shape;
    float value;
    std::vector<float> values;
};

void append_u32_le(std::vector<std::byte> &output, const std::uint32_t value) {
    for (unsigned int shift = 0U; shift < 32U; shift += 8U) {
        output.push_back(static_cast<std::byte>((value >> shift) & 0xffU));
    }
}

std::size_t element_count(const std::vector<std::size_t> &shape) {
    std::size_t count = 1U;
    for (const std::size_t dimension : shape) {
        if (dimension != 0U && count > std::numeric_limits<std::size_t>::max() / dimension) {
            throw std::runtime_error("synthetic tensor shape overflows size_t");
        }
        count *= dimension;
    }
    return count;
}

std::vector<FixtureTensor> synthetic_tensors(const std::size_t vocab_size = 5U) {
    std::vector<FixtureTensor> tensors;
    const auto append = [&tensors](std::string name, std::vector<std::size_t> shape,
                                   const float value = 0.0F) {
        tensors.push_back(FixtureTensor{std::move(name), std::move(shape), value, {}});
    };

    append("model.embed_tokens.weight", {vocab_size, 4U});
    append("model.norm.weight", {4U}, 1.0F);
    const std::string prefix = "model.layers.0.";
    const std::string attention = prefix + "self_attn.";
    const std::string mlp = prefix + "mlp.";
    append(prefix + "input_layernorm.weight", {4U}, 1.0F);
    append(prefix + "post_attention_layernorm.weight", {4U}, 1.0F);
    append(attention + "q_proj.weight", {4U, 4U});
    append(attention + "k_proj.weight", {2U, 4U});
    append(attention + "v_proj.weight", {2U, 4U});
    append(attention + "o_proj.weight", {4U, 4U});
    append(attention + "q_norm.weight", {2U}, 1.0F);
    append(attention + "k_norm.weight", {2U}, 1.0F);
    append(mlp + "gate_proj.weight", {6U, 4U});
    append(mlp + "up_proj.weight", {6U, 4U});
    append(mlp + "down_proj.weight", {4U, 6U});
    append("lm_head.weight", {vocab_size, 4U});
    return tensors;
}

void write_synthetic_model(
    const std::filesystem::path &directory,
    const std::size_t vocab_size = 5U,
    const std::function<void(std::vector<FixtureTensor> &)> &customize = {}) {
    std::string config = R"json({
  "model_type":"qwen3",
  "architectures":["Qwen3ForCausalLM"],
  "hidden_size":4,
  "intermediate_size":6,
  "num_hidden_layers":1,
  "num_attention_heads":2,
  "num_key_value_heads":1,
  "head_dim":2,
  "vocab_size":5,
  "rms_norm_eps":0.00001,
  "rope_theta":10000.0,
  "max_position_embeddings":8,
  "hidden_act":"silu",
  "tie_word_embeddings":false,
  "attention_bias":false,
  "attention_dropout":0.0,
  "use_sliding_window":false,
  "partial_rotary_factor":1.0,
  "rope_scaling":null
})json";
    constexpr std::string_view vocab_field = "\"vocab_size\":5";
    const std::size_t vocab_position = config.find(vocab_field);
    if (vocab_position == std::string::npos) {
        throw std::runtime_error("synthetic model config is missing vocab_size");
    }
    config.replace(vocab_position, vocab_field.size(),
                   "\"vocab_size\":" + std::to_string(vocab_size));
    {
        std::ofstream output(directory / "config.json", std::ios::binary | std::ios::trunc);
        output.write(config.data(), static_cast<std::streamsize>(config.size()));
        if (!output) {
            throw std::runtime_error("could not write synthetic model config");
        }
    }

    std::vector<FixtureTensor> tensors = synthetic_tensors(vocab_size);
    if (customize) {
        customize(tensors);
    }
    std::string header = "{";
    std::vector<std::byte> data;
    for (std::size_t index = 0U; index < tensors.size(); ++index) {
        const FixtureTensor &tensor = tensors[index];
        if (index != 0U) {
            header.push_back(',');
        }
        const std::size_t begin = data.size();
        header += '"' + tensor.name + "\":{\"dtype\":\"F32\",\"shape\":[";
        for (std::size_t dimension = 0U; dimension < tensor.shape.size(); ++dimension) {
            if (dimension != 0U) {
                header.push_back(',');
            }
            header += std::to_string(tensor.shape[dimension]);
        }
        header += "],\"data_offsets\":[" + std::to_string(begin) + ',';
        const std::size_t count = element_count(tensor.shape);
        if (!tensor.values.empty() && tensor.values.size() != count) {
            throw std::runtime_error("synthetic tensor override has an invalid element count");
        }
        for (std::size_t element = 0U; element < count; ++element) {
            const float value = tensor.values.empty() ? tensor.value : tensor.values[element];
            append_u32_le(data, std::bit_cast<std::uint32_t>(value));
        }
        header += std::to_string(data.size()) + "]}";
    }
    header.push_back('}');
    while (header.size() % 8U != 0U) {
        header.push_back(' ');
    }

    std::ofstream output(directory / "model.safetensors", std::ios::binary | std::ios::trunc);
    const std::uint64_t header_size = static_cast<std::uint64_t>(header.size());
    for (unsigned int shift = 0U; shift < 64U; shift += 8U) {
        output.put(static_cast<char>((header_size >> shift) & 0xffU));
    }
    output.write(header.data(), static_cast<std::streamsize>(header.size()));
    output.write(reinterpret_cast<const char *>(data.data()),
                 static_cast<std::streamsize>(data.size()));
    output.close();
    if (!output) {
        throw std::runtime_error("could not write synthetic Safetensors weights");
    }
}

std::string read_runtime_status(jarvis_runtime *runtime) {
    size_t required = 0U;
    const jarvis_status_code size_status =
        jarvis_get_runtime_status(runtime, nullptr, 0U, &required);
    if (size_status != JARVIS_STATUS_BUFFER_TOO_SMALL || required == 0U) {
        throw std::runtime_error("runtime status size query failed");
    }
    std::vector<char> buffer(required);
    if (jarvis_get_runtime_status(runtime, buffer.data(), buffer.size(), &required) !=
        JARVIS_STATUS_OK) {
        throw std::runtime_error("runtime status query failed");
    }
    return buffer.data();
}

std::size_t runtime_status_size(const std::string &status, const std::string_view field) {
    const std::string marker = "\"" + std::string(field) + "\":";
    const std::size_t value_begin = status.find(marker);
    if (value_begin == std::string::npos) {
        throw std::runtime_error("runtime status is missing the requested numeric field");
    }
    const std::size_t digits_begin = value_begin + marker.size();
    const std::size_t digits_end = status.find_first_not_of("0123456789", digits_begin);
    const std::string_view digits(status.data() + digits_begin,
                                  (digits_end == std::string::npos ? status.size() : digits_end) -
                                      digits_begin);
    const unsigned long long parsed = std::stoull(std::string(digits));
    if (parsed > std::numeric_limits<std::size_t>::max()) {
        throw std::overflow_error("runtime status counter does not fit size_t");
    }
    return static_cast<std::size_t>(parsed);
}

jarvis_session_status get_session_status(jarvis_session *session) {
    jarvis_session_status result{};
    result.struct_size = static_cast<std::uint32_t>(sizeof(result));
    result.api_version = JARVIS_INFERENCE_API_VERSION;
    if (jarvis_session_get_status(session, &result) != JARVIS_STATUS_OK) {
        throw std::runtime_error("session status query failed");
    }
    return result;
}

jarvis_generation_status get_generation_status(jarvis_generation *generation) {
    jarvis_generation_status result{};
    result.struct_size = static_cast<std::uint32_t>(sizeof(result));
    result.api_version = JARVIS_INFERENCE_API_VERSION;
    if (jarvis_generation_get_status(generation, &result) != JARVIS_STATUS_OK) {
        throw std::runtime_error("generation status query failed");
    }
    return result;
}

jarvis_text_generation_status get_text_generation_status(
    jarvis_text_generation *generation) {
    jarvis_text_generation_status result{};
    result.struct_size = static_cast<std::uint32_t>(sizeof(result));
    result.api_version = JARVIS_INFERENCE_API_VERSION;
    if (jarvis_text_generation_get_status(generation, &result) != JARVIS_STATUS_OK) {
        throw std::runtime_error("text-generation status query failed");
    }
    return result;
}

void test_synthetic_model_api() {
    TemporaryModelDirectory directory;
    write_synthetic_model(directory.path());

    jarvis_runtime *runtime = nullptr;
    CHECK(jarvis_runtime_create(nullptr, &runtime) == JARVIS_STATUS_OK);
    CHECK(runtime != nullptr);
    if (runtime == nullptr) {
        return;
    }

    jarvis_model *rejected_model = nullptr;
    const std::string missing_path = (directory.path() / "missing").string();
    CHECK(jarvis_model_load(runtime, missing_path.c_str(), nullptr, &rejected_model) ==
          JARVIS_STATUS_MODEL_LOAD_FAILED);
    CHECK(rejected_model == nullptr);
    CHECK(read_runtime_status(runtime).find("\"model_loaded\":false") != std::string::npos);
    size_t error_bytes = 0U;
    CHECK(jarvis_get_last_error(runtime, nullptr, 0U, &error_bytes) ==
          JARVIS_STATUS_BUFFER_TOO_SMALL);
    CHECK(error_bytes > 1U);
    std::vector<char> error_buffer(error_bytes);
    CHECK(jarvis_get_last_error(runtime, error_buffer.data(), error_buffer.size(), &error_bytes) ==
          JARVIS_STATUS_OK);
    CHECK(std::string(error_buffer.data()).find("model path") != std::string::npos);
    CHECK(jarvis_clear_last_error(runtime) == JARVIS_STATUS_OK);

    jarvis_model_options model_options{};
    model_options.struct_size = static_cast<std::uint32_t>(sizeof(model_options));
    model_options.api_version = JARVIS_INFERENCE_API_VERSION;
    jarvis_model *model = nullptr;
    const std::string model_path = directory.path().string();
    jarvis_model_options unsupported_model_options = model_options;
    unsupported_model_options.api_version += 1U;
    CHECK(jarvis_model_load(runtime, model_path.c_str(), &unsupported_model_options, &model) ==
          JARVIS_STATUS_ABI_MISMATCH);
    CHECK(model == nullptr);
    CHECK(read_runtime_status(runtime).find("\"model_loaded\":false") != std::string::npos);
    CHECK(jarvis_model_load(runtime, model_path.c_str(), &model_options, &model) ==
          JARVIS_STATUS_OK);
    CHECK(model != nullptr);
    if (model == nullptr) {
        jarvis_runtime_destroy(runtime);
        return;
    }
    CHECK(read_runtime_status(runtime).find("\"model_loaded\":true") != std::string::npos);

    jarvis_model_config config{};
    config.struct_size = static_cast<std::uint32_t>(sizeof(config));
    config.api_version = JARVIS_INFERENCE_API_VERSION;
    CHECK(jarvis_model_get_config(model, &config) == JARVIS_STATUS_OK);
    CHECK(config.hidden_size == 4U);
    CHECK(config.intermediate_size == 6U);
    CHECK(config.num_hidden_layers == 1U);
    CHECK(config.num_attention_heads == 2U);
    CHECK(config.num_key_value_heads == 1U);
    CHECK(config.vocab_size == 5U);
    CHECK(config.max_position_embeddings == 8U);
    CHECK(config.tie_word_embeddings == 0U);

    size_t status_bytes = 0U;
    CHECK(jarvis_model_get_status(model, nullptr, 0U, &status_bytes) ==
          JARVIS_STATUS_BUFFER_TOO_SMALL);
    std::vector<char> model_status(status_bytes);
    CHECK(jarvis_model_get_status(model, model_status.data(), model_status.size(), &status_bytes) ==
          JARVIS_STATUS_OK);
    CHECK(std::string(model_status.data()).find("\"state\":\"ready\"") != std::string::npos);

    jarvis_model *second_model = nullptr;
    CHECK(jarvis_model_load(runtime, model_path.c_str(), nullptr, &second_model) ==
          JARVIS_STATUS_MODEL_ALREADY_LOADED);
    CHECK(second_model == nullptr);

    jarvis_session_options session_options{};
    session_options.struct_size = static_cast<std::uint32_t>(sizeof(session_options));
    session_options.api_version = JARVIS_INFERENCE_API_VERSION;
    session_options.batch_size = 1U;
    jarvis_session_options unsupported_session_options = session_options;
    unsupported_session_options.api_version += 1U;
    jarvis_session *rejected_session = nullptr;
    CHECK(jarvis_session_create(model, &unsupported_session_options, &rejected_session) ==
          JARVIS_STATUS_ABI_MISMATCH);
    CHECK(rejected_session == nullptr);
    jarvis_session *first = nullptr;
    jarvis_session *second = nullptr;
    CHECK(jarvis_session_create(model, &session_options, &first) == JARVIS_STATUS_OK);
    CHECK(jarvis_session_create(model, &session_options, &second) == JARVIS_STATUS_OK);
    CHECK(first != nullptr && second != nullptr);
    if (first == nullptr || second == nullptr) {
        jarvis_session_destroy(first);
        jarvis_session_destroy(second);
        jarvis_model_destroy(model);
        jarvis_runtime_destroy(runtime);
        return;
    }
    CHECK(get_session_status(first).sequence_length == 0U);
    CHECK(get_session_status(second).sequence_length == 0U);

    const std::array<std::uint32_t, 2> prompt{{1U, 2U}};
    std::array<float, 10> logits{};
    size_t required_logits = 0U;
    CHECK(jarvis_session_forward(first, prompt.data(), prompt.size(), prompt.size(), logits.data(),
                                 logits.size(), &required_logits) == JARVIS_STATUS_OK);
    CHECK(required_logits == 10U);
    CHECK(get_session_status(first).sequence_length == 2U);
    CHECK(get_session_status(second).sequence_length == 0U);
    for (const float value : logits) {
        CHECK(value == 0.0F);
    }

    const std::uint32_t continuation = 3U;
    std::array<float, 4> too_small_logits{};
    CHECK(jarvis_session_forward(first, &continuation, 1U, 1U, too_small_logits.data(),
                                 too_small_logits.size(),
                                 &required_logits) == JARVIS_STATUS_BUFFER_TOO_SMALL);
    CHECK(required_logits == 5U);
    CHECK(get_session_status(first).sequence_length == 2U);
    std::array<float, 5> one_step_logits{};
    CHECK(jarvis_session_forward(first, &continuation, 1U, 1U, one_step_logits.data(),
                                 one_step_logits.size(), &required_logits) == JARVIS_STATUS_OK);
    CHECK(get_session_status(first).sequence_length == 3U);

    const std::uint32_t other_token = 4U;
    std::array<float, 5> second_logits{};
    CHECK(jarvis_session_forward(second, &other_token, 1U, 1U, second_logits.data(),
                                 second_logits.size(), &required_logits) == JARVIS_STATUS_OK);
    CHECK(get_session_status(second).sequence_length == 1U);
    CHECK(get_session_status(first).sequence_length == 3U);

    const std::uint32_t invalid_token = 5U;
    CHECK(jarvis_session_forward(second, &invalid_token, 1U, 1U, second_logits.data(),
                                 second_logits.size(),
                                 &required_logits) == JARVIS_STATUS_OUT_OF_RANGE);
    CHECK(get_session_status(second).sequence_length == 1U);
    CHECK(jarvis_session_forward(second, &other_token, 0U, 1U, second_logits.data(),
                                 second_logits.size(),
                                 &required_logits) == JARVIS_STATUS_INVALID_ARGUMENT);
    CHECK(get_session_status(second).sequence_length == 1U);
    const std::array<std::uint32_t, 8> too_long_context{};
    std::array<float, 40> context_logits{};
    CHECK(jarvis_session_forward(second, too_long_context.data(), too_long_context.size(),
                                 too_long_context.size(), context_logits.data(),
                                 context_logits.size(),
                                 &required_logits) == JARVIS_STATUS_OUT_OF_RANGE);
    CHECK(get_session_status(second).sequence_length == 1U);

    CHECK(jarvis_session_reset(first) == JARVIS_STATUS_OK);
    CHECK(get_session_status(first).sequence_length == 0U);
    CHECK(get_session_status(second).sequence_length == 1U);

    const std::array<std::uint32_t, 2> generation_prompt{{1U, 2U}};
    std::array<std::uint32_t, 3> generated{};
    size_t required_generation = 0U;
    size_t generated_count = 0U;
    CHECK(jarvis_model_generate_greedy(model, generation_prompt.data(), generation_prompt.size(),
                                       generated.size(), 1U, 0U, generated.data(), generated.size(),
                                       &required_generation, &generated_count) == JARVIS_STATUS_OK);
    CHECK(required_generation == generated.size());
    CHECK(generated_count == 1U);
    CHECK(generated[0] == 0U);
    CHECK(get_session_status(second).sequence_length == 1U);

    CHECK(jarvis_model_generate_greedy(model, generation_prompt.data(), generation_prompt.size(),
                                       generated.size(), 0U, 0U, generated.data(), 2U,
                                       &required_generation,
                                       &generated_count) == JARVIS_STATUS_BUFFER_TOO_SMALL);
    CHECK(required_generation == generated.size());
    CHECK(generated_count == 0U);
    CHECK(jarvis_model_generate_greedy(model, generation_prompt.data(), generation_prompt.size(),
                                       1U, 2U, 0U, generated.data(), 1U, &required_generation,
                                       &generated_count) == JARVIS_STATUS_INVALID_ARGUMENT);
    CHECK(jarvis_model_generate_greedy(model, generation_prompt.data(), generation_prompt.size(),
                                       1U, 1U, 5U, generated.data(), 1U, &required_generation,
                                       &generated_count) == JARVIS_STATUS_OUT_OF_RANGE);

    jarvis_generation *stream = nullptr;
    CHECK(jarvis_generation_create(model, generation_prompt.data(), generation_prompt.size(),
                                   3U, 0U, 0U, &stream) == JARVIS_STATUS_OK);
    CHECK(stream != nullptr);
    CHECK(read_runtime_status(runtime).find("\"active_generations\":1") !=
          std::string::npos);
    std::array<std::uint32_t, 3> streamed{};
    for (std::size_t index = 0U; index < streamed.size(); ++index) {
        std::uint32_t has_token = 0U;
        CHECK(jarvis_generation_next(stream, &streamed[index], &has_token) == JARVIS_STATUS_OK);
        CHECK(has_token == 1U);
        CHECK(streamed[index] == 0U);
        const jarvis_generation_status generation_status = get_generation_status(stream);
        CHECK(generation_status.generated_token_count == index + 1U);
        CHECK(generation_status.context_used == generation_prompt.size() + index + 1U);
    }
    CHECK(get_generation_status(stream).state == JARVIS_GENERATION_COMPLETED);
    CHECK(read_runtime_status(runtime).find("\"active_generations\":0") !=
          std::string::npos);
    std::uint32_t no_token = 99U;
    std::uint32_t has_token = 1U;
    CHECK(jarvis_generation_next(stream, &no_token, &has_token) == JARVIS_STATUS_OK);
    CHECK(has_token == 0U);
    jarvis_generation_destroy(stream);

    jarvis_generation *cancelled = nullptr;
    CHECK(jarvis_generation_create(model, generation_prompt.data(), generation_prompt.size(),
                                   3U, 0U, 0U, &cancelled) == JARVIS_STATUS_OK);
    CHECK(jarvis_generation_cancel(cancelled) == JARVIS_STATUS_OK);
    CHECK(jarvis_generation_next(cancelled, &no_token, &has_token) == JARVIS_STATUS_CANCELLED);
    CHECK(get_generation_status(cancelled).state == JARVIS_GENERATION_CANCELLED);
    CHECK(get_generation_status(cancelled).generated_token_count == 0U);
    jarvis_generation_destroy(cancelled);

    jarvis_generation *cancelled_after_token = nullptr;
    CHECK(jarvis_generation_create(model, generation_prompt.data(), generation_prompt.size(),
                                   3U, 0U, 0U, &cancelled_after_token) == JARVIS_STATUS_OK);
    CHECK(jarvis_generation_next(cancelled_after_token, &no_token, &has_token) == JARVIS_STATUS_OK);
    CHECK(has_token == 1U && no_token == 0U);
    CHECK(jarvis_generation_cancel(cancelled_after_token) == JARVIS_STATUS_OK);
    CHECK(jarvis_generation_next(cancelled_after_token, &no_token, &has_token) ==
          JARVIS_STATUS_CANCELLED);
    CHECK(get_generation_status(cancelled_after_token).generated_token_count == 1U);
    CHECK(get_generation_status(cancelled_after_token).state == JARVIS_GENERATION_CANCELLED);
    jarvis_generation_destroy(cancelled_after_token);

    jarvis_generation *expired_generation = nullptr;
    CHECK(jarvis_generation_create(model, generation_prompt.data(), generation_prompt.size(),
                                   2U, 0U, 0U, &expired_generation) == JARVIS_STATUS_OK);
    jarvis_model_destroy(model);
    CHECK(read_runtime_status(runtime).find("\"model_loaded\":false") != std::string::npos);
    CHECK(jarvis_generation_next(expired_generation, &no_token, &has_token) ==
          JARVIS_STATUS_HANDLE_EXPIRED);
    CHECK(get_generation_status(expired_generation).state == JARVIS_GENERATION_FAILED);
    jarvis_generation_destroy(expired_generation);
    jarvis_session_status expired_status{};
    expired_status.struct_size = static_cast<std::uint32_t>(sizeof(expired_status));
    expired_status.api_version = JARVIS_INFERENCE_API_VERSION;
    CHECK(jarvis_session_get_status(second, &expired_status) == JARVIS_STATUS_HANDLE_EXPIRED);
    CHECK(jarvis_session_reset(second) == JARVIS_STATUS_OK);
    jarvis_session_destroy(first);
    jarvis_session_destroy(second);
    jarvis_model *reloaded_model = nullptr;
    CHECK(jarvis_model_load(runtime, model_path.c_str(), nullptr, &reloaded_model) ==
          JARVIS_STATUS_OK);
    CHECK(reloaded_model != nullptr);
    CHECK(read_runtime_status(runtime).find("\"model_loaded\":true") != std::string::npos);
    jarvis_model_destroy(reloaded_model);
    CHECK(read_runtime_status(runtime).find("\"model_loaded\":false") != std::string::npos);
    jarvis_runtime_destroy(runtime);
}

void test_text_and_tokenizer_c_api() {
#ifndef JARVIS_QWEN3_TOKENIZER_ASSET_DIR
    std::cout << "SKIP: no local pinned tokenizer asset directory was configured.\n";
    return;
#else
    const std::filesystem::path tokenizer_directory(JARVIS_QWEN3_TOKENIZER_ASSET_DIR);
    constexpr std::array<const char *, 4> asset_names{{
        "tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt"}};
    for (const char *name : asset_names) {
        if (!std::filesystem::is_regular_file(tokenizer_directory / name)) {
            std::cout << "SKIP: local pinned tokenizer assets are not installed.\n";
            return;
        }
    }

    constexpr std::size_t full_tokenizer_vocab = 151669U;
    TemporaryModelDirectory model_directory;
    write_synthetic_model(model_directory.path(), full_tokenizer_vocab);

    jarvis_runtime *runtime = nullptr;
    CHECK(jarvis_runtime_create(nullptr, &runtime) == JARVIS_STATUS_OK);
    if (runtime == nullptr) {
        return;
    }
    jarvis_tokenizer *tokenizer = nullptr;
    const std::string tokenizer_path = tokenizer_directory.string();
    CHECK(jarvis_tokenizer_load(runtime, tokenizer_path.c_str(), &tokenizer) ==
          JARVIS_STATUS_OK);
    if (tokenizer == nullptr) {
        jarvis_runtime_destroy(runtime);
        return;
    }
    const jarvis::tokenizer::Qwen3Tokenizer reference_tokenizer =
        jarvis::tokenizer::Qwen3Tokenizer::load(tokenizer_directory);
    const auto byte_token_id = [&reference_tokenizer](const std::uint8_t byte) {
        const char raw_byte = static_cast<char>(byte);
        const std::string spelling = jarvis::tokenizer::ByteEncoder::encode(
            std::string_view(&raw_byte, 1U));
        const auto token_id = reference_tokenizer.id_for_token(spelling);
        if (!token_id) {
            throw std::runtime_error("pinned tokenizer is missing a raw-byte token");
        }
        return *token_id;
    };
    const std::array<std::uint32_t, 3> euro_token_ids{{
        byte_token_id(0xe2U), byte_token_id(0x82U), byte_token_id(0xacU)}};

    jarvis_tokenizer_info info{};
    info.struct_size = static_cast<std::uint32_t>(sizeof(info));
    info.api_version = JARVIS_INFERENCE_API_VERSION;
    CHECK(jarvis_tokenizer_get_info(tokenizer, &info) == JARVIS_STATUS_OK);
    CHECK(info.base_vocab_size == 151643U);
    CHECK(info.vocab_size == full_tokenizer_vocab);
    CHECK(info.model_max_length == 131072U);
    CHECK(info.has_eos_token == 1U);

    const std::string sample = "Hello, world!";
    size_t required_token_count = 0U;
    CHECK(jarvis_tokenizer_encode(tokenizer, sample.data(), sample.size(), nullptr, 0U,
                                  &required_token_count) == JARVIS_STATUS_BUFFER_TOO_SMALL);
    CHECK(required_token_count > 0U);
    std::vector<std::uint32_t> token_ids(required_token_count);
    CHECK(jarvis_tokenizer_encode(tokenizer, sample.data(), sample.size(), token_ids.data(),
                                  token_ids.size(), &required_token_count) == JARVIS_STATUS_OK);
    CHECK(required_token_count == token_ids.size());

    size_t required_text_bytes = 0U;
    CHECK(jarvis_tokenizer_decode(tokenizer, token_ids.data(), token_ids.size(), 0U,
                                  nullptr, 0U, &required_text_bytes) ==
          JARVIS_STATUS_BUFFER_TOO_SMALL);
    CHECK(required_text_bytes == sample.size() + 1U);
    std::vector<char> decoded(required_text_bytes);
    CHECK(jarvis_tokenizer_decode(tokenizer, token_ids.data(), token_ids.size(), 0U,
                                  decoded.data(), decoded.size(), &required_text_bytes) ==
          JARVIS_STATUS_OK);
    CHECK(std::string(decoded.data()) == sample);

    const std::string invalid_utf8("\xc0\xaf", 2U);
    required_token_count = 7U;
    CHECK(jarvis_tokenizer_encode(tokenizer, invalid_utf8.data(), invalid_utf8.size(), nullptr,
                                  0U, &required_token_count) == JARVIS_STATUS_INVALID_UTF8);
    CHECK(required_token_count == 0U);
    const std::uint32_t unknown_token = 999999U;
    CHECK(jarvis_tokenizer_decode(tokenizer, &unknown_token, 1U, 0U, nullptr, 0U,
                                  &required_text_bytes) == JARVIS_STATUS_UNKNOWN_TOKEN);

    const jarvis_chat_message message{
        "user", 4U, "hi", 2U, nullptr, 0U, 0U, 0U};
    required_text_bytes = 0U;
    CHECK(jarvis_tokenizer_render_chat(tokenizer, &message, 1U, nullptr, nullptr, 0U,
                                       &required_text_bytes) == JARVIS_STATUS_BUFFER_TOO_SMALL);
    std::vector<char> rendered(required_text_bytes);
    CHECK(jarvis_tokenizer_render_chat(tokenizer, &message, 1U, nullptr, rendered.data(),
                                       rendered.size(), &required_text_bytes) ==
          JARVIS_STATUS_OK);
    CHECK(std::string(rendered.data()) == "<|im_start|>user\nhi<|im_end|>\n");

    const std::string model_path = model_directory.path().string();
    jarvis_model *model = nullptr;
    CHECK(jarvis_model_load(runtime, model_path.c_str(), nullptr, &model) == JARVIS_STATUS_OK);
    if (model == nullptr) {
        jarvis_tokenizer_destroy(tokenizer);
        jarvis_runtime_destroy(runtime);
        return;
    }

    const std::string prompt = "!";
    jarvis_text_generation *generation = nullptr;
    CHECK(jarvis_text_generation_create(model, tokenizer, prompt.data(), prompt.size(), 100U,
                                        &generation) == JARVIS_STATUS_OK);
    CHECK(generation != nullptr);
    if (generation != nullptr) {
        char chunk[2]{};
        size_t chunk_required = 0U;
        std::uint32_t has_chunk = 0U;
        CHECK(jarvis_text_generation_next(generation, nullptr, 0U, &chunk_required,
                                          &has_chunk) == JARVIS_STATUS_BUFFER_TOO_SMALL);
        CHECK(has_chunk == 1U);
        CHECK(chunk_required == 2U);
        CHECK(jarvis_text_generation_next(generation, chunk, sizeof(chunk), &chunk_required,
                                          &has_chunk) == JARVIS_STATUS_OK);
        CHECK(has_chunk == 1U);
        std::string streamed(chunk);
        CHECK(streamed == "!");

        for (;;) {
            std::array<char, 64> next_chunk{};
            chunk_required = 0U;
            has_chunk = 0U;
            CHECK(jarvis_text_generation_next(generation, next_chunk.data(), next_chunk.size(),
                                              &chunk_required, &has_chunk) == JARVIS_STATUS_OK);
            if (has_chunk == 0U) {
                break;
            }
            streamed.append(next_chunk.data());
        }
        const jarvis_text_generation_status final_status =
            get_text_generation_status(generation);
        CHECK(final_status.state == JARVIS_TEXT_GENERATION_PARTIAL);
        CHECK(final_status.stop_reason == JARVIS_TEXT_STOP_CONTEXT_EXHAUSTED);
        CHECK(final_status.requested_max_new_tokens == 100U);
        CHECK(final_status.effective_max_new_tokens == 7U);
        CHECK(final_status.generated_token_count == 7U);
        CHECK(final_status.context_used == 8U);
        CHECK(final_status.context_limit == 8U);
        CHECK(streamed == "!!!!!!!");
        jarvis_text_generation_destroy(generation);
    }

    const std::string repeated_stop = "!!";
    const jarvis_utf8_span repeated_stop_span{
        repeated_stop.data(), repeated_stop.size()};
    const jarvis_text_generation_options stop_options{
        static_cast<std::uint32_t>(sizeof(jarvis_text_generation_options)),
        JARVIS_INFERENCE_API_VERSION, &repeated_stop_span, 1U};
    generation = nullptr;
    CHECK(jarvis_text_generation_create_with_options(
              model, tokenizer, prompt.data(), prompt.size(), 100U, &stop_options,
              &generation) == JARVIS_STATUS_OK);
    if (generation != nullptr) {
        std::array<char, 8> stopped_chunk{};
        size_t chunk_required = 0U;
        std::uint32_t has_chunk = 1U;
        CHECK(jarvis_text_generation_next(generation, stopped_chunk.data(),
                                          stopped_chunk.size(), &chunk_required,
                                          &has_chunk) == JARVIS_STATUS_OK);
        CHECK(has_chunk == 0U);
        const jarvis_text_generation_status stopped_status =
            get_text_generation_status(generation);
        CHECK(stopped_status.state == JARVIS_TEXT_GENERATION_COMPLETED);
        CHECK(stopped_status.stop_reason == JARVIS_TEXT_STOP_SEQUENCE);
        CHECK(stopped_status.cancellation_requested == 0U);
        CHECK(stopped_status.generated_token_count == 2U);
        const std::string stopped_runtime_status = read_runtime_status(runtime);
        CHECK(stopped_runtime_status.find(R"("active_generations":0)") !=
              std::string::npos);
        CHECK(stopped_runtime_status.find(R"("active_text_generations":0)") !=
              std::string::npos);
        jarvis_text_generation_destroy(generation);
    }

    const std::string invalid_stop("\xc0\xaf", 2U);
    const jarvis_utf8_span invalid_stop_span{invalid_stop.data(), invalid_stop.size()};
    const jarvis_text_generation_options invalid_stop_options{
        static_cast<std::uint32_t>(sizeof(jarvis_text_generation_options)),
        JARVIS_INFERENCE_API_VERSION, &invalid_stop_span, 1U};
    generation = nullptr;
    CHECK(jarvis_text_generation_create_with_options(
              model, tokenizer, prompt.data(), prompt.size(), 1U, &invalid_stop_options,
              &generation) == JARVIS_STATUS_INVALID_UTF8);
    CHECK(generation == nullptr);

    const jarvis_utf8_span empty_stop_span{"", 0U};
    const jarvis_text_generation_options empty_stop_options{
        static_cast<std::uint32_t>(sizeof(jarvis_text_generation_options)),
        JARVIS_INFERENCE_API_VERSION, &empty_stop_span, 1U};
    CHECK(jarvis_text_generation_create_with_options(
              model, tokenizer, prompt.data(), prompt.size(), 1U, &empty_stop_options,
              &generation) == JARVIS_STATUS_INVALID_ARGUMENT);
    CHECK(generation == nullptr);

    const jarvis_text_generation_options excessive_stop_options{
        static_cast<std::uint32_t>(sizeof(jarvis_text_generation_options)),
        JARVIS_INFERENCE_API_VERSION, &repeated_stop_span, 17U};
    CHECK(jarvis_text_generation_create_with_options(
              model, tokenizer, prompt.data(), prompt.size(), 1U, &excessive_stop_options,
              &generation) == JARVIS_STATUS_INVALID_ARGUMENT);
    CHECK(generation == nullptr);

    // Seeded sampling through the options ABI is deterministic, and an
    // invalid top_p is rejected before any generation state is created.
    const jarvis_text_generation_options sampling_options{
        static_cast<std::uint32_t>(sizeof(jarvis_text_generation_options)),
        JARVIS_INFERENCE_API_VERSION, nullptr, 0U,
        1.0, 0U, 1.0, 1U, 0U, 42U};
    std::string first_sampled;
    std::string second_sampled;
    for (std::string *sampled : {&first_sampled, &second_sampled}) {
        generation = nullptr;
        CHECK(jarvis_text_generation_create_with_options(
                  model, tokenizer, prompt.data(), prompt.size(), 4U, &sampling_options,
                  &generation) == JARVIS_STATUS_OK);
        if (generation != nullptr) {
            for (;;) {
                std::array<char, 64> next_chunk{};
                size_t chunk_required = 0U;
                std::uint32_t has_chunk = 0U;
                CHECK(jarvis_text_generation_next(
                          generation, next_chunk.data(), next_chunk.size(),
                          &chunk_required, &has_chunk) == JARVIS_STATUS_OK);
                if (has_chunk == 0U) {
                    break;
                }
                sampled->append(next_chunk.data());
            }
            jarvis_text_generation_destroy(generation);
        }
    }
    CHECK(!first_sampled.empty());
    CHECK(first_sampled == second_sampled);

    const jarvis_text_generation_options invalid_sampling_options{
        static_cast<std::uint32_t>(sizeof(jarvis_text_generation_options)),
        JARVIS_INFERENCE_API_VERSION, nullptr, 0U,
        1.0, 0U, 0.0, 1U, 0U, 42U};
    generation = nullptr;
    CHECK(jarvis_text_generation_create_with_options(
              model, tokenizer, prompt.data(), prompt.size(), 1U,
              &invalid_sampling_options, &generation) == JARVIS_STATUS_INVALID_ARGUMENT);
    CHECK(generation == nullptr);

    const std::string too_many_digits = "123456789";
    generation = nullptr;
    CHECK(jarvis_text_generation_create(model, tokenizer, too_many_digits.data(),
                                        too_many_digits.size(), 1U, &generation) ==
          JARVIS_STATUS_CONTEXT_OVERFLOW);
    CHECK(generation == nullptr);

    generation = nullptr;
    CHECK(jarvis_text_generation_create(model, tokenizer, prompt.data(), prompt.size(), 0U,
                                        &generation) == JARVIS_STATUS_OK);
    if (generation != nullptr) {
        CHECK(get_text_generation_status(generation).state ==
              JARVIS_TEXT_GENERATION_COMPLETED);
        std::array<char, 8> empty_chunk{};
        size_t chunk_required = 0U;
        std::uint32_t has_chunk = 1U;
        CHECK(jarvis_text_generation_next(generation, empty_chunk.data(), empty_chunk.size(),
                                          &chunk_required, &has_chunk) == JARVIS_STATUS_OK);
        CHECK(has_chunk == 0U);
        jarvis_text_generation_destroy(generation);
    }

    generation = nullptr;
    CHECK(jarvis_text_generation_create(model, tokenizer, prompt.data(), prompt.size(), 3U,
                                        &generation) == JARVIS_STATUS_OK);
    if (generation != nullptr) {
        CHECK(jarvis_text_generation_cancel(generation) == JARVIS_STATUS_OK);
        std::array<char, 8> empty_chunk{};
        size_t chunk_required = 0U;
        std::uint32_t has_chunk = 1U;
        CHECK(jarvis_text_generation_next(generation, empty_chunk.data(), empty_chunk.size(),
                                          &chunk_required, &has_chunk) == JARVIS_STATUS_OK);
        CHECK(has_chunk == 0U);
        const jarvis_text_generation_status cancelled_status =
            get_text_generation_status(generation);
        CHECK(cancelled_status.state == JARVIS_TEXT_GENERATION_CANCELLED);
        CHECK(cancelled_status.stop_reason == JARVIS_TEXT_STOP_CANCELLED);
        jarvis_text_generation_destroy(generation);
    }

    jarvis_model_destroy(model);
    model = nullptr;
    TemporaryModelDirectory unicode_model_directory;
    const auto customize_unicode_model = [euro_token_ids](
        std::vector<FixtureTensor> &tensors) {
        const auto find_tensor = [&tensors](const std::string_view name)
            -> FixtureTensor & {
            const auto found = std::find_if(
                tensors.begin(), tensors.end(), [name](const FixtureTensor &tensor) {
                    return tensor.name == name;
                });
            if (found == tensors.end()) {
                throw std::runtime_error("synthetic Unicode model tensor is missing");
            }
            return *found;
        };
        FixtureTensor &embeddings = find_tensor("model.embed_tokens.weight");
        embeddings.values.assign(full_tokenizer_vocab * 4U, 0.0F);
        const std::array<std::uint32_t, 4> input_tokens{{
            0U, euro_token_ids[0], euro_token_ids[1], euro_token_ids[2]}};
        for (std::size_t feature = 0U; feature < input_tokens.size(); ++feature) {
            embeddings.values[static_cast<std::size_t>(input_tokens[feature]) * 4U +
                              feature] = 1.0F;
        }
        FixtureTensor &lm_head = find_tensor("lm_head.weight");
        lm_head.values.assign(full_tokenizer_vocab * 4U, 0.0F);
        for (std::size_t feature = 0U; feature < euro_token_ids.size(); ++feature) {
            lm_head.values[static_cast<std::size_t>(euro_token_ids[feature]) * 4U +
                           feature] = 1.0F;
        }
    };
    write_synthetic_model(unicode_model_directory.path(), full_tokenizer_vocab,
                          customize_unicode_model);
    const std::string unicode_model_path = unicode_model_directory.path().string();
    jarvis_model *unicode_model = nullptr;
    CHECK(jarvis_model_load(runtime, unicode_model_path.c_str(), nullptr, &unicode_model) ==
          JARVIS_STATUS_OK);
    if (unicode_model != nullptr) {
        generation = nullptr;
        CHECK(jarvis_text_generation_create(unicode_model, tokenizer, prompt.data(),
                                            prompt.size(), 3U, &generation) ==
              JARVIS_STATUS_OK);
        if (generation != nullptr) {
            std::array<char, 4> euro_chunk{};
            size_t chunk_required = 0U;
            std::uint32_t has_chunk = 0U;
            CHECK(jarvis_text_generation_next(generation, nullptr, 0U, &chunk_required,
                                              &has_chunk) ==
                  JARVIS_STATUS_BUFFER_TOO_SMALL);
            CHECK(has_chunk == 1U);
            CHECK(chunk_required == euro_chunk.size());
            CHECK(jarvis_text_generation_next(generation, euro_chunk.data(),
                                              euro_chunk.size(), &chunk_required,
                                              &has_chunk) == JARVIS_STATUS_OK);
            CHECK(has_chunk == 1U);
            CHECK(std::string_view(euro_chunk.data(), 3U) ==
                  std::string_view("\xe2\x82\xac", 3U));
            const jarvis_text_generation_status unicode_status =
                get_text_generation_status(generation);
            CHECK(unicode_status.state == JARVIS_TEXT_GENERATION_COMPLETED);
            CHECK(unicode_status.generated_token_count == 3U);
            chunk_required = 0U;
            has_chunk = 1U;
            CHECK(jarvis_text_generation_next(generation, nullptr, 0U, &chunk_required,
                                              &has_chunk) == JARVIS_STATUS_OK);
            CHECK(has_chunk == 0U);
            jarvis_text_generation_destroy(generation);
        }
        jarvis_model_destroy(unicode_model);
    }
    jarvis_tokenizer_destroy(tokenizer);
    jarvis_runtime_destroy(runtime);
#endif
}

void test_memory_limits_and_failed_forward_transaction() {
    TemporaryModelDirectory directory;
    write_synthetic_model(directory.path());
    const std::string model_path = directory.path().string();

    jarvis_runtime_options low_options{};
    low_options.struct_size = static_cast<std::uint32_t>(sizeof(low_options));
    low_options.abi_version = JARVIS_RUNTIME_ABI_VERSION;
    low_options.memory_limit_bytes = 703U;
    jarvis_runtime *low_runtime = nullptr;
    CHECK(jarvis_runtime_create(&low_options, &low_runtime) == JARVIS_STATUS_OK);
    jarvis_model *rejected = nullptr;
    CHECK(jarvis_model_load(low_runtime, model_path.c_str(), nullptr, &rejected) ==
          JARVIS_STATUS_OUT_OF_MEMORY);
    CHECK(rejected == nullptr);
    CHECK(read_runtime_status(low_runtime).find("\"model_loaded\":false") != std::string::npos);
    jarvis_runtime_destroy(low_runtime);

    jarvis_runtime_options exact_options = low_options;
    exact_options.memory_limit_bytes = 704U;
    jarvis_runtime *runtime = nullptr;
    CHECK(jarvis_runtime_create(&exact_options, &runtime) == JARVIS_STATUS_OK);
    jarvis_model *model = nullptr;
    CHECK(jarvis_model_load(runtime, model_path.c_str(), nullptr, &model) == JARVIS_STATUS_OK);
    if (model == nullptr) {
        jarvis_runtime_destroy(runtime);
        return;
    }
    jarvis_session *session = nullptr;
    CHECK(jarvis_session_create(model, nullptr, &session) == JARVIS_STATUS_OK);
    if (session != nullptr) {
        const std::uint32_t token = 0U;
        std::array<float, 5> logits{};
        size_t required = 0U;
        CHECK(jarvis_session_forward(session, &token, 1U, 1U, logits.data(), logits.size(),
                                     &required) == JARVIS_STATUS_OUT_OF_MEMORY);
        CHECK(get_session_status(session).sequence_length == 0U);
        jarvis_session_destroy(session);
    }
    const std::uint32_t prompt_token = 0U;
    jarvis_generation *generation = nullptr;
    CHECK(jarvis_generation_create(model, &prompt_token, 1U, 1U, 0U, 0U,
                                   &generation) == JARVIS_STATUS_OK);
    std::uint32_t generated_token = 0U;
    std::uint32_t has_token = 0U;
    CHECK(jarvis_generation_next(generation, &generated_token, &has_token) ==
          JARVIS_STATUS_OUT_OF_MEMORY);
    CHECK(get_generation_status(generation).state == JARVIS_GENERATION_FAILED);
    CHECK(get_generation_status(generation).generated_token_count == 0U);
    const std::string exhausted_status = read_runtime_status(runtime);
    CHECK(exhausted_status.find("\"last_error_code\":3") != std::string::npos);
    CHECK(exhausted_status.find("\"allocation_failures\":2") != std::string::npos);
    jarvis_generation_destroy(generation);
    jarvis_model_destroy(model);
    jarvis_runtime_destroy(runtime);
}

void test_c_api_chunked_session_budget_failure_and_recovery() {
    TemporaryModelDirectory directory;
    write_synthetic_model(directory.path());
    const std::string model_path = directory.path().string();
    const std::uint32_t first_token = 1U;
    const std::uint32_t second_token = 2U;
    std::array<float, 5> logits{};
    size_t required = 0U;

    jarvis_runtime *calibration_runtime = nullptr;
    CHECK(jarvis_runtime_create(nullptr, &calibration_runtime) == JARVIS_STATUS_OK);
    if (calibration_runtime == nullptr) {
        return;
    }
    jarvis_model *calibration_model = nullptr;
    CHECK(jarvis_model_load(calibration_runtime, model_path.c_str(), nullptr,
                           &calibration_model) == JARVIS_STATUS_OK);
    if (calibration_model == nullptr) {
        jarvis_runtime_destroy(calibration_runtime);
        return;
    }
    const std::size_t weight_bytes = runtime_status_size(
        read_runtime_status(calibration_runtime), "memory_used_bytes");
    jarvis_session *calibration_session = nullptr;
    CHECK(jarvis_session_create(calibration_model, nullptr, &calibration_session) ==
          JARVIS_STATUS_OK);
    if (calibration_session == nullptr) {
        jarvis_model_destroy(calibration_model);
        jarvis_runtime_destroy(calibration_runtime);
        return;
    }
    CHECK(jarvis_session_forward(calibration_session, &first_token, 1U, 1U,
                                 logits.data(), logits.size(), &required) == JARVIS_STATUS_OK);
    const std::size_t first_step_peak = runtime_status_size(
        read_runtime_status(calibration_runtime), "memory_peak_used_bytes");
    CHECK(jarvis_session_forward(calibration_session, &second_token, 1U, 1U,
                                 logits.data(), logits.size(), &required) == JARVIS_STATUS_OK);
    const std::size_t two_step_peak = runtime_status_size(
        read_runtime_status(calibration_runtime), "memory_peak_used_bytes");
    jarvis_session_destroy(calibration_session);
    jarvis_model_destroy(calibration_model);
    jarvis_runtime_destroy(calibration_runtime);
    CHECK(two_step_peak > first_step_peak + 1U);
    if (two_step_peak <= first_step_peak + 1U || two_step_peak <= 1U) {
        return;
    }

    jarvis_runtime_options constrained_options{};
    constrained_options.struct_size = static_cast<std::uint32_t>(sizeof(constrained_options));
    constrained_options.abi_version = JARVIS_RUNTIME_ABI_VERSION;
    constrained_options.memory_limit_bytes = two_step_peak - 1U;
    CHECK(constrained_options.memory_limit_bytes > weight_bytes);
    jarvis_runtime *runtime = nullptr;
    CHECK(jarvis_runtime_create(&constrained_options, &runtime) == JARVIS_STATUS_OK);
    if (runtime == nullptr) {
        return;
    }
    jarvis_model *model = nullptr;
    CHECK(jarvis_model_load(runtime, model_path.c_str(), nullptr, &model) == JARVIS_STATUS_OK);
    if (model == nullptr) {
        jarvis_runtime_destroy(runtime);
        return;
    }
    jarvis_session *session = nullptr;
    CHECK(jarvis_session_create(model, nullptr, &session) == JARVIS_STATUS_OK);
    if (session == nullptr) {
        jarvis_model_destroy(model);
        jarvis_runtime_destroy(runtime);
        return;
    }
    CHECK(jarvis_session_forward(session, &first_token, 1U, 1U,
                                 logits.data(), logits.size(), &required) == JARVIS_STATUS_OK);
    CHECK(get_session_status(session).sequence_length == 1U);
    CHECK(jarvis_session_forward(session, &second_token, 1U, 1U,
                                 logits.data(), logits.size(), &required) ==
          JARVIS_STATUS_OUT_OF_MEMORY);
    CHECK(get_session_status(session).sequence_length == 1U);
    CHECK(runtime_status_size(read_runtime_status(runtime), "allocation_failures") != 0U);

    CHECK(jarvis_session_reset(session) == JARVIS_STATUS_OK);
    CHECK(get_session_status(session).sequence_length == 0U);
    CHECK(jarvis_session_forward(session, &first_token, 1U, 1U,
                                 logits.data(), logits.size(), &required) == JARVIS_STATUS_OK);
    CHECK(get_session_status(session).sequence_length == 1U);
    jarvis_session_destroy(session);
    CHECK(runtime_status_size(read_runtime_status(runtime), "memory_used_bytes") == weight_bytes);
    jarvis_model_destroy(model);
    jarvis_runtime_destroy(runtime);
}

void test_concurrent_sessions_and_ordered_generation_polls() {
    TemporaryModelDirectory directory;
    write_synthetic_model(directory.path());
    jarvis_runtime *runtime = nullptr;
    CHECK(jarvis_runtime_create(nullptr, &runtime) == JARVIS_STATUS_OK);
    const std::string model_path = directory.path().string();
    jarvis_model *model = nullptr;
    CHECK(jarvis_model_load(runtime, model_path.c_str(), nullptr, &model) == JARVIS_STATUS_OK);
    if (model == nullptr) {
        jarvis_runtime_destroy(runtime);
        return;
    }

    jarvis_session *first = nullptr;
    jarvis_session *second = nullptr;
    jarvis_session *shared = nullptr;
    CHECK(jarvis_session_create(model, nullptr, &first) == JARVIS_STATUS_OK);
    CHECK(jarvis_session_create(model, nullptr, &second) == JARVIS_STATUS_OK);
    CHECK(jarvis_session_create(model, nullptr, &shared) == JARVIS_STATUS_OK);
    std::atomic<bool> start{false};
    std::array<jarvis_status_code, 4> first_results{};
    std::array<jarvis_status_code, 4> second_results{};
    const auto run_session = [&start](jarvis_session *session, const std::uint32_t token,
                                      std::array<jarvis_status_code, 4> &results) {
        while (!start.load(std::memory_order_acquire)) {
            std::this_thread::yield();
        }
        for (std::size_t index = 0U; index < results.size(); ++index) {
            std::array<float, 5> logits{};
            size_t required = 0U;
            results[index] = jarvis_session_forward(session, &token, 1U, 1U, logits.data(),
                                                     logits.size(), &required);
        }
    };
    std::thread first_worker(run_session, first, 1U, std::ref(first_results));
    std::thread second_worker(run_session, second, 2U, std::ref(second_results));
    start.store(true, std::memory_order_release);
    first_worker.join();
    second_worker.join();
    for (const jarvis_status_code result : first_results) {
        CHECK(result == JARVIS_STATUS_OK);
    }
    for (const jarvis_status_code result : second_results) {
        CHECK(result == JARVIS_STATUS_OK);
    }
    CHECK(get_session_status(first).sequence_length == 4U);
    CHECK(get_session_status(second).sequence_length == 4U);

    start.store(false, std::memory_order_release);
    std::array<jarvis_status_code, 2> shared_results{};
    const auto run_one = [&start, shared](const std::uint32_t token,
                                          jarvis_status_code &result) {
        while (!start.load(std::memory_order_acquire)) {
            std::this_thread::yield();
        }
        std::array<float, 5> logits{};
        size_t required = 0U;
        result = jarvis_session_forward(shared, &token, 1U, 1U, logits.data(), logits.size(),
                                        &required);
    };
    std::thread shared_first(run_one, 3U, std::ref(shared_results[0]));
    std::thread shared_second(run_one, 4U, std::ref(shared_results[1]));
    start.store(true, std::memory_order_release);
    shared_first.join();
    shared_second.join();
    CHECK(shared_results[0] == JARVIS_STATUS_OK);
    CHECK(shared_results[1] == JARVIS_STATUS_OK);
    CHECK(get_session_status(shared).sequence_length == 2U);

    const std::array<std::uint32_t, 2> prompt{{1U, 2U}};
    jarvis_generation *generation = nullptr;
    CHECK(jarvis_generation_create(model, prompt.data(), prompt.size(), 3U, 0U, 0U,
                                   &generation) == JARVIS_STATUS_OK);
    std::array<std::uint32_t, 2> tokens{};
    std::array<std::uint32_t, 2> has_tokens{};
    std::array<jarvis_status_code, 2> poll_results{};
    start.store(false, std::memory_order_release);
    const auto poll = [&start, generation](std::uint32_t &token, std::uint32_t &has,
                                           jarvis_status_code &result) {
        while (!start.load(std::memory_order_acquire)) {
            std::this_thread::yield();
        }
        result = jarvis_generation_next(generation, &token, &has);
    };
    std::thread poll_first(poll, std::ref(tokens[0]), std::ref(has_tokens[0]),
                           std::ref(poll_results[0]));
    std::thread poll_second(poll, std::ref(tokens[1]), std::ref(has_tokens[1]),
                            std::ref(poll_results[1]));
    start.store(true, std::memory_order_release);
    poll_first.join();
    poll_second.join();
    CHECK(poll_results[0] == JARVIS_STATUS_OK && poll_results[1] == JARVIS_STATUS_OK);
    CHECK(has_tokens[0] == 1U && has_tokens[1] == 1U);
    CHECK(tokens[0] == 0U && tokens[1] == 0U);
    CHECK(get_generation_status(generation).generated_token_count == 2U);
    jarvis_generation_destroy(generation);

    jarvis_session_destroy(first);
    jarvis_session_destroy(second);
    jarvis_session_destroy(shared);
    jarvis_model_destroy(model);
    jarvis_runtime_destroy(runtime);
}

void test_concurrent_generation_cancellation() {
    TemporaryModelDirectory directory;
    write_synthetic_model(directory.path());
    jarvis_runtime *runtime = nullptr;
    CHECK(jarvis_runtime_create(nullptr, &runtime) == JARVIS_STATUS_OK);
    const std::string model_path = directory.path().string();
    jarvis_model *model = nullptr;
    CHECK(jarvis_model_load(runtime, model_path.c_str(), nullptr, &model) == JARVIS_STATUS_OK);
    if (model == nullptr) {
        jarvis_runtime_destroy(runtime);
        return;
    }
    const std::array<std::uint32_t, 4> prompt{{1U, 2U, 3U, 4U}};
    jarvis_generation *generation = nullptr;
    CHECK(jarvis_generation_create(model, prompt.data(), prompt.size(), 3U, 0U, 0U,
                                   &generation) == JARVIS_STATUS_OK);
    std::atomic<bool> poll_started{false};
    jarvis_status_code poll_result = JARVIS_STATUS_INTERNAL_ERROR;
    std::uint32_t token = 0U;
    std::uint32_t has_token = 0U;
    std::thread poller([&] {
        poll_started.store(true, std::memory_order_release);
        poll_result = jarvis_generation_next(generation, &token, &has_token);
    });
    while (!poll_started.load(std::memory_order_acquire)) {
        std::this_thread::yield();
    }
    jarvis_status_code cancellation_result = JARVIS_STATUS_INTERNAL_ERROR;
    std::thread canceller([&] {
        cancellation_result = jarvis_generation_cancel(generation);
    });
    canceller.join();
    poller.join();
    CHECK(cancellation_result == JARVIS_STATUS_OK);
    if (poll_result == JARVIS_STATUS_OK) {
        CHECK(has_token == 1U);
        CHECK(jarvis_generation_next(generation, &token, &has_token) ==
              JARVIS_STATUS_CANCELLED);
    } else {
        CHECK(poll_result == JARVIS_STATUS_CANCELLED);
        CHECK(has_token == 0U);
    }
    CHECK(get_generation_status(generation).state == JARVIS_GENERATION_CANCELLED);
    CHECK(get_generation_status(generation).generated_token_count <= 1U);
    CHECK(read_runtime_status(runtime).find("\"active_generations\":0") !=
          std::string::npos);
    jarvis_generation_destroy(generation);
    jarvis_model_destroy(model);
    jarvis_runtime_destroy(runtime);
}

void test_child_handles_after_runtime_destroy() {
    TemporaryModelDirectory directory;
    write_synthetic_model(directory.path());
    jarvis_runtime *runtime = nullptr;
    CHECK(jarvis_runtime_create(nullptr, &runtime) == JARVIS_STATUS_OK);
    const std::string model_path = directory.path().string();
    jarvis_model *model = nullptr;
    CHECK(jarvis_model_load(runtime, model_path.c_str(), nullptr, &model) == JARVIS_STATUS_OK);
    if (model == nullptr) {
        jarvis_runtime_destroy(runtime);
        return;
    }
    jarvis_session *session = nullptr;
    CHECK(jarvis_session_create(model, nullptr, &session) == JARVIS_STATUS_OK);
    jarvis_runtime_destroy(runtime);
    if (session != nullptr) {
        const std::uint32_t token = 0U;
        std::array<float, 5> logits{};
        size_t required = 0U;
        CHECK(jarvis_session_forward(session, &token, 1U, 1U, logits.data(), logits.size(),
                                     &required) == JARVIS_STATUS_HANDLE_EXPIRED);
        CHECK(jarvis_session_reset(session) == JARVIS_STATUS_OK);
    }
    jarvis_session_destroy(session);
    jarvis_model_destroy(model);
}

} // namespace

int main() {
    try {
        test_synthetic_model_api();
        test_text_and_tokenizer_c_api();
        test_memory_limits_and_failed_forward_transaction();
        test_c_api_chunked_session_budget_failure_and_recovery();
        test_concurrent_sessions_and_ordered_generation_polls();
        test_concurrent_generation_cancellation();
        test_child_handles_after_runtime_destroy();
    } catch (const std::exception &error) {
        std::cerr << "C API model test threw unexpectedly: " << error.what() << '\n';
        ++failures;
    }
    if (failures != 0) {
        std::cerr << failures << " C API model test(s) failed.\n";
        return 1;
    }
    std::cout << "Native C ABI model and session tests passed.\n";
    return 0;
}
