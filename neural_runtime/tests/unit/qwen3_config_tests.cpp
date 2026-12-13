#include "jarvis/model/qwen3_config.h"

#include <atomic>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <utility>

namespace {

int failures = 0;
std::atomic<unsigned long long> file_counter{0};

#define CHECK(condition)                                                            \
    do {                                                                            \
        if (!(condition)) {                                                         \
            std::cerr << __FILE__ << ':' << __LINE__ << ": CHECK failed: "         \
                      << #condition << '\n';                                       \
            ++failures;                                                             \
        }                                                                           \
    } while (false)

class TemporaryConfig final {
public:
    explicit TemporaryConfig(std::filesystem::path path) : path_(std::move(path)) {}
    TemporaryConfig(const TemporaryConfig&) = delete;
    TemporaryConfig& operator=(const TemporaryConfig&) = delete;
    TemporaryConfig(TemporaryConfig&& other) noexcept : path_(std::move(other.path_)) {
        other.path_.clear();
    }
    ~TemporaryConfig() {
        if (!path_.empty()) {
            std::error_code ignored;
            std::filesystem::remove(path_, ignored);
        }
    }
    [[nodiscard]] const std::filesystem::path& path() const noexcept { return path_; }

private:
    std::filesystem::path path_;
};

TemporaryConfig write_config(const std::string& contents) {
    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    const auto id = file_counter.fetch_add(1, std::memory_order_relaxed);
    const auto path = std::filesystem::temp_directory_path() /
        ("jarvis_qwen3_config_" + std::to_string(stamp) + "_" +
         std::to_string(id) + ".json");
    std::ofstream output(path, std::ios::binary | std::ios::trunc);
    output.write(contents.data(), static_cast<std::streamsize>(contents.size()));
    output.close();
    if (!output) {
        throw std::runtime_error("could not write config fixture");
    }
    return TemporaryConfig(path);
}

const std::string kPromptShapeConfig = R"json({
  "model_type": "qwen3",
  "architectures": ["Qwen3ForCausalLM"],
  "hidden_size": 1024,
  "intermediate_size": 3072,
  "num_hidden_layers": 28,
  "num_attention_heads": 16,
  "num_key_value_heads": 8,
  "head_dim": 128,
  "vocab_size": 151936,
  "rms_norm_eps": 1e-6,
  "rope_theta": 1e6,
  "max_position_embeddings": 40960,
  "hidden_act": "silu",
  "tie_word_embeddings": true,
  "attention_bias": false,
  "attention_dropout": 0.0,
  "rope_scaling": null
})json";

const std::string kSmallConfig = R"json({
  "model_type":"qwen3",
  "architectures":["Qwen3ForCausalLM"],
  "hidden_size":24,
  "intermediate_size":48,
  "num_hidden_layers":2,
  "num_attention_heads":3,
  "num_key_value_heads":1,
  "head_dim":8,
  "vocab_size":64,
  "rms_norm_eps":0.00001,
  "rope_theta":500000,
  "max_position_embeddings":512,
  "hidden_act":"silu",
  "tie_word_embeddings":false,
  "attention_bias":false
})json";

template <typename Function>
void expect_config_error(Function&& function, const std::string& expected) {
    try {
        function();
        std::cerr << "Expected Qwen3 config error: " << expected << '\n';
        ++failures;
    } catch (const jarvis::model::Qwen3ConfigError& error) {
        CHECK(std::string(error.what()).find(expected) != std::string::npos);
    } catch (const std::exception& error) {
        std::cerr << "Wrong config exception: " << error.what() << '\n';
        ++failures;
    }
}

void test_prompt_shape_config() {
    const auto config = jarvis::model::Qwen3Config::parse(
        kPromptShapeConfig, "prompt-shaped fixture");
    CHECK(config.model_type == "qwen3");
    CHECK(config.architectures.size() == 1);
    CHECK(config.hidden_size == 1024);
    CHECK(config.intermediate_size == 3072);
    CHECK(config.num_hidden_layers == 28);
    CHECK(config.num_attention_heads == 16);
    CHECK(config.num_key_value_heads == 8);
    CHECK(config.head_dim == 128);
    CHECK(config.vocab_size == 151936);
    CHECK(config.max_position_embeddings == 40960);
    CHECK(config.tie_word_embeddings);
    CHECK(!config.attention_bias);
    CHECK(config.q_projection_size() == 2048);
    CHECK(config.kv_projection_size() == 1024);
    CHECK(config.rms_norm_eps > 0.0 && config.rms_norm_eps < 1e-5);
    CHECK(config.rope_theta == 1'000'000.0);
}

void test_config_from_file_and_variable_dimensions() {
    TemporaryConfig fixture = write_config(kSmallConfig);
    const auto config = jarvis::model::Qwen3Config::from_file(fixture.path());
    CHECK(config.hidden_size == 24);
    CHECK(config.num_attention_heads == 3);
    CHECK(config.num_key_value_heads == 1);
    CHECK(config.head_dim == 8);
    CHECK(config.q_projection_size() == 24);
    CHECK(config.kv_projection_size() == 8);
    CHECK(!config.tie_word_embeddings);

    const auto parsed = jarvis::model::Qwen3Config::parse(kSmallConfig);
    CHECK(parsed.q_projection_size() == config.q_projection_size());
}

void test_validation_errors() {
    expect_config_error(
        [] { (void)jarvis::model::Qwen3Config::parse("{\"model_type\":"); },
        "unexpected end of JSON");

    std::string wrong_type = kSmallConfig;
    wrong_type.replace(wrong_type.find("qwen3"), 5, "llama");
    expect_config_error([&] { (void)jarvis::model::Qwen3Config::parse(wrong_type); },
                        "unsupported model_type");

    std::string wrong_arch = kSmallConfig;
    wrong_arch.replace(wrong_arch.find("Qwen3ForCausalLM"), 16, "Qwen3Model");
    expect_config_error([&] { (void)jarvis::model::Qwen3Config::parse(wrong_arch); },
                        "does not include Qwen3ForCausalLM");

    std::string incompatible_heads = kSmallConfig;
    incompatible_heads.replace(incompatible_heads.find("\"num_key_value_heads\":1"),
                               std::string("\"num_key_value_heads\":1").size(),
                               "\"num_key_value_heads\":2");
    expect_config_error(
        [&] { (void)jarvis::model::Qwen3Config::parse(incompatible_heads); },
        "divisible by num_key_value_heads");

    std::string unsupported_activation = kSmallConfig;
    unsupported_activation.replace(unsupported_activation.find("silu"), 4, "gelu");
    expect_config_error(
        [&] { (void)jarvis::model::Qwen3Config::parse(unsupported_activation); },
        "unsupported hidden_act");

    std::string biased_attention = kSmallConfig;
    biased_attention.replace(biased_attention.find("\"attention_bias\":false"),
                             std::string("\"attention_bias\":false").size(),
                             "\"attention_bias\":true");
    expect_config_error(
        [&] { (void)jarvis::model::Qwen3Config::parse(biased_attention); },
        "attention_bias=true");

    std::string odd_head_dim = kSmallConfig;
    odd_head_dim.replace(odd_head_dim.find("\"head_dim\":8"),
                         std::string("\"head_dim\":8").size(), "\"head_dim\":7");
    expect_config_error([&] { (void)jarvis::model::Qwen3Config::parse(odd_head_dim); },
                        "head_dim must be even");

    std::string scaled_rope = kSmallConfig;
    scaled_rope.replace(scaled_rope.find("\"attention_bias\":false"),
                        std::string("\"attention_bias\":false").size(),
                        "\"attention_bias\":false,\"rope_scaling\":{\"rope_type\":\"linear\",\"factor\":2.0}");
    expect_config_error([&] { (void)jarvis::model::Qwen3Config::parse(scaled_rope); },
                        "non-null rope_scaling is unsupported");

    std::string sliding_window = kSmallConfig;
    sliding_window.replace(sliding_window.find("\"attention_bias\":false"),
                           std::string("\"attention_bias\":false").size(),
                           "\"attention_bias\":false,\"use_sliding_window\":true");
    expect_config_error([&] { (void)jarvis::model::Qwen3Config::parse(sliding_window); },
                        "use_sliding_window=true is unsupported");

    std::string partial_rope = kSmallConfig;
    partial_rope.replace(partial_rope.find("\"attention_bias\":false"),
                         std::string("\"attention_bias\":false").size(),
                         "\"attention_bias\":false,\"partial_rotary_factor\":0.5");
    expect_config_error([&] { (void)jarvis::model::Qwen3Config::parse(partial_rope); },
                        "partial_rotary_factor != 1.0 is unsupported");

    std::string no_head_dim = kSmallConfig;
    const auto head_dim_field = no_head_dim.find("  \"head_dim\":8,\n");
    CHECK(head_dim_field != std::string::npos);
    if (head_dim_field != std::string::npos) {
        no_head_dim.erase(head_dim_field, std::string("  \"head_dim\":8,\n").size());
    }
    expect_config_error([&] { (void)jarvis::model::Qwen3Config::parse(no_head_dim); },
                        "required config field 'head_dim' is missing");

    expect_config_error(
        [] { (void)jarvis::model::Qwen3Config::from_file("missing-qwen3-config.json"); },
        "cannot stat model config");
}

}  // namespace

int main() {
    test_prompt_shape_config();
    test_config_from_file_and_variable_dimensions();
    test_validation_errors();
    if (failures != 0) {
        std::cerr << failures << " Qwen3 config test(s) failed\n";
        return 1;
    }
    std::cout << "All Qwen3 config tests passed.\n";
    return 0;
}
