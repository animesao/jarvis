#include "jarvis/model/qwen3_config.h"

#include "json_parser.h"

#include <cmath>
#include <fstream>
#include <iterator>
#include <limits>
#include <string>
#include <system_error>

namespace jarvis::model {
namespace {

constexpr std::size_t kMaxConfigBytes = 16U * 1024U * 1024U;

const detail::JsonValue& required_field(const detail::JsonValue::Object& object,
                                        const char* name) {
    const auto found = object.find(name);
    if (found == object.end()) {
        throw Qwen3ConfigError(std::string("required config field '") + name + "' is missing");
    }
    return found->second;
}

std::size_t read_size(const detail::JsonValue::Object& object, const char* name) {
    const std::uint64_t value = detail::as_u64(required_field(object, name), name);
    if (value > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())) {
        throw Qwen3ConfigError(std::string("config field '") + name +
                               "' does not fit size_t");
    }
    return static_cast<std::size_t>(value);
}

void checked_product(const std::size_t lhs,
                     const std::size_t rhs,
                     const char* description) {
    if (rhs != 0 && lhs > std::numeric_limits<std::size_t>::max() / rhs) {
        throw Qwen3ConfigError(std::string(description) + " overflows size_t");
    }
}

}  // namespace

Qwen3Config Qwen3Config::from_file(const std::filesystem::path& path) {
    std::error_code error_code;
    const std::uintmax_t file_size = std::filesystem::file_size(path, error_code);
    if (error_code) {
        throw Qwen3ConfigError("cannot stat model config '" + path.string() +
                               "': " + error_code.message());
    }
    if (file_size == 0) {
        throw Qwen3ConfigError("model config '" + path.string() + "' is empty");
    }
    if (file_size > kMaxConfigBytes) {
        throw Qwen3ConfigError("model config '" + path.string() +
                               "' exceeds the 16 MiB size limit");
    }
    if (file_size > static_cast<std::uintmax_t>(
                         std::numeric_limits<std::streamsize>::max())) {
        throw Qwen3ConfigError("model config is too large for stream I/O");
    }

    std::ifstream input(path, std::ios::binary);
    if (!input) {
        throw Qwen3ConfigError("cannot open model config '" + path.string() + "'");
    }
    std::string contents(static_cast<std::size_t>(file_size), '\0');
    input.read(contents.data(), static_cast<std::streamsize>(contents.size()));
    if (!input || input.gcount() != static_cast<std::streamsize>(contents.size())) {
        throw Qwen3ConfigError("short read while loading model config '" +
                               path.string() + "'");
    }
    return parse(contents, path.string());
}

Qwen3Config Qwen3Config::parse(const std::string_view json,
                               const std::string_view source_name) {
    try {
        const detail::JsonValue root = detail::JsonParser(json).parse();
        const auto& object = detail::as_object(root, "Qwen3 config root");
        Qwen3Config config;
        config.model_type = detail::as_string(required_field(object, "model_type"),
                                              "model_type");
        const auto& architecture_values = detail::as_array(
            required_field(object, "architectures"), "architectures");
        config.architectures.reserve(architecture_values.size());
        for (const detail::JsonValue& architecture : architecture_values) {
            config.architectures.push_back(detail::as_string(architecture, "architecture"));
        }

        config.hidden_size = read_size(object, "hidden_size");
        config.intermediate_size = read_size(object, "intermediate_size");
        config.num_hidden_layers = read_size(object, "num_hidden_layers");
        config.num_attention_heads = read_size(object, "num_attention_heads");
        config.num_key_value_heads = read_size(object, "num_key_value_heads");
        config.vocab_size = read_size(object, "vocab_size");
        config.max_position_embeddings = read_size(object, "max_position_embeddings");
        config.rms_norm_eps = detail::as_number(
            required_field(object, "rms_norm_eps"), "rms_norm_eps");
        config.rope_theta = detail::as_number(
            required_field(object, "rope_theta"), "rope_theta");
        config.hidden_act = detail::as_string(required_field(object, "hidden_act"),
                                              "hidden_act");
        config.tie_word_embeddings = detail::as_bool(
            required_field(object, "tie_word_embeddings"), "tie_word_embeddings");

        config.head_dim = read_size(object, "head_dim");
        config.attention_bias = detail::as_bool(
            required_field(object, "attention_bias"), "attention_bias");
        config.validate();
        return config;
    } catch (const Qwen3ConfigError& error) {
        throw Qwen3ConfigError(std::string(source_name) + ": " + error.what());
    } catch (const detail::JsonParseError& error) {
        throw Qwen3ConfigError(std::string(source_name) + ": " + error.what());
    }
}

void Qwen3Config::validate() const {
    if (model_type != "qwen3") {
        throw Qwen3ConfigError("unsupported model_type '" + model_type + "' (expected qwen3)");
    }
    bool supports_causal_lm = false;
    for (const auto& architecture : architectures) {
        if (architecture == "Qwen3ForCausalLM") {
            supports_causal_lm = true;
            break;
        }
    }
    if (!supports_causal_lm) {
        throw Qwen3ConfigError("architectures does not include Qwen3ForCausalLM");
    }
    if (hidden_size == 0 || intermediate_size == 0 || num_hidden_layers == 0 ||
        num_attention_heads == 0 || num_key_value_heads == 0 || head_dim == 0 ||
        vocab_size == 0 || max_position_embeddings == 0) {
        throw Qwen3ConfigError("Qwen3 dimension/count fields must be non-zero");
    }
    if (num_attention_heads % num_key_value_heads != 0) {
        throw Qwen3ConfigError("num_attention_heads must be divisible by num_key_value_heads");
    }
    if (!std::isfinite(rms_norm_eps) || rms_norm_eps <= 0.0) {
        throw Qwen3ConfigError("rms_norm_eps must be finite and greater than zero");
    }
    if (!std::isfinite(rope_theta) || rope_theta <= 0.0) {
        throw Qwen3ConfigError("rope_theta must be finite and greater than zero");
    }
    if (hidden_act != "silu") {
        throw Qwen3ConfigError("unsupported hidden_act '" + hidden_act + "' (expected silu)");
    }
    if (attention_bias) {
        throw Qwen3ConfigError("attention_bias=true is not supported by the initial Qwen3 profile");
    }
    (void)q_projection_size();
    (void)kv_projection_size();
}

std::size_t Qwen3Config::q_projection_size() const {
    checked_product(num_attention_heads, head_dim, "Q projection size");
    return num_attention_heads * head_dim;
}

std::size_t Qwen3Config::kv_projection_size() const {
    checked_product(num_key_value_heads, head_dim, "K/V projection size");
    return num_key_value_heads * head_dim;
}

}  // namespace jarvis::model
