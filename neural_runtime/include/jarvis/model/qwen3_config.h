#pragma once

#include "jarvis/api/export.h"

#include <cstddef>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace jarvis::model {

class JARVIS_NATIVE_API Qwen3ConfigError final : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

// Architecture fields read from the model's own config.json. No Qwen3 layer
// dimensions are selected from compile-time constants.
struct JARVIS_NATIVE_API Qwen3Config final {
    std::string model_type;
    std::vector<std::string> architectures;
    std::size_t hidden_size{0};
    std::size_t intermediate_size{0};
    std::size_t num_hidden_layers{0};
    std::size_t num_attention_heads{0};
    std::size_t num_key_value_heads{0};
    std::size_t head_dim{0};
    std::size_t vocab_size{0};
    double rms_norm_eps{0.0};
    double rope_theta{0.0};
    double partial_rotary_factor{1.0};
    double attention_dropout{0.0};
    std::size_t max_position_embeddings{0};
    std::string hidden_act;
    bool tie_word_embeddings{false};
    bool attention_bias{false};
    bool use_sliding_window{false};
    // Stage G supports only the default, unscaled RoPE profile.
    std::string rope_scaling_type{"default"};

    [[nodiscard]] static Qwen3Config from_file(const std::filesystem::path& path);
    [[nodiscard]] static Qwen3Config parse(
        std::string_view json, std::string_view source_name = "<memory>");

    void validate() const;
    [[nodiscard]] std::size_t q_projection_size() const;
    [[nodiscard]] std::size_t kv_projection_size() const;
};

}  // namespace jarvis::model
