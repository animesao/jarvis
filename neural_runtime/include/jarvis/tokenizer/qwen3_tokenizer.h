#pragma once

#include "jarvis/api/export.h"
#include "jarvis/tokenizer/bpe.h"
#include "jarvis/tokenizer/special_tokens.h"
#include "jarvis/tokenizer/tokenizer_config.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace jarvis::tokenizer {

// Native, dependency-free implementation of the pinned Qwen3-0.6B tokenizer.
// Loading is deliberately revision-pinned: all four files are size- and
// SHA-256-checked before their structures are used.
class JARVIS_NATIVE_API Qwen3Tokenizer final {
public:
    [[nodiscard]] static Qwen3Tokenizer load(
        const std::filesystem::path& asset_directory);
    [[nodiscard]] static std::string_view pinned_revision() noexcept;

    // No BOS/EOS token is automatically appended for the pinned Qwen3 profile.
    [[nodiscard]] std::vector<std::uint32_t> encode(std::string_view text) const;
    [[nodiscard]] std::string decode(
        std::span<const std::uint32_t> token_ids,
        bool skip_special_tokens = false) const;

    [[nodiscard]] std::optional<std::uint32_t> id_for_token(
        std::string_view token) const;
    [[nodiscard]] std::string_view token_for_id(std::uint32_t token_id) const;
    [[nodiscard]] std::size_t base_vocab_size() const noexcept;
    [[nodiscard]] std::size_t vocab_size() const noexcept;
    [[nodiscard]] const TokenizerConfig& config() const noexcept;
    [[nodiscard]] const SpecialTokens& added_tokens() const noexcept;

private:
    Qwen3Tokenizer(TokenizerConfig config,
                   std::vector<std::string> id_to_token,
                   std::unordered_map<std::string, std::uint32_t> token_to_id,
                   std::array<std::uint32_t, 256> byte_token_ids,
                   Bpe bpe,
                   SpecialTokens added_tokens);

    void encode_normalized_segment(std::string_view text,
                                   std::vector<std::uint32_t>& output) const;
    void encode_ordinary(std::string_view normalized_text,
                         std::vector<std::uint32_t>& output) const;

    TokenizerConfig config_;
    std::vector<std::string> id_to_token_;
    std::unordered_map<std::string, std::uint32_t> token_to_id_;
    std::array<std::uint32_t, 256> byte_token_ids_{};
    Bpe bpe_;
    SpecialTokens added_tokens_;
};

}  // namespace jarvis::tokenizer
