#pragma once

#include "jarvis/api/export.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace jarvis::tokenizer {

struct BpeMergeSpec final {
    std::string_view left;
    std::string_view right;
};

class JARVIS_NATIVE_API Bpe final {
public:
    using TokenLookup = std::function<std::optional<std::uint32_t>(std::string_view)>;

    [[nodiscard]] static Bpe compile(
        std::span<const BpeMergeSpec> merges,
        std::span<const std::string> id_to_token,
        const TokenLookup& token_lookup);

    [[nodiscard]] std::vector<std::uint32_t> apply(
        std::span<const std::uint32_t> initial_tokens) const;
    [[nodiscard]] std::size_t merge_count() const noexcept;

private:
    struct Rule final {
        std::uint32_t rank{0};
        std::uint32_t output_token{0};
    };

    std::unordered_map<std::uint64_t, Rule> rules_;
};

}  // namespace jarvis::tokenizer
