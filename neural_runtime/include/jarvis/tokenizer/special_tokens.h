#pragma once

#include "jarvis/api/export.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace jarvis::tokenizer {

struct AddedToken final {
    std::uint32_t id{0};
    std::string content;
    bool single_word{false};
    bool lstrip{false};
    bool rstrip{false};
    bool normalized{false};
    bool special{false};
};

struct AddedTokenMatch final {
    std::size_t begin{0};
    std::size_t end{0};
    const AddedToken* token{nullptr};
};

class JARVIS_NATIVE_API SpecialTokens final {
public:
    explicit SpecialTokens(std::vector<AddedToken> tokens);

    [[nodiscard]] std::optional<AddedTokenMatch> find_next(
        std::string_view text,
        std::size_t from_byte,
        bool normalized) const;
    [[nodiscard]] bool is_special(std::uint32_t token_id) const noexcept;
    [[nodiscard]] const AddedToken* find_by_id(std::uint32_t token_id) const noexcept;
    [[nodiscard]] const std::vector<AddedToken>& entries() const noexcept;

private:
    struct TrieEdge final {
        unsigned char byte{0};
        std::uint32_t child{0};
    };
    struct TrieNode final {
        std::vector<TrieEdge> children;
        std::int64_t terminal{-1};
    };

    [[nodiscard]] bool has_word_boundaries(
        std::string_view text,
        std::size_t begin,
        std::size_t end) const;

    std::vector<AddedToken> tokens_;
    std::vector<std::string> match_contents_;
    std::vector<TrieNode> trie_;
};

}  // namespace jarvis::tokenizer
