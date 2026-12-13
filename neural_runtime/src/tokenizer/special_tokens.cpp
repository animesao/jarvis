#include "jarvis/tokenizer/special_tokens.h"

#include "jarvis/tokenizer/tokenizer_error.h"
#include "jarvis/tokenizer/unicode.h"

#include <algorithm>
#include <limits>
#include <unordered_set>
#include <utility>

namespace jarvis::tokenizer {
namespace {

bool is_continuation(const unsigned char byte) noexcept {
    return (byte & 0xc0U) == 0x80U;
}

std::pair<std::size_t, std::uint32_t> previous_code_point(
    const std::string_view text, const std::size_t position) {
    if (position == 0 || position > text.size()) {
        throw TokenizerError("invalid UTF-8 boundary while matching an added token");
    }
    std::size_t start = position - 1;
    while (start > 0 && is_continuation(static_cast<unsigned char>(text[start]))) {
        --start;
    }
    const std::vector<std::uint32_t> decoded =
        unicode::decode_utf8(text.substr(start, position - start));
    if (decoded.size() != 1) {
        throw TokenizerError("invalid UTF-8 boundary while matching an added token");
    }
    return {start, decoded.front()};
}

std::pair<std::size_t, std::uint32_t> next_code_point(
    const std::string_view text, const std::size_t position) {
    if (position >= text.size()) {
        throw TokenizerError("invalid UTF-8 boundary while matching an added token");
    }
    const unsigned char first = static_cast<unsigned char>(text[position]);
    const std::size_t length = first <= 0x7fU ? 1U :
                               first <= 0xdfU ? 2U :
                               first <= 0xefU ? 3U : 4U;
    if (length > text.size() - position) {
        throw TokenizerError("invalid UTF-8 boundary while matching an added token");
    }
    const std::vector<std::uint32_t> decoded =
        unicode::decode_utf8(text.substr(position, length));
    if (decoded.size() != 1) {
        throw TokenizerError("invalid UTF-8 boundary while matching an added token");
    }
    return {position + length, decoded.front()};
}

bool is_word_character(const std::uint32_t code_point) noexcept {
    return unicode::is_letter(code_point) || unicode::is_number(code_point);
}

}  // namespace

SpecialTokens::SpecialTokens(std::vector<AddedToken> tokens)
    : tokens_(std::move(tokens)), trie_(1) {
    if (tokens_.size() > 1024U) {
        throw TokenizerError("added-token count exceeds the supported limit",
                             TokenizerErrorCode::size_limit);
    }
    std::unordered_set<std::uint32_t> ids;
    ids.reserve(tokens_.size());
    match_contents_.reserve(tokens_.size());
    for (std::size_t token_index = 0; token_index < tokens_.size(); ++token_index) {
        const AddedToken& token = tokens_[token_index];
        if (token.content.empty()) {
            throw TokenizerError("added token content must not be empty");
        }
        if (!unicode::is_valid_utf8(token.content)) {
            throw TokenizerError("added token spelling is not valid UTF-8",
                                 TokenizerErrorCode::invalid_utf8);
        }
        if (!ids.insert(token.id).second) {
            throw TokenizerError("added-token configuration contains duplicate token IDs");
        }
        if (token_index > static_cast<std::size_t>(std::numeric_limits<std::int64_t>::max())) {
            throw TokenizerError("added-token count exceeds the supported limit",
                                 TokenizerErrorCode::size_limit);
        }

        match_contents_.push_back(
            token.normalized ? unicode::normalize_nfc(token.content) : token.content);
        const std::string& spelling = match_contents_.back();
        std::size_t node_index = 0;
        for (const unsigned char byte : spelling) {
            TrieNode& node = trie_[node_index];
            const auto edge = std::find_if(
                node.children.begin(), node.children.end(),
                [byte](const TrieEdge& value) { return value.byte == byte; });
            if (edge != node.children.end()) {
                node_index = static_cast<std::size_t>(edge->child - 1U);
                continue;
            }
            if (trie_.size() >= std::numeric_limits<std::uint32_t>::max()) {
                throw TokenizerError("added-token trie exceeds uint32 capacity",
                                     TokenizerErrorCode::size_limit);
            }
            const std::uint32_t child = static_cast<std::uint32_t>(trie_.size() + 1U);
            node.children.push_back(TrieEdge{byte, child});
            trie_.push_back(TrieNode{});
            node_index = static_cast<std::size_t>(child - 1U);
        }
        TrieNode& terminal = trie_[node_index];
        if (terminal.terminal >= 0) {
            throw TokenizerError("added-token configuration contains duplicate spellings");
        }
        terminal.terminal = static_cast<std::int64_t>(token_index);
    }
}

std::optional<AddedTokenMatch> SpecialTokens::find_next(
    const std::string_view text,
    const std::size_t from_byte,
    const bool normalized) const {
    if (!unicode::is_valid_utf8(text)) {
        throw TokenizerError("added-token matching input is not valid UTF-8",
                             TokenizerErrorCode::invalid_utf8);
    }
    if (from_byte > text.size()) {
        return std::nullopt;
    }

    for (std::size_t start = from_byte; start < text.size(); ++start) {
        std::size_t node_index = 0;
        std::size_t cursor = start;
        std::optional<AddedTokenMatch> best;
        while (cursor < text.size()) {
            const unsigned char byte = static_cast<unsigned char>(text[cursor]);
            const auto edge = std::find_if(
                trie_[node_index].children.begin(), trie_[node_index].children.end(),
                [byte](const TrieEdge& value) { return value.byte == byte; });
            if (edge == trie_[node_index].children.end()) {
                break;
            }
            node_index = static_cast<std::size_t>(edge->child - 1U);
            ++cursor;
            const std::int64_t terminal = trie_[node_index].terminal;
            if (terminal < 0) {
                continue;
            }
            const std::size_t token_index = static_cast<std::size_t>(terminal);
            const AddedToken& token = tokens_[token_index];
            if (token.normalized != normalized ||
                (token.single_word && !has_word_boundaries(text, start, cursor))) {
                continue;
            }

            std::size_t match_begin = start;
            if (token.lstrip) {
                while (match_begin > from_byte) {
                    const auto [previous_start, previous] =
                        previous_code_point(text, match_begin);
                    if (!unicode::is_whitespace(previous)) {
                        break;
                    }
                    match_begin = previous_start;
                }
            }
            std::size_t match_end = cursor;
            if (token.rstrip) {
                while (match_end < text.size()) {
                    const auto [next, following] = next_code_point(text, match_end);
                    if (!unicode::is_whitespace(following)) {
                        break;
                    }
                    match_end = next;
                }
            }
            best = AddedTokenMatch{match_begin, match_end, &token};
        }
        if (best) {
            return best;
        }
    }
    return std::nullopt;
}

bool SpecialTokens::has_word_boundaries(const std::string_view text,
                                        const std::size_t begin,
                                        const std::size_t end) const {
    if (begin > 0) {
        const auto [unused_start, previous] = previous_code_point(text, begin);
        (void)unused_start;
        if (is_word_character(previous)) {
            return false;
        }
    }
    if (end < text.size()) {
        const auto [unused_end, following] = next_code_point(text, end);
        (void)unused_end;
        if (is_word_character(following)) {
            return false;
        }
    }
    return true;
}

bool SpecialTokens::is_special(const std::uint32_t token_id) const noexcept {
    const AddedToken* token = find_by_id(token_id);
    return token != nullptr && token->special;
}

const AddedToken* SpecialTokens::find_by_id(const std::uint32_t token_id) const noexcept {
    for (const AddedToken& token : tokens_) {
        if (token.id == token_id) {
            return &token;
        }
    }
    return nullptr;
}

const std::vector<AddedToken>& SpecialTokens::entries() const noexcept {
    return tokens_;
}

}  // namespace jarvis::tokenizer
