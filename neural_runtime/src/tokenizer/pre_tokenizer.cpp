#include "jarvis/tokenizer/pre_tokenizer.h"

#include "jarvis/tokenizer/tokenizer_error.h"
#include "jarvis/tokenizer/unicode.h"

#include <array>
#include <cstddef>
#include <cstdint>

namespace jarvis::tokenizer {
namespace {

bool is_line_break(const std::uint32_t code_point) noexcept {
    return code_point == '\r' || code_point == '\n';
}

bool is_punctuation(const std::uint32_t code_point) noexcept {
    return !unicode::is_whitespace(code_point) &&
           !unicode::is_letter(code_point) && !unicode::is_number(code_point);
}

bool matches_contraction(const std::span<const std::uint32_t> code_points,
                         const std::size_t start,
                         std::size_t& end) noexcept {
    if (code_points[start] != '\'') {
        return false;
    }
    struct Pattern final {
        std::array<char, 2> letters;
        std::size_t length;
    };
    constexpr std::array<Pattern, 7> patterns{{
        {{{'s', 0}}, 1}, {{{'t', 0}}, 1}, {{{'r', 'e'}}, 2},
        {{{'v', 'e'}}, 2}, {{{'m', 0}}, 1}, {{{'l', 'l'}}, 2}, {{{'d', 0}}, 1}}};
    for (const Pattern& pattern : patterns) {
        if (start + pattern.length >= code_points.size()) {
            continue;
        }
        bool equal = true;
        for (std::size_t index = 0; index < pattern.length; ++index) {
            if (!unicode::case_insensitive_ascii_equal(
                    code_points[start + index + 1], pattern.letters[index])) {
                equal = false;
                break;
            }
        }
        if (equal) {
            end = start + pattern.length + 1;
            return true;
        }
    }
    return false;
}

std::size_t match_at(const std::span<const std::uint32_t> code_points,
                     const std::size_t start) noexcept {
    const std::size_t count = code_points.size();
    std::size_t end = start;

    // (?i:'s|'t|'re|'ve|'m|'ll|'d)
    if (matches_contraction(code_points, start, end)) {
        return end;
    }

    // [^\r\n\p{L}\p{N}]?\p{L}+
    std::size_t first_letter = start;
    if (start + 1 < count && !is_line_break(code_points[start]) &&
        !unicode::is_letter(code_points[start]) &&
        !unicode::is_number(code_points[start]) &&
        unicode::is_letter(code_points[start + 1])) {
        first_letter = start + 1;
    }
    if (first_letter < count && unicode::is_letter(code_points[first_letter])) {
        end = first_letter + 1;
        while (end < count && unicode::is_letter(code_points[end])) {
            ++end;
        }
        return end;
    }

    // \p{N}
    if (unicode::is_number(code_points[start])) {
        return start + 1;
    }

    //  ?[^\s\p{L}\p{N}]+[\r\n]*
    std::size_t punctuation_start = start;
    if (code_points[punctuation_start] == ' ' && punctuation_start + 1 < count &&
        is_punctuation(code_points[punctuation_start + 1])) {
        ++punctuation_start;
    }
    if (punctuation_start < count && is_punctuation(code_points[punctuation_start])) {
        end = punctuation_start + 1;
        while (end < count && is_punctuation(code_points[end])) {
            ++end;
        }
        while (end < count && is_line_break(code_points[end])) {
            ++end;
        }
        return end;
    }

    if (!unicode::is_whitespace(code_points[start])) {
        return start;
    }

    // Greedy \s* followed by the latest available [\r\n]+ suffix.
    std::size_t whitespace_end = start;
    std::size_t last_line_break = count;
    while (whitespace_end < count && unicode::is_whitespace(code_points[whitespace_end])) {
        if (is_line_break(code_points[whitespace_end])) {
            last_line_break = whitespace_end;
        }
        ++whitespace_end;
    }
    if (last_line_break != count) {
        end = last_line_break + 1;
        while (end < count && is_line_break(code_points[end])) {
            ++end;
        }
        return end;
    }

    // \s+(?!\S): greedily leaves one whitespace before following nonspace.
    if (whitespace_end == count) {
        return whitespace_end;
    }
    if (whitespace_end - start >= 2) {
        return whitespace_end - 1;
    }

    // Final \s+ alternative.
    return whitespace_end;
}

}  // namespace

std::vector<std::string> qwen3_pre_tokenize(const std::string_view normalized_text) {
    const std::vector<std::uint32_t> code_points = unicode::decode_utf8(normalized_text);
    std::vector<std::size_t> byte_offsets;
    byte_offsets.reserve(code_points.size() + 1);
    std::size_t byte_offset = 0;
    const auto* bytes = reinterpret_cast<const std::uint8_t*>(normalized_text.data());
    for (std::size_t index = 0; index < code_points.size(); ++index) {
        byte_offsets.push_back(byte_offset);
        const std::uint8_t first = bytes[byte_offset];
        byte_offset += first <= 0x7fU ? 1U : first <= 0xdfU ? 2U : first <= 0xefU ? 3U : 4U;
    }
    byte_offsets.push_back(normalized_text.size());

    std::vector<std::string> result;
    std::size_t pending_start = 0;
    std::size_t search = 0;
    while (search < code_points.size()) {
        const std::size_t match_end = match_at(code_points, search);
        if (match_end == search) {
            ++search;
            continue;
        }
        if (pending_start < search) {
            const std::size_t begin_byte = byte_offsets[pending_start];
            const std::size_t end_byte = byte_offsets[search];
            result.emplace_back(normalized_text.substr(begin_byte, end_byte - begin_byte));
        }
        const std::size_t begin_byte = byte_offsets[search];
        const std::size_t end_byte = byte_offsets[match_end];
        result.emplace_back(normalized_text.substr(begin_byte, end_byte - begin_byte));
        search = match_end;
        pending_start = search;
    }
    if (pending_start < code_points.size()) {
        const std::size_t begin_byte = byte_offsets[pending_start];
        result.emplace_back(normalized_text.substr(begin_byte));
    }
    return result;
}

}  // namespace jarvis::tokenizer
