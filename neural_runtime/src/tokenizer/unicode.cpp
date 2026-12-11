#include "jarvis/tokenizer/unicode.h"

#include "jarvis/tokenizer/tokenizer_error.h"

#include <algorithm>
#include <array>
#include <limits>
#include <string>
#include <utility>

namespace jarvis::tokenizer::unicode {
namespace {

#include "unicode_tables.inc"

bool in_ranges(const std::span<const unicode_data::UnicodeRange> ranges,
               const std::uint32_t code_point) noexcept {
    const auto found = std::lower_bound(
        ranges.begin(), ranges.end(), code_point,
        [](const unicode_data::UnicodeRange& range, const std::uint32_t value) {
            return range.last < value;
        });
    return found != ranges.end() && found->first <= code_point;
}

const unicode_data::Decomposition* find_decomposition(
    const std::uint32_t code_point) noexcept {
    const auto found = std::lower_bound(
        std::begin(unicode_data::kDecompositions),
        std::end(unicode_data::kDecompositions), code_point,
        [](const unicode_data::Decomposition& entry, const std::uint32_t value) {
            return entry.code_point < value;
        });
    return found != std::end(unicode_data::kDecompositions) &&
                   found->code_point == code_point
        ? found
        : nullptr;
}

void append_decomposed(const std::uint32_t code_point,
                       std::vector<std::uint32_t>& output,
                       const std::size_t depth = 0) {
    if (depth > 32) {
        throw TokenizerError("Unicode canonical decomposition exceeds the supported depth");
    }

    constexpr std::uint32_t s_base = 0xac00U;
    constexpr std::uint32_t l_base = 0x1100U;
    constexpr std::uint32_t v_base = 0x1161U;
    constexpr std::uint32_t t_base = 0x11a7U;
    constexpr std::uint32_t l_count = 19U;
    constexpr std::uint32_t v_count = 21U;
    constexpr std::uint32_t t_count = 28U;
    constexpr std::uint32_t n_count = v_count * t_count;
    constexpr std::uint32_t s_count = l_count * n_count;

    if (code_point >= s_base && code_point < s_base + s_count) {
        const std::uint32_t index = code_point - s_base;
        append_decomposed(l_base + index / n_count, output, depth + 1);
        append_decomposed(v_base + (index % n_count) / t_count, output, depth + 1);
        const std::uint32_t trailing = index % t_count;
        if (trailing != 0) {
            append_decomposed(t_base + trailing, output, depth + 1);
        }
        return;
    }

    if (const auto* entry = find_decomposition(code_point)) {
        for (std::size_t index = 0; index < entry->length; ++index) {
            append_decomposed(
                unicode_data::kDecompositionData[entry->offset + index],
                output, depth + 1);
        }
        return;
    }
    output.push_back(code_point);
}

std::uint32_t compose_pair(const std::uint32_t first,
                           const std::uint32_t second) noexcept {
    constexpr std::uint32_t s_base = 0xac00U;
    constexpr std::uint32_t l_base = 0x1100U;
    constexpr std::uint32_t v_base = 0x1161U;
    constexpr std::uint32_t t_base = 0x11a7U;
    constexpr std::uint32_t l_count = 19U;
    constexpr std::uint32_t v_count = 21U;
    constexpr std::uint32_t t_count = 28U;
    constexpr std::uint32_t n_count = v_count * t_count;
    constexpr std::uint32_t s_count = l_count * n_count;

    if (first >= l_base && first < l_base + l_count &&
        second >= v_base && second < v_base + v_count) {
        return s_base + (first - l_base) * n_count +
               (second - v_base) * t_count;
    }
    if (first >= s_base && first < s_base + s_count &&
        (first - s_base) % t_count == 0 &&
        second > t_base && second < t_base + t_count) {
        return first + (second - t_base);
    }

    const auto key = std::pair{first, second};
    const auto found = std::lower_bound(
        std::begin(unicode_data::kCompositions),
        std::end(unicode_data::kCompositions), key,
        [](const unicode_data::Composition& entry,
           const std::pair<std::uint32_t, std::uint32_t>& value) {
            return std::pair{entry.first, entry.second} < value;
        });
    if (found == std::end(unicode_data::kCompositions) ||
        found->first != first || found->second != second) {
        return 0;
    }
    return found->composite;
}

void append_code_point(std::string& output, const std::uint32_t code_point) {
    if (code_point <= 0x7fU) {
        output.push_back(static_cast<char>(code_point));
    } else if (code_point <= 0x7ffU) {
        output.push_back(static_cast<char>(0xc0U | (code_point >> 6U)));
        output.push_back(static_cast<char>(0x80U | (code_point & 0x3fU)));
    } else if (code_point <= 0xffffU) {
        output.push_back(static_cast<char>(0xe0U | (code_point >> 12U)));
        output.push_back(static_cast<char>(0x80U | ((code_point >> 6U) & 0x3fU)));
        output.push_back(static_cast<char>(0x80U | (code_point & 0x3fU)));
    } else if (code_point <= 0x10ffffU) {
        output.push_back(static_cast<char>(0xf0U | (code_point >> 18U)));
        output.push_back(static_cast<char>(0x80U | ((code_point >> 12U) & 0x3fU)));
        output.push_back(static_cast<char>(0x80U | ((code_point >> 6U) & 0x3fU)));
        output.push_back(static_cast<char>(0x80U | (code_point & 0x3fU)));
    } else {
        throw TokenizerError("Unicode code point is outside the valid scalar range");
    }
}

bool is_continuation(const std::uint8_t byte) noexcept {
    return (byte & 0xc0U) == 0x80U;
}

}  // namespace

std::string_view database_version() noexcept {
    return unicode_data::kUnicodeVersion;
}

bool is_valid_utf8(const std::string_view text) noexcept {
    const auto* bytes = reinterpret_cast<const std::uint8_t*>(text.data());
    std::size_t index = 0;
    while (index < text.size()) {
        const std::uint8_t first = bytes[index];
        if (first <= 0x7fU) {
            ++index;
            continue;
        }

        std::size_t length = 0;
        if (first >= 0xc2U && first <= 0xdfU) {
            length = 2;
        } else if (first >= 0xe0U && first <= 0xefU) {
            length = 3;
        } else if (first >= 0xf0U && first <= 0xf4U) {
            length = 4;
        } else {
            return false;
        }
        if (length > text.size() - index) {
            return false;
        }
        for (std::size_t offset = 1; offset < length; ++offset) {
            if (!is_continuation(bytes[index + offset])) {
                return false;
            }
        }
        const std::uint8_t second = bytes[index + 1];
        if ((first == 0xe0U && second < 0xa0U) ||
            (first == 0xedU && second >= 0xa0U) ||
            (first == 0xf0U && second < 0x90U) ||
            (first == 0xf4U && second >= 0x90U)) {
            return false;
        }
        index += length;
    }
    return true;
}

std::vector<std::uint32_t> decode_utf8(const std::string_view text) {
    if (!is_valid_utf8(text)) {
        throw TokenizerError("input text is not valid UTF-8",
                             TokenizerErrorCode::invalid_utf8);
    }
    std::vector<std::uint32_t> result;
    result.reserve(text.size());
    const auto* bytes = reinterpret_cast<const std::uint8_t*>(text.data());
    for (std::size_t index = 0; index < text.size();) {
        const std::uint8_t first = bytes[index];
        if (first <= 0x7fU) {
            result.push_back(first);
            ++index;
            continue;
        }
        std::size_t length = 0;
        std::uint32_t code_point = 0;
        if (first <= 0xdfU) {
            length = 2;
            code_point = first & 0x1fU;
        } else if (first <= 0xefU) {
            length = 3;
            code_point = first & 0x0fU;
        } else {
            length = 4;
            code_point = first & 0x07U;
        }
        for (std::size_t offset = 1; offset < length; ++offset) {
            code_point = (code_point << 6U) | (bytes[index + offset] & 0x3fU);
        }
        result.push_back(code_point);
        index += length;
    }
    return result;
}

std::string encode_utf8(const std::span<const std::uint32_t> code_points) {
    std::string result;
    result.reserve(code_points.size());
    for (const std::uint32_t code_point : code_points) {
        if (code_point >= 0xd800U && code_point <= 0xdfffU) {
            throw TokenizerError("UTF-8 cannot encode a surrogate code point");
        }
        append_code_point(result, code_point);
    }
    return result;
}

std::string normalize_nfc(const std::string_view text) {
    const std::vector<std::uint32_t> input = decode_utf8(text);
    std::vector<std::uint32_t> decomposed;
    decomposed.reserve(input.size());
    for (const std::uint32_t code_point : input) {
        append_decomposed(code_point, decomposed);
    }

    std::size_t segment_start = 0;
    while (segment_start < decomposed.size()) {
        const std::size_t marks_start = combining_class(decomposed[segment_start]) == 0
            ? segment_start + 1
            : segment_start;
        std::size_t segment_end = marks_start;
        while (segment_end < decomposed.size() &&
               combining_class(decomposed[segment_end]) != 0) {
            ++segment_end;
        }
        std::stable_sort(
            decomposed.begin() + static_cast<std::ptrdiff_t>(marks_start),
            decomposed.begin() + static_cast<std::ptrdiff_t>(segment_end),
            [](const std::uint32_t lhs, const std::uint32_t rhs) {
                return combining_class(lhs) < combining_class(rhs);
            });
        segment_start = segment_end;
    }

    std::vector<std::uint32_t> composed;
    composed.reserve(decomposed.size());
    std::size_t starter_index = std::numeric_limits<std::size_t>::max();
    std::uint8_t last_class = 0;
    for (const std::uint32_t code_point : decomposed) {
        const std::uint8_t current_class = combining_class(code_point);
        if (starter_index != std::numeric_limits<std::size_t>::max()) {
            const std::uint32_t composite = compose_pair(
                composed[starter_index], code_point);
            if (composite != 0 && (last_class < current_class || last_class == 0)) {
                composed[starter_index] = composite;
                continue;
            }
        }
        composed.push_back(code_point);
        if (current_class == 0) {
            starter_index = composed.size() - 1;
            last_class = 0;
        } else {
            last_class = current_class;
        }
    }
    return encode_utf8(composed);
}

std::string decode_utf8_with_replacement(const std::span<const std::uint8_t> bytes) {
    std::string result;
    result.reserve(bytes.size());
    std::size_t index = 0;
    while (index < bytes.size()) {
        const std::uint8_t first = bytes[index];
        if (first <= 0x7fU) {
            result.push_back(static_cast<char>(first));
            ++index;
            continue;
        }

        std::size_t expected = 0;
        std::uint32_t code_point = 0;
        if (first >= 0xc2U && first <= 0xdfU) {
            expected = 2;
            code_point = first & 0x1fU;
        } else if (first >= 0xe0U && first <= 0xefU) {
            expected = 3;
            code_point = first & 0x0fU;
        } else if (first >= 0xf0U && first <= 0xf4U) {
            expected = 4;
            code_point = first & 0x07U;
        } else {
            append_code_point(result, 0xfffdU);
            ++index;
            continue;
        }

        std::size_t consumed = 1;
        bool invalid = false;
        while (consumed < expected && index + consumed < bytes.size()) {
            const std::uint8_t next = bytes[index + consumed];
            if (!is_continuation(next)) {
                invalid = true;
                break;
            }
            if (consumed == 1 &&
                ((first == 0xe0U && next < 0xa0U) ||
                 (first == 0xedU && next >= 0xa0U) ||
                 (first == 0xf0U && next < 0x90U) ||
                 (first == 0xf4U && next >= 0x90U))) {
                invalid = true;
                break;
            }
            code_point = (code_point << 6U) | (next & 0x3fU);
            ++consumed;
        }
        if (consumed < expected && !invalid) {
            append_code_point(result, 0xfffdU);
            index += consumed;
            continue;
        }
        if (invalid) {
            append_code_point(result, 0xfffdU);
            index += consumed;
            continue;
        }
        append_code_point(result, code_point);
        index += expected;
    }
    return result;
}

bool is_letter(const std::uint32_t code_point) noexcept {
    return in_ranges(unicode_data::kLetterRanges, code_point);
}

bool is_number(const std::uint32_t code_point) noexcept {
    return in_ranges(unicode_data::kNumberRanges, code_point);
}

bool is_mark(const std::uint32_t code_point) noexcept {
    return in_ranges(unicode_data::kMarkRanges, code_point);
}

bool is_whitespace(const std::uint32_t code_point) noexcept {
    return (code_point >= 0x0009U && code_point <= 0x000dU) ||
           code_point == 0x0020U || code_point == 0x0085U || code_point == 0x00a0U ||
           code_point == 0x1680U || (code_point >= 0x2000U && code_point <= 0x200aU) ||
           code_point == 0x2028U || code_point == 0x2029U || code_point == 0x202fU ||
           code_point == 0x205fU || code_point == 0x3000U;
}

bool is_word_character(const std::uint32_t code_point) noexcept {
    return is_letter(code_point) || is_mark(code_point) || is_number(code_point) ||
           code_point == 0x200cU || code_point == 0x200dU ||
           in_ranges(unicode_data::kConnectorPunctuationRanges, code_point);
}

std::uint8_t combining_class(const std::uint32_t code_point) noexcept {
    const auto found = std::lower_bound(
        std::begin(unicode_data::kCombiningClasses),
        std::end(unicode_data::kCombiningClasses), code_point,
        [](const unicode_data::CombiningClass& entry, const std::uint32_t value) {
            return entry.code_point < value;
        });
    return found != std::end(unicode_data::kCombiningClasses) &&
                   found->code_point == code_point
        ? found->value
        : 0;
}

bool case_insensitive_ascii_equal(const std::uint32_t code_point,
                                  const char ascii_lower) noexcept {
    if (code_point <= 0x7fU) {
        const char value = static_cast<char>(code_point);
        return value == ascii_lower ||
               (value >= 'A' && value <= 'Z' && value - 'A' + 'a' == ascii_lower);
    }
    const auto found = std::lower_bound(
        std::begin(unicode_data::kAsciiCaseFolds),
        std::end(unicode_data::kAsciiCaseFolds), code_point,
        [](const unicode_data::CaseFold& entry, const std::uint32_t value) {
            return entry.code_point < value;
        });
    return found != std::end(unicode_data::kAsciiCaseFolds) &&
           found->code_point == code_point && found->ascii_lower == ascii_lower;
}

}  // namespace jarvis::tokenizer::unicode
