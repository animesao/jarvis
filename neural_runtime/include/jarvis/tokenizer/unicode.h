#pragma once

#include "jarvis/api/export.h"

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace jarvis::tokenizer::unicode {

[[nodiscard]] JARVIS_NATIVE_API std::string_view database_version() noexcept;
[[nodiscard]] JARVIS_NATIVE_API bool is_valid_utf8(std::string_view text) noexcept;
[[nodiscard]] JARVIS_NATIVE_API std::vector<std::uint32_t> decode_utf8(
    std::string_view text);
[[nodiscard]] JARVIS_NATIVE_API std::string encode_utf8(
    std::span<const std::uint32_t> code_points);
[[nodiscard]] JARVIS_NATIVE_API std::string normalize_nfc(std::string_view text);
[[nodiscard]] JARVIS_NATIVE_API std::string decode_utf8_with_replacement(
    std::span<const std::uint8_t> bytes);

[[nodiscard]] JARVIS_NATIVE_API bool is_letter(std::uint32_t code_point) noexcept;
[[nodiscard]] JARVIS_NATIVE_API bool is_number(std::uint32_t code_point) noexcept;
[[nodiscard]] JARVIS_NATIVE_API bool is_mark(std::uint32_t code_point) noexcept;
[[nodiscard]] JARVIS_NATIVE_API bool is_whitespace(std::uint32_t code_point) noexcept;
[[nodiscard]] JARVIS_NATIVE_API bool is_word_character(std::uint32_t code_point) noexcept;
[[nodiscard]] JARVIS_NATIVE_API std::uint8_t combining_class(
    std::uint32_t code_point) noexcept;
[[nodiscard]] JARVIS_NATIVE_API bool case_insensitive_ascii_equal(
    std::uint32_t code_point, char ascii_lower) noexcept;

}  // namespace jarvis::tokenizer::unicode
