#pragma once

#include "jarvis/api/export.h"

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace jarvis::tokenizer {

class JARVIS_NATIVE_API ByteEncoder final {
public:
    [[nodiscard]] static std::uint32_t code_point_for_byte(std::uint8_t byte) noexcept;
    [[nodiscard]] static std::optional<std::uint8_t> byte_for_code_point(
        std::uint32_t code_point) noexcept;
    [[nodiscard]] static std::string encode(std::string_view raw_bytes);
    [[nodiscard]] static std::vector<std::uint8_t> decode(std::string_view encoded);
};

}  // namespace jarvis::tokenizer
