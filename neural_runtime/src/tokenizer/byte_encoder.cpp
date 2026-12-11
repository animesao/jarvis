#include "jarvis/tokenizer/byte_encoder.h"

#include "jarvis/tokenizer/tokenizer_error.h"
#include "jarvis/tokenizer/unicode.h"

#include <array>
#include <cstddef>

namespace jarvis::tokenizer {
namespace {

struct ByteMaps final {
    std::array<std::uint32_t, 256> encoded{};
    std::array<std::int16_t, 0x110000> decoded{};

    ByteMaps() {
        decoded.fill(-1);
        std::array<bool, 256> included{};
        std::uint32_t extra = 0;
        const auto append = [this, &included, &extra](const std::uint32_t byte) {
            included[byte] = true;
            encoded[byte] = byte;
            decoded[byte] = static_cast<std::int16_t>(byte);
            (void)extra;
        };
        for (std::uint32_t byte = 0x21U; byte <= 0x7eU; ++byte) {
            append(byte);
        }
        for (std::uint32_t byte = 0xa1U; byte <= 0xacU; ++byte) {
            append(byte);
        }
        for (std::uint32_t byte = 0xaeU; byte <= 0xffU; ++byte) {
            append(byte);
        }
        for (std::uint32_t byte = 0; byte < 256U; ++byte) {
            if (included[byte]) {
                continue;
            }
            const std::uint32_t code_point = 0x100U + extra;
            encoded[byte] = code_point;
            decoded[code_point] = static_cast<std::int16_t>(byte);
            ++extra;
        }
    }
};

const ByteMaps& maps() {
    static const ByteMaps instance;
    return instance;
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
    } else {
        output.push_back(static_cast<char>(0xf0U | (code_point >> 18U)));
        output.push_back(static_cast<char>(0x80U | ((code_point >> 12U) & 0x3fU)));
        output.push_back(static_cast<char>(0x80U | ((code_point >> 6U) & 0x3fU)));
        output.push_back(static_cast<char>(0x80U | (code_point & 0x3fU)));
    }
}

}  // namespace

std::uint32_t ByteEncoder::code_point_for_byte(const std::uint8_t byte) noexcept {
    return maps().encoded[byte];
}

std::optional<std::uint8_t> ByteEncoder::byte_for_code_point(
    const std::uint32_t code_point) noexcept {
    if (code_point >= maps().decoded.size() || maps().decoded[code_point] < 0) {
        return std::nullopt;
    }
    return static_cast<std::uint8_t>(maps().decoded[code_point]);
}

std::string ByteEncoder::encode(const std::string_view raw_bytes) {
    std::string result;
    result.reserve(raw_bytes.size() * 2U);
    for (const unsigned char byte : raw_bytes) {
        append_code_point(result, code_point_for_byte(byte));
    }
    return result;
}

std::vector<std::uint8_t> ByteEncoder::decode(const std::string_view encoded) {
    const std::vector<std::uint32_t> code_points = unicode::decode_utf8(encoded);
    std::vector<std::uint8_t> result;
    result.reserve(code_points.size());
    for (const std::uint32_t code_point : code_points) {
        const auto byte = byte_for_code_point(code_point);
        if (!byte) {
            throw TokenizerError("byte-level token contains a code point outside its alphabet");
        }
        result.push_back(*byte);
    }
    return result;
}

}  // namespace jarvis::tokenizer
