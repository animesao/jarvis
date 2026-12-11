#include "json_parser.h"

#include <charconv>
#include <cmath>
#include <system_error>
#include <utility>

namespace jarvis::model::detail {
namespace {

bool valid_utf8(const std::string& text) noexcept {
    const auto* bytes = reinterpret_cast<const unsigned char*>(text.data());
    const std::size_t size = text.size();
    std::size_t index = 0;
    while (index < size) {
        const unsigned char first = bytes[index];
        if (first <= 0x7fU) {
            ++index;
            continue;
        }
        std::size_t continuation_count = 0;
        if (first >= 0xc2U && first <= 0xdfU) {
            continuation_count = 1;
        } else if (first >= 0xe0U && first <= 0xefU) {
            continuation_count = 2;
        } else if (first >= 0xf0U && first <= 0xf4U) {
            continuation_count = 3;
        } else {
            return false;
        }
        if (continuation_count > size - index - 1) {
            return false;
        }
        const unsigned char second = bytes[index + 1];
        if ((second & 0xc0U) != 0x80U ||
            (first == 0xe0U && second < 0xa0U) ||
            (first == 0xedU && second >= 0xa0U) ||
            (first == 0xf0U && second < 0x90U) ||
            (first == 0xf4U && second >= 0x90U)) {
            return false;
        }
        for (std::size_t offset = 2; offset <= continuation_count; ++offset) {
            if ((bytes[index + offset] & 0xc0U) != 0x80U) {
                return false;
            }
        }
        index += continuation_count + 1;
    }
    return true;
}

void append_utf8(std::string& output, const std::uint32_t code_point) {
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

int hex_value(const char value) noexcept {
    if (value >= '0' && value <= '9') {
        return value - '0';
    }
    if (value >= 'a' && value <= 'f') {
        return value - 'a' + 10;
    }
    if (value >= 'A' && value <= 'F') {
        return value - 'A' + 10;
    }
    return -1;
}

}  // namespace

JsonParser::JsonParser(const std::string_view source) noexcept : source_(source) {}

JsonValue JsonParser::parse() {
    skip_whitespace();
    JsonValue root = parse_value(0);
    skip_whitespace();
    if (position_ != source_.size()) {
        fail("trailing bytes after JSON value");
    }
    return root;
}

[[noreturn]] void JsonParser::fail(const char* message) const {
    throw JsonParseError(std::string(message) + " at JSON byte " +
                           std::to_string(position_));
}

void JsonParser::skip_whitespace() noexcept {
    while (position_ < source_.size()) {
        const char value = source_[position_];
        if (value != ' ' && value != '\t' && value != '\r' && value != '\n') {
            break;
        }
        ++position_;
    }
}

bool JsonParser::consume(const char expected) noexcept {
    if (position_ < source_.size() && source_[position_] == expected) {
        ++position_;
        return true;
    }
    return false;
}

void JsonParser::expect(const char expected) {
    if (!consume(expected)) {
        fail("unexpected JSON character");
    }
}

std::uint32_t JsonParser::parse_hex_quad() {
    if (source_.size() - position_ < 4) {
        fail("truncated Unicode escape");
    }
    std::uint32_t result = 0;
    for (int count = 0; count < 4; ++count) {
        const int digit = hex_value(source_[position_++]);
        if (digit < 0) {
            fail("invalid Unicode escape");
        }
        result = (result << 4U) | static_cast<std::uint32_t>(digit);
    }
    return result;
}

std::string JsonParser::parse_string() {
    expect('"');
    std::string result;
    while (position_ < source_.size()) {
        const unsigned char value = static_cast<unsigned char>(source_[position_++]);
        if (value == static_cast<unsigned char>('"')) {
            if (!valid_utf8(result)) {
                fail("JSON string is not valid UTF-8");
            }
            return result;
        }
        if (value < 0x20U) {
            fail("unescaped control character in JSON string");
        }
        if (value != static_cast<unsigned char>('\\')) {
            result.push_back(static_cast<char>(value));
            continue;
        }
        if (position_ >= source_.size()) {
            fail("truncated JSON escape");
        }
        const char escape = source_[position_++];
        switch (escape) {
            case '"': result.push_back('"'); break;
            case '\\': result.push_back('\\'); break;
            case '/': result.push_back('/'); break;
            case 'b': result.push_back('\b'); break;
            case 'f': result.push_back('\f'); break;
            case 'n': result.push_back('\n'); break;
            case 'r': result.push_back('\r'); break;
            case 't': result.push_back('\t'); break;
            case 'u': {
                std::uint32_t code_point = parse_hex_quad();
                if (code_point >= 0xd800U && code_point <= 0xdbffU) {
                    if (source_.size() - position_ < 6 ||
                        source_[position_] != '\\' || source_[position_ + 1] != 'u') {
                        fail("high surrogate without a low surrogate");
                    }
                    position_ += 2;
                    const std::uint32_t low = parse_hex_quad();
                    if (low < 0xdc00U || low > 0xdfffU) {
                        fail("invalid low surrogate");
                    }
                    code_point = 0x10000U +
                                 ((code_point - 0xd800U) << 10U) +
                                 (low - 0xdc00U);
                } else if (code_point >= 0xdc00U && code_point <= 0xdfffU) {
                    fail("unexpected low surrogate");
                }
                append_utf8(result, code_point);
                break;
            }
            default:
                fail("invalid JSON escape");
        }
    }
    fail("unterminated JSON string");
}

JsonValue JsonParser::parse_number() {
    const std::size_t start = position_;
    const bool negative = consume('-');
    if (position_ >= source_.size()) {
        fail("truncated JSON number");
    }

    if (source_[position_] == '0') {
        ++position_;
        if (position_ < source_.size() && source_[position_] >= '0' &&
            source_[position_] <= '9') {
            fail("leading zero in JSON number");
        }
    } else if (source_[position_] >= '1' && source_[position_] <= '9') {
        while (position_ < source_.size() && source_[position_] >= '0' &&
               source_[position_] <= '9') {
            ++position_;
        }
    } else {
        fail("invalid JSON number");
    }

    bool floating_point = false;
    if (consume('.')) {
        floating_point = true;
        const std::size_t fraction_start = position_;
        while (position_ < source_.size() && source_[position_] >= '0' &&
               source_[position_] <= '9') {
            ++position_;
        }
        if (position_ == fraction_start) {
            fail("JSON fraction has no digits");
        }
    }
    if (position_ < source_.size() &&
        (source_[position_] == 'e' || source_[position_] == 'E')) {
        floating_point = true;
        ++position_;
        if (position_ < source_.size() &&
            (source_[position_] == '+' || source_[position_] == '-')) {
            ++position_;
        }
        const std::size_t exponent_start = position_;
        while (position_ < source_.size() && source_[position_] >= '0' &&
               source_[position_] <= '9') {
            ++position_;
        }
        if (position_ == exponent_start) {
            fail("JSON exponent has no digits");
        }
    }

    const char* first = source_.data() + start;
    const char* last = source_.data() + position_;
    if (!negative && !floating_point) {
        std::uint64_t value = 0;
        const auto conversion = std::from_chars(first, last, value);
        if (conversion.ec != std::errc{} || conversion.ptr != last) {
            fail("JSON integer is outside the uint64 range");
        }
        return JsonValue{value};
    }

    double value = 0.0;
    const auto conversion = std::from_chars(first, last, value, std::chars_format::general);
    if (conversion.ec != std::errc{} || conversion.ptr != last || !std::isfinite(value)) {
        fail("JSON number is outside the finite double range");
    }
    return JsonValue{value};
}

bool JsonParser::consume_literal(const std::string_view literal) noexcept {
    if (source_.substr(position_, literal.size()) != literal) {
        return false;
    }
    position_ += literal.size();
    return true;
}

JsonValue JsonParser::parse_object(const std::size_t depth) {
    expect('{');
    JsonValue::Object object;
    skip_whitespace();
    if (consume('}')) {
        return JsonValue{std::move(object)};
    }
    for (;;) {
        skip_whitespace();
        if (position_ >= source_.size() || source_[position_] != '"') {
            fail("expected object key");
        }
        std::string key = parse_string();
        skip_whitespace();
        expect(':');
        skip_whitespace();
        JsonValue value = parse_value(depth);
        if (!object.emplace(std::move(key), std::move(value)).second) {
            fail("duplicate JSON object key");
        }
        skip_whitespace();
        if (consume('}')) {
            break;
        }
        expect(',');
    }
    return JsonValue{std::move(object)};
}

JsonValue JsonParser::parse_array(const std::size_t depth) {
    expect('[');
    JsonValue::Array array;
    skip_whitespace();
    if (consume(']')) {
        return JsonValue{std::move(array)};
    }
    for (;;) {
        skip_whitespace();
        array.push_back(parse_value(depth));
        skip_whitespace();
        if (consume(']')) {
            break;
        }
        expect(',');
    }
    return JsonValue{std::move(array)};
}

JsonValue JsonParser::parse_value(const std::size_t depth) {
    if (depth > 64) {
        fail("JSON nesting exceeds the supported limit");
    }
    skip_whitespace();
    if (position_ >= source_.size()) {
        fail("unexpected end of JSON header");
    }
    switch (source_[position_]) {
        case '{':
            return parse_object(depth + 1);
        case '[':
            return parse_array(depth + 1);
        case '"':
            return JsonValue{parse_string()};
        case 't':
            if (consume_literal("true")) return JsonValue{true};
            break;
        case 'f':
            if (consume_literal("false")) return JsonValue{false};
            break;
        case 'n':
            if (consume_literal("null")) return JsonValue{nullptr};
            break;
        default:
            if (source_[position_] == '-' ||
                (source_[position_] >= '0' && source_[position_] <= '9')) {
                return parse_number();
            }
            break;
    }
    fail("invalid JSON value");
}

const JsonValue::Object& as_object(const JsonValue& value, const char* context) {
    const auto* object = std::get_if<JsonValue::Object>(&value.value);
    if (object == nullptr) {
        throw JsonParseError(std::string(context) + " must be a JSON object");
    }
    return *object;
}

const JsonValue::Array& as_array(const JsonValue& value, const char* context) {
    const auto* array = std::get_if<JsonValue::Array>(&value.value);
    if (array == nullptr) {
        throw JsonParseError(std::string(context) + " must be a JSON array");
    }
    return *array;
}

const std::string& as_string(const JsonValue& value, const char* context) {
    const auto* string = std::get_if<std::string>(&value.value);
    if (string == nullptr) {
        throw JsonParseError(std::string(context) + " must be a string");
    }
    return *string;
}

std::uint64_t as_u64(const JsonValue& value, const char* context) {
    const auto* number = std::get_if<std::uint64_t>(&value.value);
    if (number == nullptr) {
        throw JsonParseError(std::string(context) + " must be an unsigned integer");
    }
    return *number;
}

double as_number(const JsonValue& value, const char* context) {
    if (const auto* integer = std::get_if<std::uint64_t>(&value.value)) {
        return static_cast<double>(*integer);
    }
    if (const auto* number = std::get_if<double>(&value.value)) {
        return *number;
    }
    throw JsonParseError(std::string(context) + " must be a JSON number");
}

bool as_bool(const JsonValue& value, const char* context) {
    const auto* boolean = std::get_if<bool>(&value.value);
    if (boolean == nullptr) {
        throw JsonParseError(std::string(context) + " must be a boolean");
    }
    return *boolean;
}

}  // namespace jarvis::model::detail
