#pragma once

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <variant>
#include <vector>

namespace jarvis::model::detail {

class JsonParseError final : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

struct JsonValue final {
    using Array = std::vector<JsonValue>;
    using Object = std::unordered_map<std::string, JsonValue>;
    using Value = std::variant<std::nullptr_t, bool, std::uint64_t, double,
                               std::string, Array, Object>;

    Value value{nullptr};
};

class JsonParser final {
public:
    explicit JsonParser(std::string_view source) noexcept;
    [[nodiscard]] JsonValue parse();

private:
    [[noreturn]] void fail(const char* message) const;
    void skip_whitespace() noexcept;
    [[nodiscard]] bool consume(char expected) noexcept;
    void expect(char expected);
    [[nodiscard]] std::uint32_t parse_hex_quad();
    [[nodiscard]] std::string parse_string();
    [[nodiscard]] JsonValue parse_number();
    [[nodiscard]] bool consume_literal(std::string_view literal) noexcept;
    [[nodiscard]] JsonValue parse_object(std::size_t depth);
    [[nodiscard]] JsonValue parse_array(std::size_t depth);
    [[nodiscard]] JsonValue parse_value(std::size_t depth);

    std::string_view source_;
    std::size_t position_{0};
};

[[nodiscard]] const JsonValue::Object& as_object(const JsonValue& value,
                                                  const char* context);
[[nodiscard]] const JsonValue::Array& as_array(const JsonValue& value,
                                                const char* context);
[[nodiscard]] const std::string& as_string(const JsonValue& value,
                                           const char* context);
[[nodiscard]] std::uint64_t as_u64(const JsonValue& value, const char* context);
[[nodiscard]] double as_number(const JsonValue& value, const char* context);
[[nodiscard]] bool as_bool(const JsonValue& value, const char* context);

}  // namespace jarvis::model::detail
