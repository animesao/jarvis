#pragma once

#include "jarvis/api/export.h"

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

namespace jarvis::tokenizer {

class JARVIS_NATIVE_API ChatJsonValue final {
public:
    struct Field;
    using Array = std::vector<ChatJsonValue>;
    using Object = std::vector<Field>;
    using Storage = std::variant<std::nullptr_t, bool, std::int64_t, std::uint64_t,
                                 double, std::string, Array, Object>;

    ChatJsonValue() noexcept;
    ChatJsonValue(std::nullptr_t) noexcept;
    ChatJsonValue(bool value) noexcept;
    ChatJsonValue(std::int64_t value) noexcept;
    ChatJsonValue(std::uint64_t value) noexcept;
    ChatJsonValue(double value) noexcept;
    ChatJsonValue(int value) noexcept;
    ChatJsonValue(unsigned int value) noexcept;
    ChatJsonValue(std::string value);
    ChatJsonValue(std::string_view value);
    ChatJsonValue(const char* value);
    ChatJsonValue(Array value);
    ChatJsonValue(Object value);

    [[nodiscard]] static ChatJsonValue array(Array values);
    [[nodiscard]] static ChatJsonValue object(Object fields);

    [[nodiscard]] bool is_object() const noexcept;
    [[nodiscard]] bool is_array() const noexcept;

    [[nodiscard]] const Array& as_array() const;
    [[nodiscard]] const Object& as_object() const;
    [[nodiscard]] const Storage& storage() const noexcept { return value_; }

private:
    Storage value_;

};

struct ChatJsonValue::Field final {
    std::string key;
    ChatJsonValue value;
};

using ToolArguments = std::variant<std::string, ChatJsonValue>;

struct ChatFunctionCall final {
    std::string name;
    ToolArguments arguments;
};

struct ChatToolCall final {
    std::string name;
    ToolArguments arguments;
    std::optional<ChatFunctionCall> function;
};

struct ChatMessage final {
    std::string role;
    std::string content;
    std::optional<std::string> reasoning_content;
    std::vector<ChatToolCall> tool_calls;
};

struct ChatTemplateOptions final {
    bool add_generation_prompt{false};
    bool enable_thinking{true};
    std::vector<ChatJsonValue> tools;
};

}  // namespace jarvis::tokenizer
