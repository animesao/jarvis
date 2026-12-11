#include "jarvis/tokenizer/chat_template.h"

#include "jarvis/tokenizer/tokenizer_error.h"
#include "jarvis/tokenizer/unicode.h"
#include "sha256.h"

#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <system_error>
#include <type_traits>
#include <unordered_set>
#include <utility>

namespace jarvis::tokenizer {
namespace {

constexpr std::size_t kPinnedTemplateBytes = 4168;
constexpr std::string_view kPinnedTemplateSha256 =
    "a55ee1b1660128b7098723e0abcd92caa0788061051c62d51cbe87d9cf1974d8";
constexpr std::string_view kToolsPrefix =
    "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
    "You are provided with function signatures within <tools></tools> XML tags:\n<tools>";
constexpr std::string_view kToolsSuffix =
    "\n</tools>\n\nFor each function call, return a json object with function name and arguments "
    "within <tool_call></tool_call> XML tags:\n<tool_call>\n"
    "{\"name\": <function-name>, \"arguments\": <args-json-object>}\n"
    "</tool_call><|im_end|>\n";
constexpr std::string_view kToolCallOpen = "<tool_call>\n{\"name\": \"";
constexpr std::string_view kToolCallArguments = "\", \"arguments\": ";
constexpr std::string_view kToolCallClose = "}\n</tool_call>";
constexpr std::string_view kToolResponseOpen = "\n<tool_response>\n";
constexpr std::string_view kToolResponseClose = "\n</tool_response>";
constexpr std::string_view kImStart = "<|im_start|>";
constexpr std::string_view kImEnd = "<|im_end|>";
constexpr std::string_view kThinkOpen = "<think>\n";
constexpr std::string_view kThinkClose = "\n</think>\n\n";
constexpr std::string_view kEmptyThink = "<think>\n\n</think>\n\n";

void append_json_string(std::string& output, const std::string_view value) {
    if (!unicode::is_valid_utf8(value)) {
        throw TokenizerError("tool JSON string contains invalid UTF-8");
    }
    constexpr char hex[] = "0123456789abcdef";
    output.push_back('"');
    for (const unsigned char byte : value) {
        switch (byte) {
            case '"': output.append("\\\""); break;
            case '\\': output.append("\\\\"); break;
            case '\b': output.append("\\b"); break;
            case '\f': output.append("\\f"); break;
            case '\n': output.append("\\n"); break;
            case '\r': output.append("\\r"); break;
            case '\t': output.append("\\t"); break;
            default:
                if (byte < 0x20U) {
                    output.append("\\u00");
                    output.push_back(hex[byte >> 4U]);
                    output.push_back(hex[byte & 0x0fU]);
                } else {
                    output.push_back(static_cast<char>(byte));
                }
                break;
        }
    }
    output.push_back('"');
}

void append_python_float(std::string& output, const double value) {
    if (!std::isfinite(value)) {
        throw TokenizerError("tool JSON cannot serialize a non-finite number");
    }
    if (value == 0.0) {
        output.append(std::signbit(value) ? "-0.0" : "0.0");
        return;
    }

    char buffer[128]{};
    const auto conversion = std::to_chars(
        buffer, buffer + sizeof(buffer), value, std::chars_format::scientific);
    if (conversion.ec != std::errc{}) {
        throw TokenizerError("could not serialize a tool JSON floating-point number");
    }
    std::string_view scientific(buffer,
                                static_cast<std::size_t>(conversion.ptr - buffer));
    const std::size_t exponent_position = scientific.find('e');
    if (exponent_position == std::string_view::npos) {
        throw TokenizerError("floating-point formatter returned an invalid representation");
    }
    const std::string_view mantissa = scientific.substr(0, exponent_position);
    int exponent = 0;
    std::string_view exponent_text = scientific.substr(exponent_position + 1);
    if (!exponent_text.empty() && exponent_text.front() == '+') {
        exponent_text.remove_prefix(1);
    }
    const auto parsed = std::from_chars(
        exponent_text.data(), exponent_text.data() + exponent_text.size(), exponent);
    if (parsed.ec != std::errc{} || parsed.ptr != exponent_text.data() + exponent_text.size()) {
        throw TokenizerError("floating-point formatter returned an invalid exponent");
    }

    std::string digits;
    digits.reserve(mantissa.size());
    for (const char character : mantissa) {
        if (character >= '0' && character <= '9') {
            digits.push_back(character);
        }
    }
    const bool negative = !mantissa.empty() && mantissa.front() == '-';
    const std::size_t first_digit = digits.find_first_not_of('0');
    if (first_digit == std::string::npos) {
        output.append(negative ? "-0.0" : "0.0");
        return;
    }
    digits.erase(0, first_digit);
    const int decimal_position = exponent + 1;
    if (exponent >= -4 && exponent < 16) {
        if (negative) {
            output.push_back('-');
        }
        if (decimal_position <= 0) {
            output.append("0.");
            output.append(static_cast<std::size_t>(-decimal_position), '0');
            output.append(digits);
        } else if (static_cast<std::size_t>(decimal_position) >= digits.size()) {
            output.append(digits);
            output.append(static_cast<std::size_t>(decimal_position) - digits.size(), '0');
            output.append(".0");
        } else {
            output.append(digits.data(), static_cast<std::size_t>(decimal_position));
            output.push_back('.');
            output.append(digits.data() + decimal_position,
                          digits.size() - static_cast<std::size_t>(decimal_position));
        }
        return;
    }

    if (negative) {
        output.push_back('-');
    }
    output.push_back(digits.front());
    if (digits.size() > 1) {
        output.push_back('.');
        output.append(digits.data() + 1, digits.size() - 1);
    }
    output.push_back('e');
    output.push_back(exponent < 0 ? '-' : '+');
    const unsigned int magnitude = static_cast<unsigned int>(
        exponent < 0 ? -exponent : exponent);
    if (magnitude < 10U) {
        output.push_back('0');
    }
    output.append(std::to_string(magnitude));
}

void append_json_value(std::string& output, const ChatJsonValue& value) {
    std::visit([&output](const auto& item) {
        using T = std::decay_t<decltype(item)>;
        if constexpr (std::is_same_v<T, std::nullptr_t>) {
            output.append("null");
        } else if constexpr (std::is_same_v<T, bool>) {
            output.append(item ? "true" : "false");
        } else if constexpr (std::is_same_v<T, std::int64_t> ||
                             std::is_same_v<T, std::uint64_t>) {
            char buffer[32]{};
            const auto conversion = std::to_chars(buffer, buffer + sizeof(buffer), item);
            if (conversion.ec != std::errc{}) {
                throw TokenizerError("could not serialize a tool JSON integer");
            }
            output.append(buffer,
                          static_cast<std::size_t>(conversion.ptr - buffer));
        } else if constexpr (std::is_same_v<T, double>) {
            append_python_float(output, item);
        } else if constexpr (std::is_same_v<T, std::string>) {
            append_json_string(output, item);
        } else if constexpr (std::is_same_v<T, ChatJsonValue::Array>) {
            output.push_back('[');
            for (std::size_t index = 0; index < item.size(); ++index) {
                if (index != 0) {
                    output.append(", ");
                }
                append_json_value(output, item[index]);
            }
            output.push_back(']');
        } else if constexpr (std::is_same_v<T, ChatJsonValue::Object>) {
            output.push_back('{');
            for (std::size_t index = 0; index < item.size(); ++index) {
                if (index != 0) {
                    output.append(", ");
                }
                append_json_string(output, item[index].key);
                output.append(": ");
                append_json_value(output, item[index].value);
            }
            output.push_back('}');
        }
    }, value.storage());
}

std::string serialize_chat_json(const ChatJsonValue& value) {
    std::string result;
    append_json_value(result, value);
    return result;
}

bool is_tool_response_wrapped(const std::string_view content) noexcept {
    constexpr std::string_view prefix = "<tool_response>";
    constexpr std::string_view suffix = "</tool_response>";
    return content.size() >= prefix.size() + suffix.size() &&
           content.substr(0, prefix.size()) == prefix &&
           content.substr(content.size() - suffix.size()) == suffix;
}

std::string_view strip_left_newlines(const std::string_view value) noexcept {
    std::size_t index = 0;
    while (index < value.size() && value[index] == '\n') {
        ++index;
    }
    return value.substr(index);
}

std::string_view strip_right_newlines(const std::string_view value) noexcept {
    std::size_t end = value.size();
    while (end > 0 && value[end - 1] == '\n') {
        --end;
    }
    return value.substr(0, end);
}

std::string_view trim_newlines(const std::string_view value) noexcept {
    return strip_right_newlines(strip_left_newlines(value));
}

bool is_supported_role(const std::string_view role) noexcept {
    return role == "system" || role == "user" || role == "assistant" || role == "tool";
}

std::string_view selected_tool_name(const ChatToolCall& call) {
    return call.function ? std::string_view(call.function->name) :
                           std::string_view(call.name);
}

const ToolArguments& selected_arguments(const ChatToolCall& call) {
    return call.function ? call.function->arguments : call.arguments;
}

}  // namespace

ChatJsonValue::ChatJsonValue() noexcept : value_(nullptr) {}
ChatJsonValue::ChatJsonValue(const std::nullptr_t) noexcept : value_(nullptr) {}
ChatJsonValue::ChatJsonValue(const bool value) noexcept : value_(value) {}
ChatJsonValue::ChatJsonValue(const std::int64_t value) noexcept : value_(value) {}
ChatJsonValue::ChatJsonValue(const std::uint64_t value) noexcept : value_(value) {}
ChatJsonValue::ChatJsonValue(const double value) noexcept : value_(value) {}
ChatJsonValue::ChatJsonValue(const int value) noexcept
    : value_(static_cast<std::int64_t>(value)) {}
ChatJsonValue::ChatJsonValue(const unsigned int value) noexcept
    : value_(static_cast<std::uint64_t>(value)) {}
ChatJsonValue::ChatJsonValue(std::string value) : value_(std::move(value)) {}
ChatJsonValue::ChatJsonValue(const std::string_view value) : value_(std::string(value)) {}
ChatJsonValue::ChatJsonValue(const char* value)
    : value_(value == nullptr ? std::string{} : std::string(value)) {}
ChatJsonValue::ChatJsonValue(Array value) : value_(std::move(value)) {}
ChatJsonValue::ChatJsonValue(Object value) : value_(std::move(value)) {
    std::unordered_set<std::string> keys;
    const auto& object_value = std::get<Object>(value_);
    keys.reserve(object_value.size());
    for (const Field& field : object_value) {
        if (!keys.insert(field.key).second) {
            throw TokenizerError("chat JSON object contains a duplicate key");
        }
    }
}

ChatJsonValue ChatJsonValue::array(Array values) {
    return ChatJsonValue(std::move(values));
}
ChatJsonValue ChatJsonValue::object(Object fields) {
    return ChatJsonValue(std::move(fields));
}
bool ChatJsonValue::is_object() const noexcept {
    return std::holds_alternative<Object>(value_);
}
bool ChatJsonValue::is_array() const noexcept {
    return std::holds_alternative<Array>(value_);
}
const ChatJsonValue::Array& ChatJsonValue::as_array() const {
    if (const auto* value = std::get_if<Array>(&value_)) {
        return *value;
    }
    throw TokenizerError("chat JSON value is not an array");
}
const ChatJsonValue::Object& ChatJsonValue::as_object() const {
    if (const auto* value = std::get_if<Object>(&value_)) {
        return *value;
    }
    throw TokenizerError("chat JSON value is not an object");
}

Qwen3ChatTemplate::Qwen3ChatTemplate(const bool verified) noexcept : verified_(verified) {}

Qwen3ChatTemplate Qwen3ChatTemplate::load(
    const std::filesystem::path& tokenizer_config_path) {
    return from_config(TokenizerConfig::load(tokenizer_config_path));
}

Qwen3ChatTemplate Qwen3ChatTemplate::from_config(const TokenizerConfig& config) {
    const std::string& content = config.chat_template();
    if (content.size() != kPinnedTemplateBytes ||
        detail::sha256_hex(content) != kPinnedTemplateSha256) {
        throw TokenizerError(
            "unsupported Qwen3 chat-template revision; expected the pinned tokenizer_config template");
    }
    return Qwen3ChatTemplate(true);
}

std::string Qwen3ChatTemplate::render(
    const std::span<const ChatMessage> messages,
    const ChatTemplateOptions& options) const {
    if (!verified_) {
        throw TokenizerError("Qwen3 chat template was not initialized from a supported config");
    }
    if (messages.empty()) {
        throw TokenizerError("Qwen3 chat template requires at least one message");
    }
    for (const ChatMessage& message : messages) {
        if (!is_supported_role(message.role)) {
            throw TokenizerError("unsupported Qwen3 chat role '" + message.role + "'");
        }
        if (!unicode::is_valid_utf8(message.content) ||
            (message.reasoning_content &&
             !unicode::is_valid_utf8(*message.reasoning_content))) {
            throw TokenizerError("chat message contains invalid UTF-8");
        }
        if (message.role != "assistant" && !message.tool_calls.empty()) {
            throw TokenizerError("tool_calls are only supported on assistant messages");
        }
    }
    for (const ChatJsonValue& tool : options.tools) {
        if (!tool.is_object()) {
            throw TokenizerError("Qwen3 tool definitions must be JSON objects");
        }
    }

    std::string output;
    if (!options.tools.empty()) {
        output.append(kImStart);
        output.append("system\n");
        if (messages.front().role == "system") {
            output.append(messages.front().content);
            output.append("\n\n");
        }
        output.append(kToolsPrefix);
        for (const ChatJsonValue& tool : options.tools) {
            output.push_back('\n');
            output.append(serialize_chat_json(tool));
        }
        output.append(kToolsSuffix);
    } else if (messages.front().role == "system") {
        output.append(kImStart);
        output.append("system\n");
        output.append(messages.front().content);
        output.append(kImEnd);
        output.push_back('\n');
    }

    std::size_t last_query_index = messages.size() - 1;
    for (std::size_t reverse = messages.size(); reverse > 0; --reverse) {
        const std::size_t index = reverse - 1;
        const ChatMessage& message = messages[index];
        if (message.role == "user" && !is_tool_response_wrapped(message.content)) {
            last_query_index = index;
            break;
        }
    }

    for (std::size_t index = 0; index < messages.size(); ++index) {
        const ChatMessage& message = messages[index];
        std::string content = message.content;
        if (message.role == "user" ||
            (message.role == "system" && index != 0)) {
            output.append(kImStart);
            output.append(message.role);
            output.push_back('\n');
            output.append(content);
            output.append(kImEnd);
            output.push_back('\n');
        } else if (message.role == "assistant") {
            std::string reasoning_content;
            if (message.reasoning_content) {
                reasoning_content = *message.reasoning_content;
            } else {
                constexpr std::string_view think_close = "</think>";
                constexpr std::string_view think_open = "<think>";
                const std::size_t first_close = content.find(think_close);
                if (first_close != std::string::npos) {
                    std::string_view reasoning(content.data(), first_close);
                    reasoning = strip_right_newlines(reasoning);
                    const std::size_t open = reasoning.rfind(think_open);
                    if (open != std::string_view::npos) {
                        reasoning.remove_prefix(open + think_open.size());
                    }
                    reasoning = strip_left_newlines(reasoning);
                    reasoning_content.assign(reasoning);
                    const std::size_t last_close = content.rfind(think_close);
                    content.erase(0, last_close + think_close.size());
                    content = std::string(strip_left_newlines(content));
                }
            }

            output.append(kImStart);
            output.append("assistant\n");
            const bool after_last_query = index > last_query_index;
            const bool emit_think = after_last_query &&
                (index + 1 == messages.size() || !reasoning_content.empty());
            if (emit_think) {
                output.append(kThinkOpen);
                output.append(trim_newlines(reasoning_content));
                output.append(kThinkClose);
                output.append(strip_left_newlines(content));
            } else {
                output.append(content);
            }

            for (std::size_t call_index = 0;
                 call_index < message.tool_calls.size(); ++call_index) {
                const ChatToolCall& call = message.tool_calls[call_index];
                if (call_index != 0 || !content.empty()) {
                    output.push_back('\n');
                }
                const std::string_view name = selected_tool_name(call);
                if (!unicode::is_valid_utf8(name)) {
                    throw TokenizerError("tool-call name contains invalid UTF-8");
                }
                output.append(kToolCallOpen);
                output.append(name);
                output.append(kToolCallArguments);
                const ToolArguments& arguments = selected_arguments(call);
                if (const auto* raw_string = std::get_if<std::string>(&arguments)) {
                    if (!unicode::is_valid_utf8(*raw_string)) {
                        throw TokenizerError("tool-call arguments contain invalid UTF-8");
                    }
                    output.append(*raw_string);
                } else {
                    output.append(serialize_chat_json(std::get<ChatJsonValue>(arguments)));
                }
                output.append(kToolCallClose);
            }
            output.append(kImEnd);
            output.push_back('\n');
        } else if (message.role == "tool") {
            if (index == 0 || messages[index - 1].role != "tool") {
                output.append(kImStart);
                output.append("user");
            }
            output.append(kToolResponseOpen);
            output.append(content);
            output.append(kToolResponseClose);
            if (index + 1 == messages.size() || messages[index + 1].role != "tool") {
                output.append(kImEnd);
                output.push_back('\n');
            }
        }
    }

    if (options.add_generation_prompt) {
        output.append(kImStart);
        output.append("assistant\n");
        if (!options.enable_thinking) {
            output.append(kEmptyThink);
        }
    }
    return output;
}

}  // namespace jarvis::tokenizer
