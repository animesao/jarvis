#include "jarvis/tokenizer/byte_encoder.h"
#include "jarvis/tokenizer/chat_template.h"
#include "jarvis/tokenizer/incremental_decoder.h"
#include "jarvis/tokenizer/qwen3_tokenizer.h"
#include "jarvis/tokenizer/tokenizer_error.h"
#include "jarvis/tokenizer/unicode.h"

#include "model/json_parser.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#ifndef JARVIS_QWEN3_TOKENIZER_ASSET_DIR
#error "JARVIS_QWEN3_TOKENIZER_ASSET_DIR must point to the local pinned Qwen3 assets"
#endif
#ifndef JARVIS_QWEN3_TOKENIZER_GOLDEN_FILE
#error "JARVIS_QWEN3_TOKENIZER_GOLDEN_FILE must point to the committed reference fixture"
#endif

namespace {

int failures = 0;

#define CHECK(condition)                                                            \
    do {                                                                            \
        if (!(condition)) {                                                         \
            std::cerr << __FILE__ << ':' << __LINE__ << ": CHECK failed: "         \
                      << #condition << '\n';                                       \
            ++failures;                                                             \
        }                                                                           \
    } while (false)

using JsonValue = jarvis::model::detail::JsonValue;
using JsonObject = JsonValue::Object;
using JsonArray = JsonValue::Array;
using jarvis::tokenizer::ChatJsonValue;
using jarvis::tokenizer::ChatMessage;
using jarvis::tokenizer::ChatTemplateOptions;
using jarvis::tokenizer::ChatToolCall;
using jarvis::tokenizer::ChatFunctionCall;
using jarvis::tokenizer::ToolArguments;

const JsonValue& required(const JsonObject& object, const char* key) {
    const auto found = object.find(key);
    if (found == object.end()) {
        throw std::runtime_error(std::string("golden fixture misses field '") + key + "'");
    }
    return found->second;
}

const JsonValue* optional(const JsonObject& object, const char* key) {
    const auto found = object.find(key);
    return found == object.end() ? nullptr : &found->second;
}

const JsonObject& fixture_object(const JsonValue& value, const char* context) {
    return jarvis::model::detail::as_object(value, context);
}

const JsonArray& fixture_array(const JsonValue& value, const char* context) {
    return jarvis::model::detail::as_array(value, context);
}

const std::string& fixture_string(const JsonValue& value, const char* context) {
    return jarvis::model::detail::as_string(value, context);
}

bool fixture_bool(const JsonValue& value, const char* context) {
    return jarvis::model::detail::as_bool(value, context);
}

std::string read_fixture(const std::filesystem::path& path) {
    std::error_code error;
    const std::uintmax_t size = std::filesystem::file_size(path, error);
    if (error) {
        throw std::runtime_error("cannot stat golden fixture: " + error.message());
    }
    constexpr std::uintmax_t kMaxGoldenBytes = 256U * 1024U;
    if (size == 0U || size > kMaxGoldenBytes) {
        throw std::runtime_error("golden fixture is empty or exceeds 256 KiB");
    }
    std::ifstream input(path, std::ios::binary);
    if (!input) {
        throw std::runtime_error("cannot open golden fixture");
    }
    std::string contents(static_cast<std::size_t>(size), '\0');
    input.read(contents.data(), static_cast<std::streamsize>(contents.size()));
    if (input.gcount() != static_cast<std::streamsize>(contents.size())) {
        throw std::runtime_error("short read from golden fixture");
    }
    return contents;
}

std::string escaped_context(const std::string_view value,
                            const std::size_t center) {
    const std::size_t begin = center > 28U ? center - 28U : 0U;
    const std::size_t end = std::min(value.size(), center + 52U);
    std::string result;
    for (std::size_t index = begin; index < end; ++index) {
        const unsigned char byte = static_cast<unsigned char>(value[index]);
        if (byte == '\n') result.append("\\n");
        else if (byte == '\r') result.append("\\r");
        else if (byte == '\t') result.append("\\t");
        else if (byte < 0x20U) result.append("?");
        else result.push_back(static_cast<char>(byte));
    }
    return result;
}

void check_prompt_equal(const std::string_view name,
                        const std::string& actual,
                        const std::string& expected) {
    if (actual == expected) {
        return;
    }
    std::size_t mismatch = 0;
    while (mismatch < actual.size() && mismatch < expected.size() &&
           actual[mismatch] == expected[mismatch]) {
        ++mismatch;
    }
    std::cerr << "Chat-template golden mismatch for " << name
              << ": actual bytes=" << actual.size()
              << ", expected bytes=" << expected.size()
              << ", first differing byte=" << mismatch << '\n'
              << "  actual:   " << escaped_context(actual, mismatch) << '\n'
              << "  expected: " << escaped_context(expected, mismatch) << '\n';
    ++failures;
}

ChatJsonValue parse_ordered_chat_json(const JsonValue& value) {
    if (std::holds_alternative<std::nullptr_t>(value.value)) {
        return ChatJsonValue(nullptr);
    }
    if (const auto* boolean = std::get_if<bool>(&value.value)) {
        return ChatJsonValue(*boolean);
    }
    if (const auto* integer = std::get_if<std::uint64_t>(&value.value)) {
        return ChatJsonValue(*integer);
    }
    if (const auto* number = std::get_if<double>(&value.value)) {
        return ChatJsonValue(*number);
    }
    if (const auto* string = std::get_if<std::string>(&value.value)) {
        return ChatJsonValue(*string);
    }
    if (const auto* array = std::get_if<JsonArray>(&value.value)) {
        ChatJsonValue::Array result;
        result.reserve(array->size());
        for (const JsonValue& item : *array) {
            result.push_back(parse_ordered_chat_json(item));
        }
        return ChatJsonValue::array(std::move(result));
    }

    const JsonObject& object = std::get<JsonObject>(value.value);
    if (object.size() == 1U) {
        const auto ordered = object.find("fields");
        if (ordered != object.end()) {
            const JsonArray& field_pairs = fixture_array(ordered->second, "ordered fields");
            ChatJsonValue::Object fields;
            fields.reserve(field_pairs.size());
            for (const JsonValue& pair_value : field_pairs) {
                const JsonArray& pair = fixture_array(pair_value, "ordered object field pair");
                if (pair.size() != 2U) {
                    throw std::runtime_error("ordered object field must be [key, value]");
                }
                fields.push_back(ChatJsonValue::Field{
                    fixture_string(pair[0], "ordered object field key"),
                    parse_ordered_chat_json(pair[1])});
            }
            return ChatJsonValue::object(std::move(fields));
        }
    }

    ChatJsonValue::Object fields;
    fields.reserve(object.size());
    for (const auto& [key, item] : object) {
        fields.push_back(ChatJsonValue::Field{key, parse_ordered_chat_json(item)});
    }
    return ChatJsonValue::object(std::move(fields));
}

ToolArguments parse_tool_arguments(const JsonValue& value) {
    if (const auto* string = std::get_if<std::string>(&value.value)) {
        return *string;
    }
    return parse_ordered_chat_json(value);
}

ChatMessage parse_message(const JsonValue& value) {
    const JsonObject& object = fixture_object(value, "chat-template fixture message");
    ChatMessage message;
    message.role = fixture_string(required(object, "role"), "chat message role");
    message.content = fixture_string(required(object, "content"), "chat message content");
    if (const JsonValue* reasoning = optional(object, "reasoning_content");
        reasoning != nullptr && !std::holds_alternative<std::nullptr_t>(reasoning->value)) {
        message.reasoning_content = fixture_string(*reasoning, "chat reasoning_content");
    }
    if (const JsonValue* calls_value = optional(object, "tool_calls")) {
        const JsonArray& calls = fixture_array(*calls_value, "chat tool_calls");
        message.tool_calls.reserve(calls.size());
        for (const JsonValue& call_value : calls) {
            const JsonObject& call_object = fixture_object(call_value, "chat tool call");
            ChatToolCall call;
            if (const JsonValue* function_value = optional(call_object, "function")) {
                const JsonObject& function_object = fixture_object(
                    *function_value, "chat function call");
                ChatFunctionCall function;
                function.name = fixture_string(required(function_object, "name"),
                                          "chat function name");
                function.arguments = parse_tool_arguments(
                    required(function_object, "arguments"));
                call.function = std::move(function);
            } else {
                call.name = fixture_string(required(call_object, "name"), "chat tool name");
                call.arguments = parse_tool_arguments(
                    required(call_object, "arguments"));
            }
            message.tool_calls.push_back(std::move(call));
        }
    }
    return message;
}

ChatTemplateOptions parse_options(const JsonValue& value) {
    const JsonObject& object = fixture_object(value, "chat-template fixture options");
    ChatTemplateOptions options;
    options.add_generation_prompt = fixture_bool(
        required(object, "add_generation_prompt"), "add_generation_prompt");
    options.enable_thinking = fixture_bool(
        required(object, "enable_thinking"), "enable_thinking");
    if (const JsonValue* tools_value = optional(object, "tools")) {
        const JsonArray& tools = fixture_array(*tools_value, "chat template tools");
        options.tools.reserve(tools.size());
        for (const JsonValue& tool : tools) {
            options.tools.push_back(parse_ordered_chat_json(tool));
        }
    }
    return options;
}

std::uint32_t token_id(const JsonValue& value) {
    const std::uint64_t raw = jarvis::model::detail::as_u64(
        value, "golden input token ID");
    if (raw > std::numeric_limits<std::uint32_t>::max()) {
        throw std::runtime_error("golden token ID exceeds uint32 range");
    }
    return static_cast<std::uint32_t>(raw);
}

void test_reference_metadata(const JsonObject& root) {
    const JsonObject& provenance = fixture_object(required(root, "provenance"), "provenance");
    CHECK(fixture_string(required(provenance, "model"), "model") == "Qwen/Qwen3-0.6B");
    CHECK(fixture_string(required(provenance, "revision"), "revision") ==
          jarvis::tokenizer::Qwen3Tokenizer::pinned_revision());
    const JsonObject& reference = fixture_object(required(provenance, "reference"), "reference");
    CHECK(fixture_string(required(reference, "tokenizer"), "reference tokenizer") ==
          "Transformers Qwen2Tokenizer slow implementation");
    CHECK(fixture_string(required(reference, "chat_template"), "reference chat template") ==
          "Transformers apply_chat_template Jinja renderer");
    CHECK(!fixture_bool(required(reference, "tokenizer_is_fast"), "tokenizer_is_fast"));
}

void test_token_vectors(const JsonObject& root,
                       const jarvis::tokenizer::Qwen3Tokenizer& tokenizer) {
    const JsonArray& vectors = fixture_array(required(root, "token_vectors"), "token_vectors");
    CHECK(vectors.size() >= 10U);
    for (const JsonValue& vector_value : vectors) {
        const JsonObject& vector = fixture_object(vector_value, "token vector");
        const std::string& name = fixture_string(required(vector, "name"), "vector name");
        const std::string& text = fixture_string(required(vector, "text"), "vector text");
        const JsonArray& expected_array = fixture_array(
            required(vector, "input_ids"), "vector input_ids");
        std::vector<std::uint32_t> expected;
        expected.reserve(expected_array.size());
        for (const JsonValue& id : expected_array) {
            expected.push_back(token_id(id));
        }
        const std::vector<std::uint32_t> actual = tokenizer.encode(text);
        if (actual != expected) {
            std::cerr << "Tokenizer ID golden mismatch for " << name << ": got [";
            for (std::size_t index = 0; index < actual.size(); ++index) {
                if (index != 0U) std::cerr << ',';
                std::cerr << actual[index];
            }
            std::cerr << "], expected [";
            for (std::size_t index = 0; index < expected.size(); ++index) {
                if (index != 0U) std::cerr << ',';
                std::cerr << expected[index];
            }
            std::cerr << "]\n";
            ++failures;
            continue;
        }
        const std::string decoded = tokenizer.decode(actual);
        const std::string& expected_decoded = fixture_string(
            required(vector, "decoded"), "vector decoded");
        CHECK(decoded == expected_decoded);
        const std::string skipped = tokenizer.decode(actual, true);
        const std::string& expected_skipped = fixture_string(
            required(vector, "decoded_skip_special"), "vector decoded_skip_special");
        CHECK(skipped == expected_skipped);

        jarvis::tokenizer::Qwen3IncrementalDecoder streaming(tokenizer);
        std::string streamed;
        for (const std::uint32_t token_id : actual) {
            streamed.append(streaming.push(token_id));
        }
        streamed.append(streaming.finish());
        CHECK(streamed == expected_decoded);
        jarvis::tokenizer::Qwen3IncrementalDecoder streaming_skipped(tokenizer, true);
        std::string streamed_skipped;
        for (const std::uint32_t token_id : actual) {
            streamed_skipped.append(streaming_skipped.push(token_id));
        }
        streamed_skipped.append(streaming_skipped.finish());
        CHECK(streamed_skipped == expected_skipped);
    }
}

void test_byte_decode_vectors(
    const JsonObject& root,
    const jarvis::tokenizer::Qwen3Tokenizer& tokenizer) {
    const JsonArray& vectors = fixture_array(
        required(root, "byte_decode_vectors"), "byte_decode_vectors");
    CHECK(vectors.size() >= 5U);
    for (const JsonValue& vector_value : vectors) {
        const JsonObject& vector = fixture_object(vector_value, "byte-decode vector");
        const std::string& name = fixture_string(required(vector, "name"), "byte vector name");
        const JsonArray& bytes = fixture_array(required(vector, "bytes"), "byte values");
        const JsonArray& expected_ids = fixture_array(
            required(vector, "input_ids"), "byte vector input_ids");
        std::vector<std::uint32_t> mapped_ids;
        mapped_ids.reserve(bytes.size());
        for (const JsonValue& byte_value : bytes) {
            const std::uint64_t raw = jarvis::model::detail::as_u64(
                byte_value, "raw byte value");
            if (raw > 255U) {
                throw std::runtime_error("golden raw byte is outside uint8 range");
            }
            const std::uint32_t code_point =
                jarvis::tokenizer::ByteEncoder::code_point_for_byte(
                    static_cast<std::uint8_t>(raw));
            const std::array<std::uint32_t, 1> points{{code_point}};
            const std::string symbol = jarvis::tokenizer::unicode::encode_utf8(points);
            const auto id = tokenizer.id_for_token(symbol);
            if (!id) {
                throw std::runtime_error("byte alphabet symbol is missing from Qwen3 vocab");
            }
            mapped_ids.push_back(*id);
        }
        std::vector<std::uint32_t> reference_ids;
        reference_ids.reserve(expected_ids.size());
        for (const JsonValue& id : expected_ids) {
            reference_ids.push_back(token_id(id));
        }
        CHECK(mapped_ids == reference_ids);
        const std::string actual = tokenizer.decode(reference_ids);
        const std::string& expected = fixture_string(
            required(vector, "expected_text"), "byte vector expected text");
        if (actual != expected) {
            std::cerr << "UTF-8 replacement decode golden mismatch for " << name << '\n';
            ++failures;
        }
        jarvis::tokenizer::Qwen3IncrementalDecoder stream_decoder(tokenizer);
        std::string streamed;
        for (const std::uint32_t token_id : reference_ids) {
            const std::string chunk = stream_decoder.push(token_id);
            CHECK(jarvis::tokenizer::unicode::is_valid_utf8(chunk));
            streamed.append(chunk);
        }
        streamed.append(stream_decoder.finish());
        CHECK(streamed == expected);
    }
}

void test_chat_template_vectors(
    const JsonObject& root,
    const jarvis::tokenizer::Qwen3ChatTemplate& renderer) {
    const JsonArray& vectors = fixture_array(
        required(root, "chat_template_vectors"), "chat_template_vectors");
    CHECK(vectors.size() >= 7U);
    for (const JsonValue& vector_value : vectors) {
        const JsonObject& vector = fixture_object(vector_value, "chat-template vector");
        const std::string& name = fixture_string(required(vector, "name"), "chat vector name");
        const JsonArray& message_values = fixture_array(
            required(vector, "messages"), "chat messages");
        std::vector<ChatMessage> messages;
        messages.reserve(message_values.size());
        for (const JsonValue& message : message_values) {
            messages.push_back(parse_message(message));
        }
        const ChatTemplateOptions options = parse_options(required(vector, "options"));
        const std::string actual = renderer.render(messages, options);
        const std::string& expected = fixture_string(
            required(vector, "expected_prompt"), "expected chat prompt");
        check_prompt_equal(name, actual, expected);
    }
}

void test_bounded_asset_loading(const std::filesystem::path& asset_directory) {
    try {
        (void)jarvis::tokenizer::Qwen3Tokenizer::load(asset_directory / "missing");
        std::cerr << "Missing tokenizer asset directory was accepted\n";
        ++failures;
    } catch (const jarvis::tokenizer::TokenizerError& error) {
        CHECK(error.code() == jarvis::tokenizer::TokenizerErrorCode::io_error);
    }

    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    const std::filesystem::path empty_directory =
        std::filesystem::temp_directory_path() /
        ("jarvis_qwen3_tokenizer_empty_" + std::to_string(stamp));
    std::filesystem::create_directories(empty_directory);
    {
        std::ofstream empty(empty_directory / "tokenizer.json", std::ios::binary);
        if (!empty) {
            throw std::runtime_error("could not create bounded-loader test file");
        }
    }
    try {
        (void)jarvis::tokenizer::Qwen3Tokenizer::load(empty_directory);
        std::cerr << "Empty tokenizer asset was accepted\n";
        ++failures;
    } catch (const jarvis::tokenizer::TokenizerError& error) {
        CHECK(error.code() == jarvis::tokenizer::TokenizerErrorCode::size_limit);
    }
    std::error_code ignored;
    std::filesystem::remove_all(empty_directory, ignored);
}

}  // namespace

int main() {
    const std::filesystem::path asset_directory(JARVIS_QWEN3_TOKENIZER_ASSET_DIR);
    const std::filesystem::path golden_path(JARVIS_QWEN3_TOKENIZER_GOLDEN_FILE);
    constexpr const char* asset_names[] = {
        "tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt"};
    for (const char* name : asset_names) {
        if (!std::filesystem::exists(asset_directory / name)) {
            std::cout << "SKIP: official Qwen3 tokenizer assets are not installed at "
                      << asset_directory << '\n';
            return 77;
        }
    }

    try {
        const std::string fixture_text = read_fixture(golden_path);
        const JsonValue fixture = jarvis::model::detail::JsonParser(fixture_text).parse();
        const JsonObject& root = fixture_object(fixture, "golden fixture root");
        test_reference_metadata(root);
        test_bounded_asset_loading(asset_directory);

        jarvis::tokenizer::Qwen3Tokenizer tokenizer =
            jarvis::tokenizer::Qwen3Tokenizer::load(asset_directory);
        CHECK(tokenizer.base_vocab_size() == 151643U);
        CHECK(tokenizer.vocab_size() == 151669U);
        CHECK(tokenizer.config().added_tokens().size() == 26U);
        CHECK(tokenizer.added_tokens().entries().size() == 26U);
        CHECK(tokenizer.pinned_revision() ==
              "c1899de289a04d12100db370d81485cdf75e47ca");
        CHECK(tokenizer.id_for_token("<|im_start|>") == 151644U);
        CHECK(tokenizer.id_for_token("<tool_call>") == 151657U);
        CHECK(tokenizer.added_tokens().find_by_id(151657U) != nullptr);
        CHECK(!tokenizer.added_tokens().is_special(151657U));
        CHECK(tokenizer.added_tokens().is_special(151644U));
        CHECK(tokenizer.config().additional_special_tokens().size() == 13U);

        const auto template_renderer =
            jarvis::tokenizer::Qwen3ChatTemplate::from_config(tokenizer.config());
        const std::array<ChatMessage, 1> default_messages{{ChatMessage{"user", "default"}}};
        CHECK(template_renderer.render(default_messages) ==
              "<|im_start|>user\ndefault<|im_end|>\n");
        test_token_vectors(root, tokenizer);
        test_byte_decode_vectors(root, tokenizer);
        test_chat_template_vectors(root, template_renderer);

        const std::vector<std::uint32_t> unknown{151669U};
        try {
            (void)tokenizer.decode(unknown);
            std::cerr << "Unknown token ID was accepted\n";
            ++failures;
        } catch (const jarvis::tokenizer::TokenizerError& error) {
            CHECK(error.code() == jarvis::tokenizer::TokenizerErrorCode::unknown_token);
        }

        try {
            (void)tokenizer.encode(std::string_view("\xc0\xaf", 2U));
            std::cerr << "Invalid UTF-8 tokenizer input was accepted\n";
            ++failures;
        } catch (const jarvis::tokenizer::TokenizerError& error) {
            CHECK(error.code() == jarvis::tokenizer::TokenizerErrorCode::invalid_utf8);
        }

        if (failures != 0) {
            std::cerr << failures << " official tokenizer integration check(s) failed\n";
            return 1;
        }
        std::cout << "Pinned official Qwen3 tokenizer and independent reference goldens passed.\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Qwen3 tokenizer integration error: " << error.what() << '\n';
        return 1;
    }
}
