#include "jarvis/tokenizer/tokenizer_config.h"

#include "../model/json_parser.h"
#include "jarvis/tokenizer/tokenizer_error.h"

#include <algorithm>
#include <charconv>
#include <fstream>
#include <limits>
#include <system_error>
#include <unordered_set>

namespace jarvis::tokenizer {
namespace {

constexpr std::size_t kMaxTokenizerConfigBytes = 1024U * 1024U;
constexpr std::size_t kMaxAddedTokens = 1024U;

using JsonValue = jarvis::model::detail::JsonValue;
using JsonObject = jarvis::model::detail::JsonValue::Object;

const JsonValue& required_field(const JsonObject& object, const char* name) {
    const auto found = object.find(name);
    if (found == object.end()) {
        throw TokenizerError(std::string("required tokenizer_config field '") +
                             name + "' is missing");
    }
    return found->second;
}

std::optional<std::string> optional_string(const JsonValue& value,
                                          const char* context) {
    if (std::holds_alternative<std::nullptr_t>(value.value)) {
        return std::nullopt;
    }
    return jarvis::model::detail::as_string(value, context);
}

std::size_t to_size(const std::uint64_t value, const char* context) {
    if (value > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())) {
        throw TokenizerError(std::string(context) + " does not fit size_t");
    }
    return static_cast<std::size_t>(value);
}

std::uint32_t parse_token_id(const std::string& text) {
    if (text.empty() || (text.size() > 1 && text.front() == '0')) {
        throw TokenizerError("added_tokens_decoder contains a non-canonical token ID");
    }
    std::uint32_t result = 0;
    const auto parsed = std::from_chars(text.data(), text.data() + text.size(), result);
    if (parsed.ec != std::errc{} || parsed.ptr != text.data() + text.size()) {
        throw TokenizerError("added_tokens_decoder contains an invalid token ID");
    }
    return result;
}

}  // namespace

TokenizerConfig TokenizerConfig::load(
    const std::filesystem::path& tokenizer_config_path) {
    std::error_code error;
    const std::uintmax_t size = std::filesystem::file_size(tokenizer_config_path, error);
    if (error) {
        throw TokenizerError("cannot stat tokenizer config '" +
                             tokenizer_config_path.string() + "': " + error.message());
    }
    if (size == 0) {
        throw TokenizerError("tokenizer config is empty");
    }
    if (size > kMaxTokenizerConfigBytes ||
        size > static_cast<std::uintmax_t>(std::numeric_limits<std::streamsize>::max())) {
        throw TokenizerError("tokenizer config exceeds the 1 MiB size limit",
                             TokenizerErrorCode::size_limit);
    }
    std::ifstream input(tokenizer_config_path, std::ios::binary);
    if (!input) {
        throw TokenizerError("cannot open tokenizer config '" +
                             tokenizer_config_path.string() + "'");
    }
    std::string contents(static_cast<std::size_t>(size), '\0');
    input.read(contents.data(), static_cast<std::streamsize>(contents.size()));
    if (!input || input.gcount() != static_cast<std::streamsize>(contents.size())) {
        throw TokenizerError("short read while loading tokenizer config '" +
                             tokenizer_config_path.string() + "'");
    }
    return parse(contents, tokenizer_config_path.string());
}

TokenizerConfig TokenizerConfig::parse(const std::string_view json,
                                       const std::string_view source_name) {
    if (json.empty()) {
        throw TokenizerError(std::string(source_name) + ": tokenizer config is empty");
    }
    if (json.size() > kMaxTokenizerConfigBytes) {
        throw TokenizerError(std::string(source_name) +
                                 ": tokenizer config exceeds the 1 MiB size limit",
                             TokenizerErrorCode::size_limit);
    }
    try {
        const JsonValue root = jarvis::model::detail::JsonParser(json).parse();
        const JsonObject& object = jarvis::model::detail::as_object(
            root, "tokenizer_config root");
        TokenizerConfig config;
        config.tokenizer_class_ = jarvis::model::detail::as_string(
            required_field(object, "tokenizer_class"), "tokenizer_class");
        config.model_max_length_ = to_size(
            jarvis::model::detail::as_u64(
                required_field(object, "model_max_length"), "model_max_length"),
            "model_max_length");
        config.add_bos_token_ = jarvis::model::detail::as_bool(
            required_field(object, "add_bos_token"), "add_bos_token");
        config.add_eos_token_ = false;
        if (const auto found = object.find("add_eos_token"); found != object.end()) {
            config.add_eos_token_ = jarvis::model::detail::as_bool(
                found->second, "add_eos_token");
        }
        config.add_prefix_space_ = jarvis::model::detail::as_bool(
            required_field(object, "add_prefix_space"), "add_prefix_space");
        config.clean_up_tokenization_spaces_ = jarvis::model::detail::as_bool(
            required_field(object, "clean_up_tokenization_spaces"),
            "clean_up_tokenization_spaces");
        config.split_special_tokens_ = jarvis::model::detail::as_bool(
            required_field(object, "split_special_tokens"), "split_special_tokens");
        config.errors_ = jarvis::model::detail::as_string(
            required_field(object, "errors"), "errors");
        config.bos_token_ = optional_string(
            required_field(object, "bos_token"), "bos_token");
        config.eos_token_ = optional_string(
            required_field(object, "eos_token"), "eos_token");
        config.pad_token_ = optional_string(
            required_field(object, "pad_token"), "pad_token");
        config.unk_token_ = optional_string(
            required_field(object, "unk_token"), "unk_token");
        config.chat_template_ = jarvis::model::detail::as_string(
            required_field(object, "chat_template"), "chat_template");

        const auto& additional = jarvis::model::detail::as_array(
            required_field(object, "additional_special_tokens"),
            "additional_special_tokens");
        if (additional.size() > kMaxAddedTokens) {
            throw TokenizerError("additional_special_tokens exceeds the supported count limit");
        }
        config.additional_special_tokens_.reserve(additional.size());
        std::unordered_set<std::string> additional_names;
        additional_names.reserve(additional.size());
        for (const JsonValue& token : additional) {
            std::string content = jarvis::model::detail::as_string(
                token, "additional_special_tokens entry");
            if (!additional_names.insert(content).second) {
                throw TokenizerError("additional_special_tokens contains a duplicate token");
            }
            config.additional_special_tokens_.push_back(std::move(content));
        }

        const auto& decoder = jarvis::model::detail::as_object(
            required_field(object, "added_tokens_decoder"), "added_tokens_decoder");
        if (decoder.size() > kMaxAddedTokens) {
            throw TokenizerError("added_tokens_decoder exceeds the supported count limit");
        }
        config.added_tokens_.reserve(decoder.size());
        std::unordered_set<std::uint32_t> ids;
        std::unordered_set<std::string> contents;
        ids.reserve(decoder.size());
        contents.reserve(decoder.size());
        for (const auto& [id_text, value] : decoder) {
            const JsonObject& entry = jarvis::model::detail::as_object(
                value, "added token descriptor");
            AddedToken token;
            token.id = parse_token_id(id_text);
            token.content = jarvis::model::detail::as_string(
                required_field(entry, "content"), "added token content");
            token.single_word = jarvis::model::detail::as_bool(
                required_field(entry, "single_word"), "added token single_word");
            token.lstrip = jarvis::model::detail::as_bool(
                required_field(entry, "lstrip"), "added token lstrip");
            token.rstrip = jarvis::model::detail::as_bool(
                required_field(entry, "rstrip"), "added token rstrip");
            token.normalized = jarvis::model::detail::as_bool(
                required_field(entry, "normalized"), "added token normalized");
            token.special = jarvis::model::detail::as_bool(
                required_field(entry, "special"), "added token special");
            if (token.content.empty()) {
                throw TokenizerError("added token content must not be empty");
            }
            if (!ids.insert(token.id).second || !contents.insert(token.content).second) {
                throw TokenizerError("added_tokens_decoder contains duplicate IDs or contents");
            }
            config.added_tokens_.push_back(std::move(token));
        }
        std::sort(config.added_tokens_.begin(), config.added_tokens_.end(),
                  [](const AddedToken& lhs, const AddedToken& rhs) {
                      return lhs.id < rhs.id;
                  });

        if (config.tokenizer_class_ != "Qwen2Tokenizer") {
            throw TokenizerError("unsupported tokenizer_class '" +
                                 config.tokenizer_class_ + "' (expected Qwen2Tokenizer)");
        }
        if (config.model_max_length_ == 0) {
            throw TokenizerError("model_max_length must be non-zero");
        }
        if (config.add_prefix_space_) {
            throw TokenizerError("add_prefix_space=true is unsupported by this Qwen3 profile");
        }
        if (config.clean_up_tokenization_spaces_) {
            throw TokenizerError(
                "clean_up_tokenization_spaces=true is unsupported by this Qwen3 profile");
        }
        if (config.split_special_tokens_) {
            throw TokenizerError("split_special_tokens=true is unsupported by this Qwen3 profile");
        }
        if (config.errors_ != "replace") {
            throw TokenizerError("unsupported tokenizer decode errors mode '" +
                                 config.errors_ + "' (expected replace)");
        }
        if (config.eos_token_ != std::optional<std::string>("<|im_end|>") ||
            config.pad_token_ != std::optional<std::string>("<|endoftext|>") ||
            config.bos_token_.has_value() || config.unk_token_.has_value() ||
            config.add_bos_token_ || config.add_eos_token_) {
            throw TokenizerError("unsupported special-token or BOS/EOS policy in Qwen3 config");
        }
        if (config.chat_template_.empty()) {
            throw TokenizerError("tokenizer_config is missing a chat template");
        }
        return config;
    } catch (const TokenizerError& error) {
        throw TokenizerError(std::string(source_name) + ": " + error.what(), error.code());
    } catch (const jarvis::model::detail::JsonParseError& error) {
        throw TokenizerError(std::string(source_name) + ": " + error.what());
    }
}

const std::string& TokenizerConfig::tokenizer_class() const noexcept {
    return tokenizer_class_;
}
std::size_t TokenizerConfig::model_max_length() const noexcept { return model_max_length_; }
bool TokenizerConfig::add_bos_token() const noexcept { return add_bos_token_; }
bool TokenizerConfig::add_eos_token() const noexcept { return add_eos_token_; }
bool TokenizerConfig::add_prefix_space() const noexcept { return add_prefix_space_; }
bool TokenizerConfig::clean_up_tokenization_spaces() const noexcept {
    return clean_up_tokenization_spaces_;
}
bool TokenizerConfig::split_special_tokens() const noexcept { return split_special_tokens_; }
const std::string& TokenizerConfig::errors() const noexcept { return errors_; }
const std::optional<std::string>& TokenizerConfig::bos_token() const noexcept {
    return bos_token_;
}
const std::optional<std::string>& TokenizerConfig::eos_token() const noexcept {
    return eos_token_;
}
const std::optional<std::string>& TokenizerConfig::pad_token() const noexcept {
    return pad_token_;
}
const std::optional<std::string>& TokenizerConfig::unk_token() const noexcept {
    return unk_token_;
}
const std::vector<std::string>& TokenizerConfig::additional_special_tokens() const noexcept {
    return additional_special_tokens_;
}
const std::vector<AddedToken>& TokenizerConfig::added_tokens() const noexcept {
    return added_tokens_;
}
const std::string& TokenizerConfig::chat_template() const noexcept { return chat_template_; }

}  // namespace jarvis::tokenizer
