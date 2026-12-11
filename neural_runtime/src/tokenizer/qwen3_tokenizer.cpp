#include "jarvis/tokenizer/qwen3_tokenizer.h"

#include "../model/json_parser.h"
#include "jarvis/tokenizer/byte_encoder.h"
#include "jarvis/tokenizer/pre_tokenizer.h"
#include "jarvis/tokenizer/tokenizer_error.h"
#include "jarvis/tokenizer/unicode.h"
#include "sha256.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <system_error>
#include <unordered_set>
#include <utility>
#include <vector>

namespace jarvis::tokenizer {
namespace {

constexpr std::size_t kExpectedBaseVocabularySize = 151643U;
constexpr std::size_t kExpectedAddedTokenCount = 26U;
constexpr std::size_t kExpectedMergeCount = 151387U;
constexpr std::size_t kMaxTokenizerJsonBytes = 16U * 1024U * 1024U;
constexpr std::size_t kMaxTokenizerConfigBytes = 1U * 1024U * 1024U;
constexpr std::size_t kMaxVocabJsonBytes = 4U * 1024U * 1024U;
constexpr std::size_t kMaxMergesBytes = 2U * 1024U * 1024U;
constexpr std::string_view kPinnedRevision =
    "c1899de289a04d12100db370d81485cdf75e47ca";
constexpr std::string_view kPinnedPreTokenizerRegex =
    "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}|"
    " ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";

struct PinnedFile final {
    const char* name;
    std::size_t size;
    const char* sha256;
    std::size_t limit;
};

constexpr PinnedFile kTokenizerJson{
    "tokenizer.json", 11422654U,
    "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4",
    kMaxTokenizerJsonBytes};
constexpr PinnedFile kTokenizerConfig{
    "tokenizer_config.json", 9732U,
    "d5d09f07b48c3086c508b30d1c9114bd1189145b74e982a265350c923acd8101",
    kMaxTokenizerConfigBytes};
constexpr PinnedFile kVocabJson{
    "vocab.json", 2776833U,
    "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910",
    kMaxVocabJsonBytes};
constexpr PinnedFile kMergesTxt{
    "merges.txt", 1671853U,
    "8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5",
    kMaxMergesBytes};

using JsonValue = jarvis::model::detail::JsonValue;
using JsonObject = JsonValue::Object;
using JsonArray = JsonValue::Array;

[[noreturn]] void invalid_profile(const std::string& message) {
    throw TokenizerError(message, TokenizerErrorCode::unsupported_profile);
}

const JsonValue& required(const JsonObject& object,
                          const char* key,
                          const std::string_view context) {
    const auto found = object.find(key);
    if (found == object.end()) {
        throw TokenizerError(std::string(context) + " is missing field '" + key + "'");
    }
    return found->second;
}

const JsonObject& object_value(const JsonValue& value, const std::string_view context) {
    return jarvis::model::detail::as_object(value, std::string(context).c_str());
}

const JsonArray& array_value(const JsonValue& value, const std::string_view context) {
    return jarvis::model::detail::as_array(value, std::string(context).c_str());
}

const std::string& string_value(const JsonValue& value, const std::string_view context) {
    return jarvis::model::detail::as_string(value, std::string(context).c_str());
}

bool bool_value(const JsonValue& value, const std::string_view context) {
    return jarvis::model::detail::as_bool(value, std::string(context).c_str());
}

std::uint64_t unsigned_value(const JsonValue& value, const std::string_view context) {
    return jarvis::model::detail::as_u64(value, std::string(context).c_str());
}

void expect_string(const JsonObject& object,
                   const char* key,
                   const std::string_view expected,
                   const std::string_view context) {
    const std::string& actual = string_value(required(object, key, context), context);
    if (actual != expected) {
        invalid_profile(std::string(context) + " has unsupported '" + key + "'");
    }
}

void expect_false(const JsonObject& object,
                  const char* key,
                  const std::string_view context) {
    if (bool_value(required(object, key, context), context)) {
        invalid_profile(std::string(context) + " requires '" + key + "' to be false");
    }
}

void expect_null(const JsonObject& object,
                 const char* key,
                 const std::string_view context) {
    if (!std::holds_alternative<std::nullptr_t>(required(object, key, context).value)) {
        invalid_profile(std::string(context) + " requires '" + key + "' to be null");
    }
}

void verify_byte_level(const JsonValue& value, const std::string_view context) {
    const JsonObject& object = object_value(value, context);
    expect_string(object, "type", "ByteLevel", context);
    expect_false(object, "add_prefix_space", context);
    expect_false(object, "trim_offsets", context);
    expect_false(object, "use_regex", context);
    if (object.size() != 4U) {
        invalid_profile(std::string(context) + " has unexpected ByteLevel settings");
    }
}

std::uint32_t to_u32(const std::uint64_t value, const std::string_view context) {
    if (value > std::numeric_limits<std::uint32_t>::max()) {
        throw TokenizerError(std::string(context) + " exceeds uint32 token-ID range");
    }
    return static_cast<std::uint32_t>(value);
}

AddedToken parse_added_token(const JsonValue& value, const std::string_view context) {
    const JsonObject& object = object_value(value, context);
    AddedToken token;
    token.id = to_u32(unsigned_value(required(object, "id", context), context), context);
    token.content = string_value(required(object, "content", context), context);
    token.single_word = bool_value(required(object, "single_word", context), context);
    token.lstrip = bool_value(required(object, "lstrip", context), context);
    token.rstrip = bool_value(required(object, "rstrip", context), context);
    token.normalized = bool_value(required(object, "normalized", context), context);
    token.special = bool_value(required(object, "special", context), context);
    if (object.size() != 7U) {
        invalid_profile(std::string(context) + " contains unexpected added-token metadata");
    }
    if (token.content.empty() || !unicode::is_valid_utf8(token.content)) {
        throw TokenizerError(std::string(context) + " has empty or invalid UTF-8 spelling",
                             token.content.empty() ? TokenizerErrorCode::invalid_data
                                                   : TokenizerErrorCode::invalid_utf8);
    }
    return token;
}

std::vector<std::string> load_vocab(const JsonValue& vocab_value,
                                    std::unordered_map<std::string, std::uint32_t>& token_to_id) {
    const JsonObject& vocab = object_value(vocab_value, "tokenizer.json model.vocab");
    if (vocab.size() != kExpectedBaseVocabularySize) {
        invalid_profile("pinned Qwen3 model vocabulary must contain exactly 151643 entries");
    }
    std::vector<std::string> id_to_token(kExpectedBaseVocabularySize);
    std::vector<bool> seen(kExpectedBaseVocabularySize, false);
    token_to_id.reserve(kExpectedBaseVocabularySize + kExpectedAddedTokenCount);
    for (const auto& [token, raw_id] : vocab) {
        if (token.empty() || !unicode::is_valid_utf8(token)) {
            throw TokenizerError("tokenizer vocabulary contains an empty or invalid UTF-8 token",
                                 token.empty() ? TokenizerErrorCode::invalid_data
                                               : TokenizerErrorCode::invalid_utf8);
        }
        const std::uint32_t id = to_u32(
            unsigned_value(raw_id, "tokenizer.json model.vocab token ID"),
            "tokenizer.json model.vocab token ID");
        if (id >= id_to_token.size() || seen[id]) {
            throw TokenizerError("tokenizer model vocabulary IDs are not a contiguous unique range");
        }
        seen[id] = true;
        id_to_token[id] = token;
        if (!token_to_id.emplace(token, id).second) {
            throw TokenizerError("tokenizer model vocabulary contains duplicate token spellings");
        }
    }
    if (std::find(seen.begin(), seen.end(), false) != seen.end()) {
        throw TokenizerError("tokenizer model vocabulary has a missing token ID");
    }
    return id_to_token;
}

void validate_tokenizer_structure(const JsonObject& root) {
    expect_string(root, "version", "1.0", "tokenizer.json");
    expect_null(root, "truncation", "tokenizer.json");
    expect_null(root, "padding", "tokenizer.json");

    const JsonObject& normalizer = object_value(
        required(root, "normalizer", "tokenizer.json"), "tokenizer.json normalizer");
    expect_string(normalizer, "type", "NFC", "tokenizer.json normalizer");
    if (normalizer.size() != 1U) {
        invalid_profile("tokenizer.json NFC normalizer has unexpected settings");
    }

    const JsonObject& pre_tokenizer = object_value(
        required(root, "pre_tokenizer", "tokenizer.json"), "tokenizer.json pre_tokenizer");
    expect_string(pre_tokenizer, "type", "Sequence", "tokenizer.json pre_tokenizer");
    const JsonArray& sequence = array_value(
        required(pre_tokenizer, "pretokenizers", "tokenizer.json pre_tokenizer"),
        "tokenizer.json pre_tokenizer sequence");
    if (pre_tokenizer.size() != 2U || sequence.size() != 2U) {
        invalid_profile("Qwen3 pre-tokenizer must be the pinned Split + ByteLevel sequence");
    }
    const JsonObject& split = object_value(sequence[0], "Qwen3 Split pre-tokenizer");
    expect_string(split, "type", "Split", "Qwen3 Split pre-tokenizer");
    const JsonObject& pattern = object_value(
        required(split, "pattern", "Qwen3 Split pre-tokenizer"),
        "Qwen3 Split regex pattern");
    if (pattern.size() != 1U) {
        invalid_profile("Qwen3 Split pre-tokenizer must use the pinned regex pattern");
    }
    expect_string(pattern, "Regex", kPinnedPreTokenizerRegex,
                  "Qwen3 Split regex pattern");
    expect_string(split, "behavior", "Isolated", "Qwen3 Split pre-tokenizer");
    expect_false(split, "invert", "Qwen3 Split pre-tokenizer");
    if (split.size() != 4U) {
        invalid_profile("Qwen3 Split pre-tokenizer has unexpected settings");
    }
    verify_byte_level(sequence[1], "Qwen3 byte-level pre-tokenizer");
    verify_byte_level(required(root, "post_processor", "tokenizer.json"),
                      "tokenizer.json post_processor");
    verify_byte_level(required(root, "decoder", "tokenizer.json"),
                      "tokenizer.json decoder");

    const JsonObject& model = object_value(
        required(root, "model", "tokenizer.json"), "tokenizer.json model");
    expect_string(model, "type", "BPE", "tokenizer.json model");
    expect_null(model, "dropout", "tokenizer.json model");
    expect_null(model, "unk_token", "tokenizer.json model");
    expect_string(model, "continuing_subword_prefix", "", "tokenizer.json model");
    expect_string(model, "end_of_word_suffix", "", "tokenizer.json model");
    expect_false(model, "fuse_unk", "tokenizer.json model");
    expect_false(model, "byte_fallback", "tokenizer.json model");
    expect_false(model, "ignore_merges", "tokenizer.json model");
    if (model.size() != 10U) {
        invalid_profile("tokenizer.json BPE model has unexpected settings");
    }
}

void validate_auxiliary_vocab(
    const std::string_view json,
    const std::unordered_map<std::string, std::uint32_t>& expected_vocab) {
    JsonValue root;
    try {
        root = jarvis::model::detail::JsonParser(json).parse();
    } catch (const jarvis::model::detail::JsonParseError& error) {
        throw TokenizerError(std::string("vocab.json: ") + error.what());
    }
    const JsonObject& vocab = object_value(root, "vocab.json");
    if (vocab.size() != kExpectedBaseVocabularySize) {
        invalid_profile("vocab.json entry count differs from tokenizer.json model.vocab");
    }
    for (const auto& [token, raw_id] : vocab) {
        const auto found = expected_vocab.find(token);
        if (found == expected_vocab.end() || found->second >= kExpectedBaseVocabularySize ||
            raw_id.value.index() != 2U ||
            std::get<std::uint64_t>(raw_id.value) != found->second) {
            invalid_profile("vocab.json differs from tokenizer.json model.vocab");
        }
    }
}

std::vector<BpeMergeSpec> parse_merges(const JsonValue& merge_value) {
    const JsonArray& merge_array = array_value(merge_value, "tokenizer.json model.merges");
    if (merge_array.size() != kExpectedMergeCount) {
        invalid_profile("pinned Qwen3 BPE rank table must contain exactly 151387 merges");
    }
    std::vector<BpeMergeSpec> merges;
    merges.reserve(merge_array.size());
    for (const JsonValue& entry_value : merge_array) {
        const JsonArray& pair = array_value(entry_value, "Qwen3 BPE merge entry");
        if (pair.size() != 2U) {
            throw TokenizerError("Qwen3 BPE merge entry must contain exactly two strings");
        }
        const std::string& left = string_value(pair[0], "Qwen3 BPE merge left symbol");
        const std::string& right = string_value(pair[1], "Qwen3 BPE merge right symbol");
        if (left.empty() || right.empty()) {
            throw TokenizerError("Qwen3 BPE merge contains an empty symbol");
        }
        merges.push_back(BpeMergeSpec{left, right});
    }
    return merges;
}

void validate_merges_text(const std::string_view text,
                          const std::span<const BpeMergeSpec> expected) {
    std::istringstream input{std::string(text)};
    std::string line;
    if (!std::getline(input, line) || line != "#version: 0.2") {
        invalid_profile("merges.txt has an unexpected header");
    }
    std::size_t rank = 0;
    while (std::getline(input, line)) {
        if (line.empty() || line.back() == '\r') {
            throw TokenizerError("merges.txt contains a blank line or non-pinned line ending");
        }
        const std::size_t separator = line.find(' ');
        if (separator == std::string::npos || separator == 0U ||
            separator + 1U == line.size() || line.find(' ', separator + 1U) != std::string::npos) {
            throw TokenizerError("merges.txt contains a malformed BPE pair");
        }
        if (rank >= expected.size() ||
            line.compare(0, separator, expected[rank].left) != 0 ||
            line.compare(separator + 1U, std::string::npos, expected[rank].right) != 0) {
            invalid_profile("merges.txt rank order differs from tokenizer.json model.merges");
        }
        ++rank;
    }
    if (rank != expected.size()) {
        invalid_profile("merges.txt merge count differs from tokenizer.json model.merges");
    }
}

void validate_added_tokens(const JsonObject& root,
                           const TokenizerConfig& config,
                           std::unordered_map<std::string, std::uint32_t>& token_to_id) {
    const JsonArray& json_tokens = array_value(
        required(root, "added_tokens", "tokenizer.json"), "tokenizer.json added_tokens");
    if (json_tokens.size() != kExpectedAddedTokenCount ||
        config.added_tokens().size() != kExpectedAddedTokenCount) {
        invalid_profile("pinned Qwen3 added-token table must contain exactly 26 entries");
    }

    std::vector<AddedToken> parsed;
    parsed.reserve(json_tokens.size());
    std::unordered_set<std::uint32_t> ids;
    std::unordered_set<std::string> spellings;
    ids.reserve(json_tokens.size());
    spellings.reserve(json_tokens.size());
    for (const JsonValue& value : json_tokens) {
        AddedToken token = parse_added_token(value, "tokenizer.json added token");
        if (!ids.insert(token.id).second || !spellings.insert(token.content).second) {
            throw TokenizerError("tokenizer.json added-token table has duplicate IDs or spellings");
        }
        if (token.id < kExpectedBaseVocabularySize) {
            invalid_profile("Qwen3 added-token ID overlaps the base vocabulary");
        }
        const auto config_token = std::find_if(
            config.added_tokens().begin(), config.added_tokens().end(),
            [&token](const AddedToken& candidate) { return candidate.id == token.id; });
        if (config_token == config.added_tokens().end() ||
            config_token->content != token.content ||
            config_token->single_word != token.single_word ||
            config_token->lstrip != token.lstrip ||
            config_token->rstrip != token.rstrip ||
            config_token->normalized != token.normalized ||
            config_token->special != token.special) {
            invalid_profile("tokenizer_config.json and tokenizer.json added-token metadata differ");
        }
        if (!token_to_id.emplace(token.content, token.id).second) {
            throw TokenizerError("added-token spelling collides with the base vocabulary");
        }
        parsed.push_back(std::move(token));
    }

    for (const std::string& special : config.additional_special_tokens()) {
        const auto found = std::find_if(parsed.begin(), parsed.end(),
            [&special](const AddedToken& token) { return token.content == special; });
        if (found == parsed.end() || !found->special) {
            invalid_profile("additional_special_tokens does not match added-token special flags");
        }
    }
}

std::string read_pinned_file(const std::filesystem::path& path,
                             const PinnedFile& pinned) {
    std::error_code error;
    const std::uintmax_t actual_size = std::filesystem::file_size(path, error);
    if (error) {
        throw TokenizerError("cannot stat tokenizer asset '" + path.string() + "': " +
                                 error.message(),
                             TokenizerErrorCode::io_error);
    }
    if (actual_size == 0U || actual_size > pinned.limit ||
        actual_size > static_cast<std::uintmax_t>(std::numeric_limits<std::streamsize>::max())) {
        throw TokenizerError("tokenizer asset '" + path.string() +
                                 "' is empty or exceeds its bounded size limit",
                             TokenizerErrorCode::size_limit);
    }
    if (actual_size != pinned.size) {
        throw TokenizerError("tokenizer asset '" + path.string() + "' has " +
                                 std::to_string(actual_size) + " bytes; pinned " +
                                 std::to_string(pinned.size) + " bytes are required",
                             TokenizerErrorCode::integrity_mismatch);
    }
    std::ifstream input(path, std::ios::binary);
    if (!input) {
        throw TokenizerError("cannot open tokenizer asset '" + path.string() + "'",
                             TokenizerErrorCode::io_error);
    }
    std::string contents(static_cast<std::size_t>(actual_size), '\0');
    input.read(contents.data(), static_cast<std::streamsize>(contents.size()));
    if (input.gcount() != static_cast<std::streamsize>(contents.size())) {
        throw TokenizerError("short read while loading tokenizer asset '" + path.string() + "'",
                             TokenizerErrorCode::io_error);
    }
    const std::string digest = detail::sha256_hex(contents);
    if (digest != pinned.sha256) {
        throw TokenizerError("SHA-256 mismatch for pinned Qwen3 asset '" +
                                 std::string(pinned.name) + "'",
                             TokenizerErrorCode::integrity_mismatch);
    }
    return contents;
}

}  // namespace

Qwen3Tokenizer::Qwen3Tokenizer(
    TokenizerConfig config,
    std::vector<std::string> id_to_token,
    std::unordered_map<std::string, std::uint32_t> token_to_id,
    const std::array<std::uint32_t, 256> byte_token_ids,
    Bpe bpe,
    SpecialTokens added_tokens)
    : config_(std::move(config)),
      id_to_token_(std::move(id_to_token)),
      token_to_id_(std::move(token_to_id)),
      byte_token_ids_(byte_token_ids),
      bpe_(std::move(bpe)),
      added_tokens_(std::move(added_tokens)) {}

std::string_view Qwen3Tokenizer::pinned_revision() noexcept {
    return kPinnedRevision;
}

Qwen3Tokenizer Qwen3Tokenizer::load(const std::filesystem::path& asset_directory) {
    const std::string tokenizer_json = read_pinned_file(
        asset_directory / kTokenizerJson.name, kTokenizerJson);
    const std::string tokenizer_config_json = read_pinned_file(
        asset_directory / kTokenizerConfig.name, kTokenizerConfig);
    const std::string vocab_json = read_pinned_file(
        asset_directory / kVocabJson.name, kVocabJson);
    const std::string merges_txt = read_pinned_file(
        asset_directory / kMergesTxt.name, kMergesTxt);

    TokenizerConfig config = TokenizerConfig::parse(
        tokenizer_config_json, (asset_directory / kTokenizerConfig.name).string());
    std::unordered_map<std::string, std::uint32_t> token_to_id;
    std::vector<std::string> id_to_token;
    Bpe bpe;
    std::vector<AddedToken> parsed_added_tokens;
    try {
        JsonValue root_value = jarvis::model::detail::JsonParser(tokenizer_json).parse();
        const JsonObject& root = object_value(root_value, "tokenizer.json root");
        validate_tokenizer_structure(root);
        const JsonObject& model = object_value(
            required(root, "model", "tokenizer.json"), "tokenizer.json model");
        id_to_token = load_vocab(
            required(model, "vocab", "tokenizer.json model"), token_to_id);
        const std::vector<BpeMergeSpec> merges = parse_merges(
            required(model, "merges", "tokenizer.json model"));
        validate_merges_text(merges_txt, merges);
        validate_added_tokens(root, config, token_to_id);
        validate_auxiliary_vocab(vocab_json, token_to_id);

        const auto lookup = [&token_to_id](const std::string_view token)
            -> std::optional<std::uint32_t> {
            const auto found = token_to_id.find(std::string(token));
            if (found == token_to_id.end()) {
                return std::nullopt;
            }
            return found->second;
        };
        bpe = Bpe::compile(merges, id_to_token, lookup);
        if (bpe.merge_count() != kExpectedMergeCount) {
            invalid_profile("compiled Qwen3 BPE rank table has an unexpected size");
        }

        parsed_added_tokens = config.added_tokens();
    } catch (const TokenizerError&) {
        throw;
    } catch (const jarvis::model::detail::JsonParseError& error) {
        throw TokenizerError(std::string("tokenizer.json: ") + error.what());
    }

    std::array<std::uint32_t, 256> byte_token_ids{};
    for (std::size_t byte = 0; byte < byte_token_ids.size(); ++byte) {
        const std::uint32_t code_point = ByteEncoder::code_point_for_byte(
            static_cast<std::uint8_t>(byte));
        const std::array<std::uint32_t, 1> code_points{{code_point}};
        const std::string spelling = unicode::encode_utf8(code_points);
        const auto found = token_to_id.find(spelling);
        if (found == token_to_id.end() || found->second >= id_to_token.size()) {
            invalid_profile("Qwen3 base vocabulary is missing a byte-alphabet symbol");
        }
        byte_token_ids[byte] = found->second;
    }

    SpecialTokens added_tokens(std::move(parsed_added_tokens));
    return Qwen3Tokenizer(std::move(config), std::move(id_to_token),
                          std::move(token_to_id), byte_token_ids, std::move(bpe),
                          std::move(added_tokens));
}

std::vector<std::uint32_t> Qwen3Tokenizer::encode(const std::string_view text) const {
    if (!unicode::is_valid_utf8(text)) {
        throw TokenizerError("tokenizer input is not valid UTF-8",
                             TokenizerErrorCode::invalid_utf8);
    }
    std::vector<std::uint32_t> output;
    std::size_t cursor = 0;
    while (const auto match = added_tokens_.find_next(text, cursor, false)) {
        encode_normalized_segment(text.substr(cursor, match->begin - cursor), output);
        output.push_back(match->token->id);
        cursor = match->end;
    }
    encode_normalized_segment(text.substr(cursor), output);
    return output;
}

void Qwen3Tokenizer::encode_normalized_segment(
    const std::string_view text,
    std::vector<std::uint32_t>& output) const {
    if (text.empty()) {
        return;
    }
    const std::string normalized = unicode::normalize_nfc(text);
    std::size_t cursor = 0;
    while (const auto match = added_tokens_.find_next(normalized, cursor, true)) {
        encode_ordinary(std::string_view(normalized).substr(
                            cursor, match->begin - cursor),
                        output);
        output.push_back(match->token->id);
        cursor = match->end;
    }
    encode_ordinary(std::string_view(normalized).substr(cursor), output);
}

void Qwen3Tokenizer::encode_ordinary(
    const std::string_view normalized_text,
    std::vector<std::uint32_t>& output) const {
    if (normalized_text.empty()) {
        return;
    }
    for (const std::string& piece : qwen3_pre_tokenize(normalized_text)) {
        std::vector<std::uint32_t> initial;
        initial.reserve(piece.size());
        for (const unsigned char byte : piece) {
            initial.push_back(byte_token_ids_[byte]);
        }
        std::vector<std::uint32_t> merged = bpe_.apply(initial);
        output.insert(output.end(), merged.begin(), merged.end());
    }
}

std::string Qwen3Tokenizer::decode(
    const std::span<const std::uint32_t> token_ids,
    const bool skip_special_tokens) const {
    std::string output;
    std::vector<std::uint8_t> bytes;
    const auto flush_bytes = [&output, &bytes]() {
        output.append(unicode::decode_utf8_with_replacement(bytes));
        bytes.clear();
    };
    for (const std::uint32_t token_id : token_ids) {
        if (token_id < id_to_token_.size()) {
            const std::vector<std::uint8_t> decoded =
                ByteEncoder::decode(id_to_token_[token_id]);
            bytes.insert(bytes.end(), decoded.begin(), decoded.end());
            continue;
        }
        const AddedToken* added = added_tokens_.find_by_id(token_id);
        if (added == nullptr) {
            throw TokenizerError("token ID " + std::to_string(token_id) +
                                     " is outside the pinned Qwen3 vocabulary",
                                 TokenizerErrorCode::unknown_token);
        }
        flush_bytes();
        if (!skip_special_tokens || !added->special) {
            output.append(added->content);
        }
    }
    flush_bytes();
    return output;
}

std::optional<std::uint32_t> Qwen3Tokenizer::id_for_token(
    const std::string_view token) const {
    const auto found = token_to_id_.find(std::string(token));
    if (found == token_to_id_.end()) {
        return std::nullopt;
    }
    return found->second;
}

std::string_view Qwen3Tokenizer::token_for_id(const std::uint32_t token_id) const {
    if (token_id < id_to_token_.size()) {
        return id_to_token_[token_id];
    }
    const AddedToken* added = added_tokens_.find_by_id(token_id);
    if (added == nullptr) {
        throw TokenizerError("token ID " + std::to_string(token_id) +
                                 " is outside the pinned Qwen3 vocabulary",
                             TokenizerErrorCode::unknown_token);
    }
    return added->content;
}

std::size_t Qwen3Tokenizer::base_vocab_size() const noexcept {
    return id_to_token_.size();
}

std::size_t Qwen3Tokenizer::vocab_size() const noexcept {
    return id_to_token_.size() + added_tokens_.entries().size();
}

const TokenizerConfig& Qwen3Tokenizer::config() const noexcept { return config_; }
const SpecialTokens& Qwen3Tokenizer::added_tokens() const noexcept { return added_tokens_; }

}  // namespace jarvis::tokenizer
