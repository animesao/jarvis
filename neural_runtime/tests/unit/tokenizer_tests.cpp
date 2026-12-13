#include "jarvis/tokenizer/bpe.h"
#include "jarvis/tokenizer/byte_encoder.h"
#include "jarvis/tokenizer/incremental_decoder.h"
#include "jarvis/tokenizer/pre_tokenizer.h"
#include "jarvis/tokenizer/special_tokens.h"
#include "jarvis/tokenizer/tokenizer_config.h"
#include "jarvis/tokenizer/tokenizer_error.h"
#include "jarvis/tokenizer/unicode.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <limits>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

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

template <typename Function>
void expect_tokenizer_error(Function&& function,
                            const jarvis::tokenizer::TokenizerErrorCode code,
                            const std::string_view description) {
    try {
        function();
        std::cerr << "Expected TokenizerError: " << description << '\n';
        ++failures;
    } catch (const jarvis::tokenizer::TokenizerError& error) {
        CHECK(error.code() == code);
    } catch (const std::exception& error) {
        std::cerr << "Wrong exception for " << description << ": " << error.what() << '\n';
        ++failures;
    }
}

void test_unicode_and_byte_encoder() {
    using namespace jarvis::tokenizer;
    using namespace jarvis::tokenizer::unicode;

    CHECK(database_version() == "14.0.0");
    CHECK(is_valid_utf8("Привет 🌍"));
    CHECK(!is_valid_utf8(std::string_view("\xc0\xaf", 2)));
    CHECK(is_letter(0x0416U));
    CHECK(is_number(0x0665U));
    CHECK(is_mark(0x0301U));
    CHECK(is_whitespace(0x3000U));
    CHECK(!is_whitespace(0xfeffU));

    CHECK(normalize_nfc("Cafe\xcc\x81") == "Caf\xc3\xa9");
    CHECK(normalize_nfc("A\xcc\x8a") == "\xc3\x85");
    CHECK(normalize_nfc("\xe1\x84\x80\xe1\x85\xa1") == "\xea\xb0\x80");
    CHECK(normalize_nfc("\xef\xac\x83") == "\xef\xac\x83");  // NFC is not NFKC.
    expect_tokenizer_error(
        [] { (void)normalize_nfc(std::string_view("\xed\xa0\x80", 3)); },
        TokenizerErrorCode::invalid_utf8,
        "NFC rejects invalid UTF-8 input");

    std::string raw_bytes;
    raw_bytes.reserve(256);
    for (unsigned int value = 0; value < 256U; ++value) {
        raw_bytes.push_back(static_cast<char>(value));
    }
    const std::string encoded = ByteEncoder::encode(raw_bytes);
    const std::vector<std::uint8_t> decoded = ByteEncoder::decode(encoded);
    CHECK(decoded.size() == 256U);
    for (std::size_t index = 0; index < decoded.size(); ++index) {
        CHECK(decoded[index] == static_cast<std::uint8_t>(index));
    }
    std::vector<std::uint8_t> seen(0x110000U, 0U);
    for (unsigned int value = 0; value < 256U; ++value) {
        const std::uint32_t code_point = ByteEncoder::code_point_for_byte(
            static_cast<std::uint8_t>(value));
        CHECK(code_point < seen.size());
        CHECK(seen[code_point] == 0U);
        seen[code_point] = 1U;
        CHECK(ByteEncoder::byte_for_code_point(code_point) ==
              std::optional<std::uint8_t>(static_cast<std::uint8_t>(value)));
    }
    const std::array<std::uint8_t, 3> ill_formed_bytes{{0xe2U, 0x28U, 0xa1U}};
    CHECK(decode_utf8_with_replacement(ill_formed_bytes) ==
          "\xef\xbf\xbd(\xef\xbf\xbd");
}

void test_incremental_utf8_decoder() {
    using jarvis::tokenizer::IncrementalUtf8Decoder;
    using jarvis::tokenizer::unicode::decode_utf8_with_replacement;

    const std::vector<std::vector<std::uint8_t>> samples{
        {},
        {'H', 'i', ' ', 0xf0U, 0x9fU, 0x8cU, 0x8dU, '!'},
        {0xe2U, 0x28U, 0xa1U},
        {0xe2U, 0x82U, 0x28U, 0xa1U},
        {0xf0U, 0x90U, 0x80U, 0x28U},
        {0xe2U, 0x82U},
        {0xe0U, 0x80U, 0x80U},
        {0xf0U, 0x90U, 0x80U},
        {0xffU, ' ', 0xc3U, 0xa9U},
    };
    for (const auto& bytes : samples) {
        const std::string expected = decode_utf8_with_replacement(bytes);
        const std::size_t split_count = bytes.empty() ? 0U : bytes.size() - 1U;
        const std::size_t partitions = static_cast<std::size_t>(1U) << split_count;
        for (std::size_t mask = 0U; mask < partitions; ++mask) {
            IncrementalUtf8Decoder decoder;
            std::string actual;
            const std::span<const std::uint8_t> view(bytes);
            std::size_t begin = 0U;
            for (std::size_t boundary = 1U; boundary <= bytes.size(); ++boundary) {
                const bool split = boundary == bytes.size() ||
                    ((mask & (static_cast<std::size_t>(1U) << (boundary - 1U))) != 0U);
                if (!split) {
                    continue;
                }
                actual.append(decoder.feed(view.subspan(begin, boundary - begin)));
                begin = boundary;
            }
            actual.append(decoder.finish());
            CHECK(actual == expected);
            CHECK(decoder.finish().empty());
        }
    }

    IncrementalUtf8Decoder flushed;
    const std::array<std::uint8_t, 1> incomplete{{0xe2U}};
    CHECK(flushed.feed(incomplete).empty());
    CHECK(flushed.flush_incomplete() == "\xef\xbf\xbd");
    const std::array<std::uint8_t, 1> punctuation{{'!'}};
    CHECK(flushed.feed(punctuation) == "!");
    CHECK(flushed.finish().empty());
}

void test_qwen3_pre_tokenizer() {
    using jarvis::tokenizer::qwen3_pre_tokenize;

    CHECK(qwen3_pre_tokenize("").empty());
    CHECK(qwen3_pre_tokenize("Hello, world!") ==
          std::vector<std::string>({"Hello", ",", " world", "!"}));
    CHECK(qwen3_pre_tokenize("I'm we're THEY'RE she'd") ==
          std::vector<std::string>({"I", "'m", " we", "'re", " THEY", "'RE", " she", "'d"}));
    CHECK(qwen3_pre_tokenize("  !?abc") ==
          std::vector<std::string>({" ", " !?", "abc"}));
    CHECK(qwen3_pre_tokenize("\r\n\r\nfoo") ==
          std::vector<std::string>({"\r\n\r\n", "foo"}));
    CHECK(qwen3_pre_tokenize("foo\n\tbar") ==
          std::vector<std::string>({"foo", "\n", "\tbar"}));
    CHECK(qwen3_pre_tokenize("1,234.56") ==
          std::vector<std::string>({"1", ",", "2", "3", "4", ".", "5", "6"}));
    CHECK(qwen3_pre_tokenize("你好，世界。") ==
          std::vector<std::string>({"你好", "，世界", "。"}));
}

void test_ranked_bpe() {
    using namespace jarvis::tokenizer;

    const std::vector<std::string> tokens{"a", "b", "c", "ab", "bc", "abc"};
    const std::unordered_map<std::string, std::uint32_t> ids{
        {"a", 0U}, {"b", 1U}, {"c", 2U}, {"ab", 3U}, {"bc", 4U}, {"abc", 5U}};
    const auto lookup = [&ids](const std::string_view token)
        -> std::optional<std::uint32_t> {
        const auto found = ids.find(std::string(token));
        return found == ids.end() ? std::nullopt : std::optional(found->second);
    };

    const std::array<BpeMergeSpec, 3> left_first{{
        {"a", "b"}, {"b", "c"}, {"ab", "c"}}};
    Bpe bpe = Bpe::compile(left_first, tokens, lookup);
    CHECK(bpe.merge_count() == 3U);
    CHECK(bpe.apply(std::array<std::uint32_t, 3>{0U, 1U, 2U}) ==
          std::vector<std::uint32_t>({5U}));
    CHECK(bpe.apply(std::array<std::uint32_t, 2>{0U, 2U}) ==
          std::vector<std::uint32_t>({0U, 2U}));

    const std::array<BpeMergeSpec, 3> right_first{{
        {"b", "c"}, {"a", "b"}, {"a", "bc"}}};
    Bpe reversed = Bpe::compile(right_first, tokens, lookup);
    CHECK(reversed.apply(std::array<std::uint32_t, 3>{0U, 1U, 2U}) ==
          std::vector<std::uint32_t>({5U}));

    expect_tokenizer_error(
        [&] {
            const std::array<BpeMergeSpec, 1> bad{{{"a", "missing"}}};
            (void)Bpe::compile(bad, tokens, lookup);
        },
        TokenizerErrorCode::invalid_data,
        "BPE merge symbols must exist in the vocabulary");
}

void test_added_token_metadata_and_matching() {
    using namespace jarvis::tokenizer;

    std::vector<AddedToken> entries{
        {10U, "<S>", false, false, false, false, true},
        {11U, "foo", true, false, false, false, false},
        {12U, "<L>", false, true, true, false, false},
        {13U, "e\xcc\x81", false, false, false, true, false},
    };
    SpecialTokens tokens(entries);
    CHECK(tokens.entries().size() == 4U);
    CHECK(tokens.entries()[2].lstrip);
    CHECK(tokens.entries()[2].rstrip);
    CHECK(tokens.entries()[3].normalized);
    CHECK(tokens.entries()[0].special);
    CHECK(!tokens.entries()[1].special);
    CHECK(tokens.is_special(10U));
    CHECK(!tokens.is_special(11U));
    CHECK(tokens.find_by_id(12U)->content == "<L>");

    const auto special_match = tokens.find_next("x <S> y", 0U, false);
    CHECK(special_match.has_value());
    if (special_match) {
        CHECK(special_match->begin == 2U);
        CHECK(special_match->end == 5U);
        CHECK(special_match->token->id == 10U);
    }
    CHECK(!tokens.find_next("xfoo fooa", 0U, false).has_value());
    const auto word_match = tokens.find_next("(foo)!", 0U, false);
    CHECK(word_match.has_value());
    if (word_match) {
        CHECK(word_match->token->id == 11U);
    }
    const auto strip_match = tokens.find_next("  <L> \nX", 0U, false);
    CHECK(strip_match.has_value());
    if (strip_match) {
        CHECK(strip_match->begin == 0U);
        CHECK(strip_match->end == 7U);
        CHECK(strip_match->token->id == 12U);
    }
    const auto normalized_match = tokens.find_next("\xc3\xa9", 0U, true);
    CHECK(normalized_match.has_value());
    if (normalized_match) {
        CHECK(normalized_match->token->id == 13U);
    }
    CHECK(!tokens.find_next("e\xcc\x81", 0U, false).has_value());
    expect_tokenizer_error(
        [&] { (void)tokens.find_next(std::string_view("\xc0\xaf", 2U), 0U, false); },
        TokenizerErrorCode::invalid_utf8,
        "added-token matcher rejects invalid UTF-8");
}

const std::string kMinimalTokenizerConfig = R"json({
  "tokenizer_class": "Qwen2Tokenizer",
  "model_max_length": 131072,
  "add_bos_token": false,
  "add_prefix_space": false,
  "clean_up_tokenization_spaces": false,
  "split_special_tokens": false,
  "errors": "replace",
  "bos_token": null,
  "eos_token": "<|im_end|>",
  "pad_token": "<|endoftext|>",
  "unk_token": null,
  "additional_special_tokens": [],
  "added_tokens_decoder": {},
  "chat_template": "pinned-template-placeholder"
})json";

void test_tokenizer_config_parsing() {
    using namespace jarvis::tokenizer;
    const TokenizerConfig config = TokenizerConfig::parse(kMinimalTokenizerConfig);
    CHECK(config.tokenizer_class() == "Qwen2Tokenizer");
    CHECK(config.model_max_length() == 131072U);
    CHECK(!config.add_bos_token());
    CHECK(!config.add_eos_token());
    CHECK(config.errors() == "replace");
    CHECK(config.chat_template() == "pinned-template-placeholder");

    const std::string with_metadata = R"json({
      "tokenizer_class":"Qwen2Tokenizer","model_max_length":32,
      "add_bos_token":false,"add_prefix_space":false,
      "clean_up_tokenization_spaces":false,"split_special_tokens":false,
      "errors":"replace","bos_token":null,"eos_token":"<|im_end|>",
      "pad_token":"<|endoftext|>","unk_token":null,
      "additional_special_tokens":[],
      "added_tokens_decoder":{"200":{"content":"<x>","single_word":true,
        "lstrip":true,"rstrip":false,"normalized":true,"special":false}},
      "chat_template":"template"
    })json";
    const TokenizerConfig metadata = TokenizerConfig::parse(with_metadata);
    CHECK(metadata.added_tokens().size() == 1U);
    CHECK(metadata.added_tokens()[0].single_word);
    CHECK(metadata.added_tokens()[0].lstrip);
    CHECK(!metadata.added_tokens()[0].rstrip);
    CHECK(metadata.added_tokens()[0].normalized);
    CHECK(!metadata.added_tokens()[0].special);

    expect_tokenizer_error(
        [] { (void)TokenizerConfig::parse("{\"tokenizer_class\":"); },
        TokenizerErrorCode::invalid_data,
        "malformed tokenizer_config is rejected");
    expect_tokenizer_error(
        [] { (void)TokenizerConfig::parse(std::string(1024U * 1024U + 1U, ' ')); },
        TokenizerErrorCode::size_limit,
        "oversized tokenizer_config is rejected before JSON parsing");
}

}  // namespace

int main() {
    test_unicode_and_byte_encoder();
    test_incremental_utf8_decoder();
    test_qwen3_pre_tokenizer();
    test_ranked_bpe();
    test_added_token_metadata_and_matching();
    test_tokenizer_config_parsing();
    if (failures != 0) {
        std::cerr << failures << " tokenizer unit test(s) failed\n";
        return 1;
    }
    std::cout << "All tokenizer unit tests passed.\n";
    return 0;
}
