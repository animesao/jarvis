#include "jarvis/tokenizer/incremental_decoder.h"

#include "jarvis/tokenizer/byte_encoder.h"
#include "jarvis/tokenizer/tokenizer_error.h"
#include "jarvis/tokenizer/unicode.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <utility>
#include <vector>

namespace jarvis::tokenizer {
namespace {

bool is_continuation(const std::uint8_t byte) noexcept {
    return (byte & 0xc0U) == 0x80U;
}

std::size_t complete_prefix_length(const std::span<const std::uint8_t> bytes) noexcept {
    std::size_t cursor = 0U;
    while (cursor < bytes.size()) {
        const std::uint8_t first = bytes[cursor];
        if (first <= 0x7fU) {
            ++cursor;
            continue;
        }

        std::size_t expected = 0U;
        if (first >= 0xc2U && first <= 0xdfU) {
            expected = 2U;
        } else if (first >= 0xe0U && first <= 0xefU) {
            expected = 3U;
        } else if (first >= 0xf0U && first <= 0xf4U) {
            expected = 4U;
        } else {
            // An invalid leading byte can be replaced immediately.
            ++cursor;
            continue;
        }

        const std::size_t available = bytes.size() - cursor;
        const std::size_t inspect = std::min(expected, available);
        bool invalid = false;
        std::size_t invalid_prefix_length = 1U;
        for (std::size_t offset = 1U; offset < inspect; ++offset) {
            const std::uint8_t next = bytes[cursor + offset];
            if (!is_continuation(next)) {
                invalid = true;
                invalid_prefix_length = offset;
                break;
            }
            if (offset == 1U &&
                ((first == 0xe0U && next < 0xa0U) ||
                 (first == 0xedU && next >= 0xa0U) ||
                 (first == 0xf0U && next < 0x90U) ||
                 (first == 0xf4U && next >= 0x90U))) {
                invalid = true;
                break;
            }
        }
        if (invalid) {
            // Match decode_utf8_with_replacement: an invalid non-continuation
            // consumes the lead plus any valid continuations before it, while
            // an out-of-range first continuation consumes only the lead.
            cursor += invalid_prefix_length;
            continue;
        }
        if (available < expected) {
            // This is a well-formed prefix of a scalar, so retain it until the
            // next token or the terminal flush supplies the remaining bytes.
            break;
        }
        cursor += expected;
    }
    return cursor;
}

}  // namespace

std::string IncrementalUtf8Decoder::feed(const std::span<const std::uint8_t> bytes) {
    if (finished_) {
        throw std::logic_error("cannot feed a finished incremental UTF-8 decoder");
    }
    std::vector<std::uint8_t> combined;
    combined.reserve(pending_.size() + bytes.size());
    combined.insert(combined.end(), pending_.begin(), pending_.end());
    combined.insert(combined.end(), bytes.begin(), bytes.end());

    const std::size_t complete = complete_prefix_length(combined);
    std::string output = unicode::decode_utf8_with_replacement(
        std::span<const std::uint8_t>(combined.data(), complete));
    pending_.assign(combined.begin() + static_cast<std::ptrdiff_t>(complete), combined.end());
    return output;
}

std::string IncrementalUtf8Decoder::flush_pending() {
    std::string output = unicode::decode_utf8_with_replacement(pending_);
    pending_.clear();
    return output;
}

std::string IncrementalUtf8Decoder::flush_incomplete() {
    if (finished_) {
        throw std::logic_error("cannot flush a finished incremental UTF-8 decoder");
    }
    return flush_pending();
}

std::string IncrementalUtf8Decoder::finish() {
    if (finished_) {
        return {};
    }
    finished_ = true;
    return flush_pending();
}

Qwen3IncrementalDecoder::Qwen3IncrementalDecoder(
    const Qwen3Tokenizer& tokenizer,
    const bool skip_special_tokens) noexcept
    : tokenizer_(tokenizer), skip_special_tokens_(skip_special_tokens) {}

std::string Qwen3IncrementalDecoder::push(const std::uint32_t token_id) {
    if (finished_) {
        throw std::logic_error("cannot push a token into a finished Qwen3 decoder");
    }
    if (token_id < tokenizer_.base_vocab_size()) {
        const std::string_view spelling = tokenizer_.token_for_id(token_id);
        const std::vector<std::uint8_t> bytes = ByteEncoder::decode(spelling);
        return utf8_.feed(bytes);
    }

    const AddedToken* added = tokenizer_.added_tokens().find_by_id(token_id);
    if (added == nullptr) {
        // token_for_id supplies the stable typed unknown-token diagnostic.
        (void)tokenizer_.token_for_id(token_id);
        throw TokenizerError("unreachable Qwen3 token lookup state",
                             TokenizerErrorCode::unknown_token);
    }
    std::string output = utf8_.flush_incomplete();
    if (!skip_special_tokens_ || !added->special) {
        output.append(added->content);
    }
    return output;
}

std::string Qwen3IncrementalDecoder::finish() {
    if (finished_) {
        return {};
    }
    finished_ = true;
    return utf8_.finish();
}

}  // namespace jarvis::tokenizer
