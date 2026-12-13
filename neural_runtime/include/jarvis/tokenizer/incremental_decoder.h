#pragma once

#include "jarvis/api/export.h"
#include "jarvis/tokenizer/qwen3_tokenizer.h"

#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace jarvis::tokenizer {

// Incremental UTF-8 replacement decoder for byte streams split at arbitrary
// boundaries. Only a potentially incomplete trailing scalar is retained; all
// complete or irrecoverably invalid prefixes are emitted immediately.
class JARVIS_NATIVE_API IncrementalUtf8Decoder final {
public:
    [[nodiscard]] std::string feed(std::span<const std::uint8_t> bytes);
    // Flush a token boundary without closing the decoder. Any incomplete UTF-8
    // sequence is emitted using U+FFFD, matching the pinned tokenizer's
    // errors="replace" behavior.
    [[nodiscard]] std::string flush_incomplete();
    [[nodiscard]] std::string finish();

private:
    [[nodiscard]] std::string flush_pending();

    std::vector<std::uint8_t> pending_;
    bool finished_{false};
};

// Stateful Qwen3 token decoder used by one-shot decoding, the native text
// stream, and the C ABI. Bytes for one Unicode scalar may span any number of
// BPE tokens; added-token boundaries flush malformed/incomplete bytes exactly
// as the pinned Qwen2Tokenizer slow decoder does.
class JARVIS_NATIVE_API Qwen3IncrementalDecoder final {
public:
    explicit Qwen3IncrementalDecoder(const Qwen3Tokenizer& tokenizer,
                                     bool skip_special_tokens = false) noexcept;

    [[nodiscard]] std::string push(std::uint32_t token_id);
    [[nodiscard]] std::string finish();

private:
    const Qwen3Tokenizer& tokenizer_;
    IncrementalUtf8Decoder utf8_;
    bool skip_special_tokens_{false};
    bool finished_{false};
};

}  // namespace jarvis::tokenizer
