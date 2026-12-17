#pragma once

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace jarvis::api {

struct StopSequenceAppendResult final {
    std::string text;
    bool matched{false};
};

// Incrementally withholds only the suffix that may still become a configured
// stop sequence. A complete match suppresses the stop bytes and all later text.
// Inputs and stop sequences are UTF-8; matching is byte-exact, which preserves
// Unicode semantics because valid UTF-8 stop strings cannot start mid-codepoint.
class StopSequenceFilter final {
  public:
    explicit StopSequenceFilter(std::vector<std::string> stop_sequences)
        : stop_sequences_(std::move(stop_sequences)) {
        for (const std::string &sequence : stop_sequences_) {
            if (sequence.empty()) {
                throw std::invalid_argument("stop sequences must not be empty");
            }
        }
    }

    [[nodiscard]] StopSequenceAppendResult append(std::string_view text) {
        if (matched_) {
            return {{}, true};
        }
        if (stop_sequences_.empty()) {
            return {std::string(text), false};
        }

        pending_.append(text);
        std::size_t earliest_match = std::string::npos;
        for (const std::string &sequence : stop_sequences_) {
            const std::size_t position = pending_.find(sequence);
            if (position != std::string::npos && position < earliest_match) {
                earliest_match = position;
            }
        }
        if (earliest_match != std::string::npos) {
            std::string safe_text = pending_.substr(0U, earliest_match);
            pending_.clear();
            matched_ = true;
            return {std::move(safe_text), true};
        }

        const std::size_t retained = longest_suffix_that_is_stop_prefix();
        const std::size_t safe_bytes = pending_.size() - retained;
        std::string safe_text = pending_.substr(0U, safe_bytes);
        pending_.erase(0U, safe_bytes);
        return {std::move(safe_text), false};
    }

    // At natural end-of-stream an incomplete stop prefix is ordinary output.
    [[nodiscard]] std::string finish() {
        if (matched_) {
            pending_.clear();
            return {};
        }
        std::string result;
        result.swap(pending_);
        return result;
    }

    [[nodiscard]] bool matched() const noexcept { return matched_; }

  private:
    [[nodiscard]] std::size_t longest_suffix_that_is_stop_prefix() const noexcept {
        std::size_t longest = 0U;
        for (const std::string &sequence : stop_sequences_) {
            const std::size_t maximum = std::min(pending_.size(), sequence.size() - 1U);
            for (std::size_t length = maximum; length > longest; --length) {
                if (pending_.compare(pending_.size() - length, length,
                                     sequence.data(), length) == 0) {
                    longest = length;
                    break;
                }
            }
        }
        return longest;
    }

    std::vector<std::string> stop_sequences_;
    std::string pending_;
    bool matched_{false};
};

}  // namespace jarvis::api
