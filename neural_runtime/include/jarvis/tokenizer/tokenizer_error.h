#pragma once

#include "jarvis/api/export.h"

#include <stdexcept>
#include <string>
#include <utility>

namespace jarvis::tokenizer {

enum class TokenizerErrorCode {
    invalid_data,
    invalid_utf8,
    io_error,
    size_limit,
    integrity_mismatch,
    unsupported_profile,
    unknown_token,
};

class JARVIS_NATIVE_API TokenizerError final : public std::runtime_error {
public:
    explicit TokenizerError(std::string message,
                            const TokenizerErrorCode code = TokenizerErrorCode::invalid_data)
        : std::runtime_error(std::move(message)), code_(code) {}

    [[nodiscard]] TokenizerErrorCode code() const noexcept { return code_; }

private:
    TokenizerErrorCode code_;
};

}  // namespace jarvis::tokenizer
