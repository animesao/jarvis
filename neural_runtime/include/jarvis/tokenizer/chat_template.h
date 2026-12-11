#pragma once

#include "jarvis/api/export.h"
#include "jarvis/tokenizer/chat_message.h"
#include "jarvis/tokenizer/tokenizer_config.h"

#include <filesystem>
#include <span>
#include <string>

namespace jarvis::tokenizer {

class JARVIS_NATIVE_API Qwen3ChatTemplate final {
public:
    [[nodiscard]] static Qwen3ChatTemplate load(
        const std::filesystem::path& tokenizer_config_path);
    [[nodiscard]] static Qwen3ChatTemplate from_config(
        const TokenizerConfig& config);

    [[nodiscard]] std::string render(
        std::span<const ChatMessage> messages,
        const ChatTemplateOptions& options = {}) const;

private:
    explicit Qwen3ChatTemplate(bool verified) noexcept;
    bool verified_{false};
};

}  // namespace jarvis::tokenizer
