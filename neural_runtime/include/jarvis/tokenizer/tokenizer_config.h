#pragma once

#include "jarvis/api/export.h"
#include "jarvis/tokenizer/special_tokens.h"

#include <cstddef>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace jarvis::tokenizer {

class JARVIS_NATIVE_API TokenizerConfig final {
public:
    [[nodiscard]] static TokenizerConfig load(
        const std::filesystem::path& tokenizer_config_path);
    [[nodiscard]] static TokenizerConfig parse(
        std::string_view json,
        std::string_view source_name = "<memory>");

    [[nodiscard]] const std::string& tokenizer_class() const noexcept;
    [[nodiscard]] std::size_t model_max_length() const noexcept;
    [[nodiscard]] bool add_bos_token() const noexcept;
    [[nodiscard]] bool add_eos_token() const noexcept;
    [[nodiscard]] bool add_prefix_space() const noexcept;
    [[nodiscard]] bool clean_up_tokenization_spaces() const noexcept;
    [[nodiscard]] bool split_special_tokens() const noexcept;
    [[nodiscard]] const std::string& errors() const noexcept;
    [[nodiscard]] const std::optional<std::string>& bos_token() const noexcept;
    [[nodiscard]] const std::optional<std::string>& eos_token() const noexcept;
    [[nodiscard]] const std::optional<std::string>& pad_token() const noexcept;
    [[nodiscard]] const std::optional<std::string>& unk_token() const noexcept;
    [[nodiscard]] const std::vector<std::string>& additional_special_tokens() const noexcept;
    [[nodiscard]] const std::vector<AddedToken>& added_tokens() const noexcept;
    [[nodiscard]] const std::string& chat_template() const noexcept;

private:
    std::string tokenizer_class_;
    std::size_t model_max_length_{0};
    bool add_bos_token_{false};
    bool add_eos_token_{false};
    bool add_prefix_space_{false};
    bool clean_up_tokenization_spaces_{false};
    bool split_special_tokens_{false};
    std::string errors_;
    std::optional<std::string> bos_token_;
    std::optional<std::string> eos_token_;
    std::optional<std::string> pad_token_;
    std::optional<std::string> unk_token_;
    std::vector<std::string> additional_special_tokens_;
    std::vector<AddedToken> added_tokens_;
    std::string chat_template_;
};

}  // namespace jarvis::tokenizer
