#pragma once

#include "jarvis/api/export.h"

#include <string>
#include <string_view>
#include <vector>

namespace jarvis::tokenizer {

// Reproduces the pinned tokenizer.json Split regex and isolated-match behavior.
[[nodiscard]] JARVIS_NATIVE_API std::vector<std::string> qwen3_pre_tokenize(
    std::string_view normalized_text);

}  // namespace jarvis::tokenizer
