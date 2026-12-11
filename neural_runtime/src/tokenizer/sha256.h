#pragma once

#include <string>
#include <string_view>

namespace jarvis::tokenizer::detail {

[[nodiscard]] std::string sha256_hex(std::string_view bytes);

}  // namespace jarvis::tokenizer::detail
