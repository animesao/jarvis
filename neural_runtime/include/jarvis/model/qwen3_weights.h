#pragma once

#include "jarvis/api/export.h"
#include "jarvis/memory/memory_manager.h"
#include "jarvis/model/qwen3_checkpoint.h"
#include "jarvis/tensor/tensor.h"

#include <cstddef>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>

namespace jarvis::model {

class JARVIS_NATIVE_API Qwen3WeightsError final : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

// Owns aligned, typed copies of a validated checkpoint's tensors. This is a
// materialization layer only; it does not implement a model forward pass.
class JARVIS_NATIVE_API Qwen3Weights final {
public:
    [[nodiscard]] static Qwen3Weights load(
        const Qwen3Checkpoint& checkpoint,
        std::shared_ptr<memory::MemoryManager> memory = {});

    [[nodiscard]] const Qwen3Config& config() const noexcept;
    [[nodiscard]] bool contains(std::string_view name) const;
    [[nodiscard]] const tensor::Tensor& get(std::string_view name) const;
    [[nodiscard]] std::size_t tensor_count() const noexcept;
    [[nodiscard]] std::size_t materialized_bytes() const noexcept;
    [[nodiscard]] std::shared_ptr<memory::MemoryManager> memory_manager() const noexcept;

private:
    Qwen3Weights() = default;

    Qwen3Config config_;
    std::shared_ptr<memory::MemoryManager> memory_;
    std::unordered_map<std::string, tensor::Tensor> tensors_;
    std::size_t materialized_bytes_{0};
};

}  // namespace jarvis::model
