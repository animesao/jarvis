#include "jarvis/model/qwen3_weights.h"

#include <limits>
#include <new>
#include <utility>

namespace jarvis::model {

Qwen3Weights Qwen3Weights::load(
    const Qwen3Checkpoint& checkpoint,
    std::shared_ptr<memory::MemoryManager> memory) {
    Qwen3Weights result;
    try {
        result.config_ = checkpoint.config();
        result.memory_ = memory ? std::move(memory)
                                : std::make_shared<memory::MemoryManager>();

        const bool tied_embeddings = result.config_.tie_word_embeddings;
        const std::size_t expected_entries = checkpoint.tensors().size() +
                                             (tied_embeddings ? 1U : 0U);
        result.tensors_.reserve(expected_entries);

        for (const SafetensorsTensorInfo& info : checkpoint.tensors()) {
            // Checkpoint validation has already verified a stored tied head is
            // byte-identical to the embedding. Keep one aligned allocation.
            if (tied_embeddings && info.name == "lm_head.weight") {
                continue;
            }
            tensor::Tensor materialized = checkpoint.tensor(info.name).to_tensor(result.memory_);
            const std::size_t bytes = materialized.storage_bytes();
            if (bytes > std::numeric_limits<std::size_t>::max() - result.materialized_bytes_) {
                throw Qwen3WeightsError("materialized Qwen3 weight size overflows size_t");
            }
            result.materialized_bytes_ += bytes;
            const auto [unused, inserted] = result.tensors_.emplace(
                info.name, std::move(materialized));
            (void)unused;
            if (!inserted) {
                throw Qwen3WeightsError("checkpoint contains a duplicate tensor name");
            }
        }

        if (tied_embeddings) {
            const auto embedding = result.tensors_.find("model.embed_tokens.weight");
            if (embedding == result.tensors_.end()) {
                throw Qwen3WeightsError("tied embeddings are missing model.embed_tokens.weight");
            }
            result.tensors_.emplace("lm_head.weight", embedding->second);
        }
    } catch (const std::bad_alloc&) {
        throw Qwen3WeightsError(
            "could not materialize checkpoint tensors; memory budget or system memory exhausted");
    }
    return result;
}

const Qwen3Config& Qwen3Weights::config() const noexcept {
    return config_;
}

bool Qwen3Weights::contains(const std::string_view name) const {
    return tensors_.find(std::string(name)) != tensors_.end();
}

const tensor::Tensor& Qwen3Weights::get(const std::string_view name) const {
    const auto found = tensors_.find(std::string(name));
    if (found == tensors_.end()) {
        throw Qwen3WeightsError("materialized weights do not contain tensor '" +
                                std::string(name) + "'");
    }
    return found->second;
}

std::size_t Qwen3Weights::tensor_count() const noexcept {
    return tensors_.size();
}

std::size_t Qwen3Weights::materialized_bytes() const noexcept {
    return materialized_bytes_;
}

std::shared_ptr<memory::MemoryManager> Qwen3Weights::memory_manager() const noexcept {
    return memory_;
}

}  // namespace jarvis::model
