#pragma once

#include "jarvis/api/export.h"
#include "jarvis/model/qwen3_weights.h"
#include "jarvis/tensor/tensor.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <vector>

namespace jarvis::model {

class JARVIS_NATIVE_API Qwen3ModelError final : public std::runtime_error {
  public:
    using std::runtime_error::runtime_error;
};

// Opaque, model-owned per-layer chunked K/V state. A cache has a fixed batch
// size and advances atomically when Qwen3Model::forward succeeds. reset()
// releases all cached tensor segments while preserving its model association
// and batch size.
class JARVIS_NATIVE_API Qwen3KVCache final {
  public:
    Qwen3KVCache(const Qwen3KVCache &) = delete;
    Qwen3KVCache &operator=(const Qwen3KVCache &) = delete;
    Qwen3KVCache(Qwen3KVCache &&) noexcept = default;
    Qwen3KVCache &operator=(Qwen3KVCache &&) noexcept = default;

    [[nodiscard]] std::size_t batch_size() const noexcept;
    [[nodiscard]] std::size_t sequence_length() const noexcept;
    void reset() noexcept;

  private:
    struct LayerState final {
        std::vector<tensor::Tensor> key_segments;
        std::vector<tensor::Tensor> value_segments;
        std::vector<std::size_t> segment_lengths;
    };

    Qwen3KVCache(std::size_t batch_size, std::size_t layer_count,
                 std::weak_ptr<const std::uint8_t> owner);

    std::size_t batch_size_{0};
    std::size_t sequence_length_{0};
    std::vector<LayerState> layers_;
    std::weak_ptr<const std::uint8_t> owner_;

    friend class Qwen3Model;
};

struct Qwen3SamplingOptions final {
    // Zero preserves deterministic argmax. Positive temperatures enable
    // sampling; top_k=0 disables top-k and top_p=1 disables nucleus filtering.
    // Nucleus filtering is applied after top-k when both are configured.
    double temperature{0.0};
    std::size_t top_k{0U};
    double top_p{1.0};
    // An explicit seed makes a sampling stream reproducible. If omitted, the
    // generator seeds its private PRNG from std::random_device.
    std::optional<std::uint64_t> seed;
};

class Qwen3TokenGenerator;
using Qwen3GreedyGenerator = Qwen3TokenGenerator;

// Complete inference-only Qwen3 path over already-materialized weights:
// token embeddings -> every configured decoder layer -> final RMSNorm -> LM
// head logits. It deliberately does not alter C ABI/runtime model_loaded state.
class JARVIS_NATIVE_API Qwen3Model final {
  public:
    explicit Qwen3Model(Qwen3Weights weights);

    Qwen3Model(const Qwen3Model &) = delete;
    Qwen3Model &operator=(const Qwen3Model &) = delete;
    Qwen3Model(Qwen3Model &&) noexcept = default;
    Qwen3Model &operator=(Qwen3Model &&) noexcept = default;

    [[nodiscard]] const Qwen3Config &config() const noexcept;
    [[nodiscard]] std::shared_ptr<memory::MemoryManager> memory_manager() const noexcept;
    [[nodiscard]] Qwen3KVCache create_cache(std::size_t batch_size = 1) const;

    // token_ids must be F32 [B,S] (the existing Tensor/embedding API's ID
    // representation). Returns F32 logits [B,S,vocab_size]. When cache is
    // supplied, token positions begin at cache.sequence_length(); cache state
    // is committed only after embeddings, all layers, final norm, and logits
    // have completed successfully. Failed work past the committed segment
    // lengths is unreachable and is overwritten on a retry.
    [[nodiscard]] tensor::Tensor forward(const tensor::Tensor &token_ids,
                                         Qwen3KVCache *cache = nullptr) const;

    // Deterministic single-sequence greedy decoding. Returns only newly
    // generated token IDs; ties select the lowest vocabulary ID. An optional
    // EOS ID is included in the result and then stops generation.
    [[nodiscard]] std::vector<std::size_t>
    generate_greedy(std::span<const std::size_t> prompt_token_ids, std::size_t max_new_tokens,
                    std::optional<std::size_t> eos_token_id = std::nullopt) const;

    // Incremental token-ID generation. The default options are deterministic
    // greedy; configured sampling owns a private PRNG. Every generator owns a
    // private model-associated KV cache and returns one ID per poll.
    [[nodiscard]] Qwen3GreedyGenerator
    create_greedy_generator(std::vector<std::size_t> prompt_token_ids,
                            std::size_t max_new_tokens,
                            std::optional<std::size_t> eos_token_id = std::nullopt) const;

    // Incremental generation with optional temperature/top-k/top-p sampling.
    // The default options are equivalent to deterministic greedy decoding.
    [[nodiscard]] Qwen3TokenGenerator
    create_generator(std::vector<std::size_t> prompt_token_ids,
                    std::size_t max_new_tokens,
                    std::optional<std::size_t> eos_token_id = std::nullopt,
                    Qwen3SamplingOptions sampling = {}) const;

  private:
    void validate_weights() const;

    Qwen3Weights weights_;
    std::shared_ptr<const std::uint8_t> cache_identity_;
};

enum class Qwen3GenerationState : std::uint8_t {
    Ready,
    Running,
    Completed,
    Cancelled,
    Failed,
};

// One token is produced per next_token() call. Prompt prefill or one-token
// decode is the indivisible operation; cancellation is checked before and
// after each forward, never by terminating a worker thread. Cancellation and
// inference failure discard this generator's private cache.
class JARVIS_NATIVE_API Qwen3TokenGenerator final {
  public:
    Qwen3TokenGenerator(const Qwen3TokenGenerator &) = delete;
    Qwen3TokenGenerator &operator=(const Qwen3TokenGenerator &) = delete;
    Qwen3TokenGenerator(Qwen3TokenGenerator &&) noexcept = default;
    Qwen3TokenGenerator &operator=(Qwen3TokenGenerator &&) noexcept = default;

    // Returns true only when token_id contains a newly emitted token. False
    // means the request is completed or cancelled; inspect state() to tell.
    [[nodiscard]] bool next_token(std::size_t &token_id,
                                 const std::atomic_bool &cancellation_requested);
    [[nodiscard]] Qwen3GenerationState state() const noexcept;
    [[nodiscard]] std::size_t generated_token_count() const noexcept;
    [[nodiscard]] std::size_t max_new_tokens() const noexcept;
    [[nodiscard]] std::size_t context_used() const noexcept;
    [[nodiscard]] std::size_t context_limit() const noexcept;

  private:
    Qwen3TokenGenerator(const Qwen3Model &model,
                        std::vector<std::size_t> prompt_token_ids,
                        std::size_t max_new_tokens,
                        std::optional<std::size_t> eos_token_id,
                        Qwen3SamplingOptions sampling);
    void finish(Qwen3GenerationState final_state) noexcept;

    const Qwen3Model *model_{nullptr};
    Qwen3KVCache cache_;
    std::vector<std::size_t> prompt_token_ids_;
    tensor::Tensor logits_;
    std::optional<std::size_t> eos_token_id_;
    Qwen3SamplingOptions sampling_;
    std::uint64_t rng_state_{0U};
    std::size_t max_new_tokens_{0U};
    std::size_t generated_token_count_{0U};
    std::size_t prompt_token_count_{0U};
    std::size_t context_limit_{0U};
    std::size_t last_token_id_{0U};
    bool prompt_prefilled_{false};
    Qwen3GenerationState state_{Qwen3GenerationState::Ready};

    friend class Qwen3Model;
};

} // namespace jarvis::model
