#pragma once

#include "jarvis/api/export.h"
#include "jarvis/model/qwen3_weights.h"
#include "jarvis/tensor/tensor.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <stdexcept>
#include <vector>

namespace jarvis::model {

class Qwen3Model;

class JARVIS_NATIVE_API Qwen3TransformerError final : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

// Position arrays are either empty (default absolute positions), shared across
// batches ([S]), or batch-specific ([B,S]). A nonzero key-padding entry means
// that key is valid. Its length is [S_key] or [B,S_key]. Empty query positions
// in attention align queries to the final query_length entries of the key
// range when key_length >= query_length (using explicit key-position values
// when supplied); otherwise they start at zero.
struct Qwen3AttentionMask final {
    std::span<const std::size_t> query_position_ids{};
    std::span<const std::size_t> key_position_ids{};
    std::span<const std::uint8_t> key_padding_mask{};
};

// Cosine and sine tables use the Hugging Face Qwen3 rotate-half layout:
// [B,S,D], where the first and second halves repeat the same frequencies.
struct Qwen3RotaryEmbeddings final {
    tensor::Tensor cosine;
    tensor::Tensor sine;
};

// The output is [B,N_query,S_query,D]. probabilities, when requested, are
// [B,N_query,S_query,S_key]; otherwise probabilities is an invalid Tensor.
struct Qwen3AttentionResult final {
    tensor::Tensor output;
    tensor::Tensor probabilities;
};

[[nodiscard]] JARVIS_NATIVE_API Qwen3RotaryEmbeddings qwen3_rope_embeddings(
    std::size_t batch_size,
    std::size_t sequence_length,
    std::size_t head_dim,
    double rope_theta,
    std::span<const std::size_t> position_ids = {},
    std::shared_ptr<memory::MemoryManager> memory = {});

// Mutates Q [B,S,NQ,D] and K [B,S,NKV,D] in place. Q/K may be F32 or BF16;
// each pair is computed in F32 and is stored back in the original activation
// dtype. Embedding tables must be F32 [B,S,D].
JARVIS_NATIVE_API void apply_qwen3_rope_in_place(
    tensor::Tensor& query,
    tensor::Tensor& key,
    const Qwen3RotaryEmbeddings& embeddings);

// Q and K use [B,N_heads,S,D]. Returns scaled, unmasked scores [B,NQ,SQ,SK].
[[nodiscard]] JARVIS_NATIVE_API tensor::Tensor qwen3_grouped_query_attention_scores(
    const tensor::Tensor& query,
    const tensor::Tensor& key);

// Applies causal and optional key-padding masks before stable softmax. Fully
// masked query rows become all zeros, never NaNs. The scores Tensor is changed
// in place to probabilities.
JARVIS_NATIVE_API void qwen3_causal_masked_softmax_in_place(
    tensor::Tensor& scores,
    const Qwen3AttentionMask& mask = {});

// With return_probabilities=false (the decoder default), attention uses a
// query/key-tiled online softmax with O(D) per-row accumulator scratch and does
// not allocate a dense score or probability tensor. Fully masked rows return
// zero output; unmasked NaN scores throw. Positive-infinity scores share
// mass, and all allowed negative-infinity scores are uniform.
// Requesting probabilities retains the dense compatibility path and its
// [B,NQ,SQ,SK] F32 allocation. Online accumulation is numerically equivalent
// within the documented tolerances, not guaranteed bitwise-identical.
[[nodiscard]] JARVIS_NATIVE_API Qwen3AttentionResult qwen3_grouped_query_attention(
    const tensor::Tensor& query,
    const tensor::Tensor& key,
    const tensor::Tensor& value,
    const Qwen3AttentionMask& mask = {},
    bool return_probabilities = false);

// Qwen3 SwiGLU MLP: down_proj(SiLU(gate_proj(x)) * up_proj(x)). Weights are
// [out,in], input/output activations are [...,hidden], and all intermediates
// use F32 activations. F32 and BF16 weights are supported without conversion
// of the complete checkpoint.
[[nodiscard]] JARVIS_NATIVE_API tensor::Tensor qwen3_mlp(
    const tensor::Tensor& input,
    const tensor::Tensor& gate_weight,
    const tensor::Tensor& up_weight,
    const tensor::Tensor& down_weight);

struct JARVIS_NATIVE_API Qwen3DecoderLayerResult final {
    tensor::Tensor hidden_states;
    // Logical layout is [B,NKV,S_key,D]. These tensors may be strided views;
    // callers that retain them as a cache must preserve Tensor ownership.
    tensor::Tensor key_cache;
    tensor::Tensor value_cache;
};

class JARVIS_NATIVE_API Qwen3DecoderLayer final {
public:
    explicit Qwen3DecoderLayer(std::size_t layer_index) noexcept;

    // Executes one pre-norm Qwen3 decoder layer on F32 hidden states [B,S,H].
    // It borrows all layer weights from Qwen3Weights and never rematerializes
    // them. Activations with an attached MemoryManager must share it with the
    // weights; internal F32 temporaries are charged to that common budget.
    [[nodiscard]] tensor::Tensor forward(
        const tensor::Tensor& hidden_states,
        const Qwen3Weights& weights,
        std::span<const std::size_t> position_ids = {},
        std::span<const std::uint8_t> key_padding_mask = {}) const;

    // Incremental variant. Q/K/V are computed for the new hidden states, while
    // past_key and past_value use [B,NKV,S_past,D] and are concatenated with
    // this step's rotated keys and values before attention. key_position_ids,
    // when supplied, describes all cached and current keys. Returned cache
    // tensors contain both past and current K/V; input caches are not mutated.
    // This low-level compatibility API returns materialized Tensor caches; the
    // higher-level Qwen3Model/session path uses private segmented cache storage.
    [[nodiscard]] Qwen3DecoderLayerResult forward_with_cache(
        const tensor::Tensor& hidden_states,
        const Qwen3Weights& weights,
        std::span<const std::size_t> position_ids = {},
        const tensor::Tensor* past_key = nullptr,
        const tensor::Tensor* past_value = nullptr,
        std::span<const std::size_t> key_position_ids = {},
        std::span<const std::uint8_t> key_padding_mask = {}) const;

    [[nodiscard]] std::size_t layer_index() const noexcept;

private:
    struct ChunkedCacheState final {
        std::span<const tensor::Tensor> past_keys;
        std::span<const tensor::Tensor> past_values;
        std::span<const std::size_t> past_segment_lengths;
        std::size_t past_length{0U};
        std::vector<tensor::Tensor>* next_keys{nullptr};
        std::vector<tensor::Tensor>* next_values{nullptr};
        std::vector<std::size_t>* next_segment_lengths{nullptr};
    };

    [[nodiscard]] Qwen3DecoderLayerResult forward_with_cache_impl(
        const tensor::Tensor& hidden_states,
        const Qwen3Weights& weights,
        std::span<const std::size_t> position_ids,
        const tensor::Tensor* past_key,
        const tensor::Tensor* past_value,
        std::span<const std::size_t> key_position_ids,
        std::span<const std::uint8_t> key_padding_mask,
        const ChunkedCacheState* chunked_cache) const;

    [[nodiscard]] tensor::Tensor forward_with_chunked_cache(
        const tensor::Tensor& hidden_states,
        const Qwen3Weights& weights,
        std::span<const std::size_t> position_ids,
        std::span<const tensor::Tensor> past_keys,
        std::span<const tensor::Tensor> past_values,
        std::span<const std::size_t> past_segment_lengths,
        std::size_t past_length,
        std::span<const std::size_t> key_position_ids,
        std::span<const std::uint8_t> key_padding_mask,
        std::vector<tensor::Tensor>& next_keys,
        std::vector<tensor::Tensor>& next_values,
        std::vector<std::size_t>& next_segment_lengths) const;

    std::size_t layer_index_{0};

    friend class Qwen3Model;
};

}  // namespace jarvis::model
