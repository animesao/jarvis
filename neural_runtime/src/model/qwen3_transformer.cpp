#include "jarvis/model/qwen3_transformer.h"

#include "jarvis/tensor/ops.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace jarvis::model {
namespace {

using tensor::DataType;
using tensor::Tensor;

void require_valid(const Tensor& value, const char* name) {
    if (!value.valid()) {
        throw std::invalid_argument(std::string(name) + " tensor is not initialized");
    }
}

bool is_supported_activation_type(const DataType type) noexcept {
    return type == DataType::F32 || type == DataType::BF16;
}

std::size_t checked_product(const std::size_t lhs,
                            const std::size_t rhs,
                            const char* label) {
    if (rhs != 0U && lhs > std::numeric_limits<std::size_t>::max() / rhs) {
        throw std::overflow_error(std::string(label) + " overflows size_t");
    }
    return lhs * rhs;
}

void validate_position_ids(const std::span<const std::size_t> positions,
                           const std::size_t batch,
                           const std::size_t sequence,
                           const char* name) {
    if (positions.empty()) {
        return;
    }
    const std::size_t batch_positions = checked_product(batch, sequence, name);
    if (positions.size() != sequence && positions.size() != batch_positions) {
        throw std::invalid_argument(std::string(name) +
                                    " must contain [S] or [B,S] position IDs");
    }
}

std::size_t position_at(const std::span<const std::size_t> positions,
                        const std::size_t batch,
                        const std::size_t index,
                        const std::size_t sequence_length,
                        const std::size_t default_offset) noexcept {
    if (positions.empty()) {
        return default_offset + index;
    }
    if (positions.size() == sequence_length) {
        return positions[index];
    }
    return positions[batch * sequence_length + index];
}

void validate_key_padding_mask(const std::span<const std::uint8_t> padding,
                               const std::size_t batch,
                               const std::size_t key_length) {
    if (padding.empty()) {
        return;
    }
    const std::size_t batch_keys = checked_product(batch, key_length, "key padding mask");
    if (padding.size() != key_length && padding.size() != batch_keys) {
        throw std::invalid_argument("key_padding_mask must contain [S_key] or [B,S_key] bytes");
    }
}

bool key_is_valid(const std::span<const std::uint8_t> padding,
                  const std::size_t batch,
                  const std::size_t key_index,
                  const std::size_t key_length) noexcept {
    if (padding.empty()) {
        return true;
    }
    const std::size_t offset = padding.size() == key_length
        ? key_index : batch * key_length + key_index;
    return padding[offset] != 0U;
}

bool attention_position_is_allowed(const Qwen3AttentionMask& mask,
                                   const std::size_t batch,
                                   const std::size_t query_index,
                                   const std::size_t key_index,
                                   const std::size_t query_length,
                                   const std::size_t key_length) noexcept {
    if (!key_is_valid(mask.key_padding_mask, batch, key_index, key_length)) {
        return false;
    }
    const std::size_t query_offset = key_length >= query_length
        ? key_length - query_length : 0U;
    std::size_t query_position = 0U;
    if (!mask.query_position_ids.empty()) {
        query_position = position_at(
            mask.query_position_ids, batch, query_index, query_length, 0U);
    } else if (key_length >= query_length && !mask.key_position_ids.empty()) {
        query_position = position_at(
            mask.key_position_ids, batch, query_offset + query_index, key_length, 0U);
    } else {
        query_position = query_offset + query_index;
    }
    const std::size_t key_position = position_at(
        mask.key_position_ids, batch, key_index, key_length, 0U);
    return key_position <= query_position;
}

void validate_attention_mask(const Qwen3AttentionMask& mask,
                             const std::size_t batch,
                             const std::size_t query_length,
                             const std::size_t key_length) {
    validate_position_ids(mask.query_position_ids, batch, query_length,
                          "query_position_ids");
    validate_position_ids(mask.key_position_ids, batch, key_length,
                          "key_position_ids");
    validate_key_padding_mask(mask.key_padding_mask, batch, key_length);
}

void validate_qkv_shapes(const Tensor& query,
                         const Tensor& key,
                         const Tensor& value) {
    require_valid(query, "query");
    require_valid(key, "key");
    require_valid(value, "value");
    if (query.rank() != 4 || key.rank() != 4 || value.rank() != 4) {
        throw std::invalid_argument("Qwen3 attention expects rank-4 [B,N_heads,S,D] tensors");
    }
    if (!is_supported_activation_type(query.type()) ||
        !is_supported_activation_type(key.type()) ||
        !is_supported_activation_type(value.type())) {
        throw std::invalid_argument("Qwen3 attention supports only F32/BF16 activations");
    }
    const auto& q = query.shape();
    const auto& k = key.shape();
    const auto& v = value.shape();
    if (q[0] != k[0] || q[0] != v[0] || k[1] != v[1] ||
        k[2] != v[2] || k[3] != v[3] || q[3] != k[3]) {
        throw std::invalid_argument("Qwen3 attention Q/K/V batch, KV, or head dimensions disagree");
    }
    if (q[1] == 0U || k[1] == 0U || q[3] == 0U || q[1] % k[1] != 0U) {
        throw std::invalid_argument("Qwen3 attention requires nonzero heads and NQ divisible by NKV");
    }
}

std::shared_ptr<memory::MemoryManager> output_memory(
    const Tensor& primary,
    const Tensor& secondary) {
    auto result = primary.memory_manager();
    if (!result) {
        result = secondary.memory_manager();
    }
    return result;
}

Tensor concatenate_cache(const Tensor& past, const Tensor& current) {
    const auto& past_shape = past.shape();
    const auto& current_shape = current.shape();
    if (past_shape.size() != 4U || current_shape.size() != 4U ||
        past_shape[0] != current_shape[0] || past_shape[1] != current_shape[1] ||
        past_shape[3] != current_shape[3] || past.type() != DataType::F32 ||
        current.type() != DataType::F32) {
        throw std::invalid_argument("Qwen3 KV cache tensors have incompatible shapes or dtypes");
    }
    if (past_shape[2] > std::numeric_limits<std::size_t>::max() - current_shape[2]) {
        throw std::overflow_error("Qwen3 KV cache sequence length overflows size_t");
    }
    const std::size_t past_length = past_shape[2];
    const std::size_t current_length = current_shape[2];
    Tensor result = Tensor::allocate(
        {past_shape[0], past_shape[1], past_length + current_length, past_shape[3]},
        DataType::F32, output_memory(past, current));
    for (std::size_t batch = 0; batch < past_shape[0]; ++batch) {
        for (std::size_t head = 0; head < past_shape[1]; ++head) {
            for (std::size_t position = 0; position < past_length; ++position) {
                for (std::size_t dimension = 0; dimension < past_shape[3]; ++dimension) {
                    const std::size_t destination =
                        ((batch * past_shape[1] + head) * (past_length + current_length) +
                         position) * past_shape[3] + dimension;
                    const std::size_t source =
                        ((batch * past_shape[1] + head) * past_length + position) *
                        past_shape[3] + dimension;
                    result.set(destination, past.get(source));
                }
            }
            for (std::size_t position = 0; position < current_length; ++position) {
                for (std::size_t dimension = 0; dimension < past_shape[3]; ++dimension) {
                    const std::size_t destination =
                        ((batch * past_shape[1] + head) * (past_length + current_length) +
                         past_length + position) * past_shape[3] + dimension;
                    const std::size_t source =
                        ((batch * current_shape[1] + head) * current_length + position) *
                        current_shape[3] + dimension;
                    result.set(destination, current.get(source));
                }
            }
        }
    }
    return result;
}

std::string layer_weight_prefix(const std::size_t index) {
    return "model.layers." + std::to_string(index) + ".";
}

}  // namespace

Qwen3RotaryEmbeddings qwen3_rope_embeddings(
    const std::size_t batch_size,
    const std::size_t sequence_length,
    const std::size_t head_dim,
    const double rope_theta,
    const std::span<const std::size_t> position_ids,
    std::shared_ptr<memory::MemoryManager> memory) {
    if (head_dim == 0U || head_dim % 2U != 0U) {
        throw std::invalid_argument("Qwen3 RoPE requires a positive even head_dim");
    }
    if (!std::isfinite(rope_theta) || rope_theta <= 0.0 ||
        rope_theta > static_cast<double>(std::numeric_limits<float>::max())) {
        throw std::invalid_argument("Qwen3 RoPE theta must be positive and representable as F32");
    }
    validate_position_ids(position_ids, batch_size, sequence_length, "position_ids");
    const float theta = static_cast<float>(rope_theta);
    if (theta == 0.0F || !std::isfinite(theta)) {
        throw std::invalid_argument("Qwen3 RoPE theta is not representable as F32");
    }

    Qwen3RotaryEmbeddings result{
        Tensor::allocate({batch_size, sequence_length, head_dim}, DataType::F32, memory),
        Tensor::allocate({batch_size, sequence_length, head_dim}, DataType::F32, std::move(memory))};
    const std::size_t half_dim = head_dim / 2U;
    for (std::size_t batch = 0; batch < batch_size; ++batch) {
        for (std::size_t position_index = 0; position_index < sequence_length;
             ++position_index) {
            const float position = static_cast<float>(position_at(
                position_ids, batch, position_index, sequence_length, 0U));
            const std::size_t token_offset =
                (batch * sequence_length + position_index) * head_dim;
            for (std::size_t frequency_index = 0; frequency_index < half_dim;
                 ++frequency_index) {
                const float exponent = static_cast<float>(2U * frequency_index) /
                                       static_cast<float>(head_dim);
                const float inverse_frequency = 1.0F / std::pow(theta, exponent);
                const float phase = position * inverse_frequency;
                const float cosine = std::cos(phase);
                const float sine = std::sin(phase);
                result.cosine.set(token_offset + frequency_index, cosine);
                result.cosine.set(token_offset + half_dim + frequency_index, cosine);
                result.sine.set(token_offset + frequency_index, sine);
                result.sine.set(token_offset + half_dim + frequency_index, sine);
            }
        }
    }
    return result;
}

void apply_qwen3_rope_in_place(
    Tensor& query,
    Tensor& key,
    const Qwen3RotaryEmbeddings& embeddings) {
    require_valid(query, "query");
    require_valid(key, "key");
    require_valid(embeddings.cosine, "RoPE cosine");
    require_valid(embeddings.sine, "RoPE sine");
    if (query.rank() != 4 || key.rank() != 4 ||
        !is_supported_activation_type(query.type()) ||
        !is_supported_activation_type(key.type())) {
        throw std::invalid_argument("Qwen3 RoPE expects F32/BF16 Q/K tensors [B,S,N_heads,D]");
    }
    const auto& q_shape = query.shape();
    const auto& k_shape = key.shape();
    if (q_shape[0] != k_shape[0] || q_shape[1] != k_shape[1] ||
        q_shape[3] != k_shape[3] || q_shape[3] == 0U || q_shape[3] % 2U != 0U) {
        throw std::invalid_argument("Qwen3 RoPE Q/K batch, sequence, or head dimensions disagree");
    }
    const std::vector<std::size_t> expected_embeddings{
        q_shape[0], q_shape[1], q_shape[3]};
    if (embeddings.cosine.rank() != 3 || embeddings.sine.rank() != 3 ||
        embeddings.cosine.shape() != expected_embeddings ||
        embeddings.sine.shape() != expected_embeddings ||
        embeddings.cosine.type() != DataType::F32 ||
        embeddings.sine.type() != DataType::F32) {
        throw std::invalid_argument("Qwen3 RoPE tables must be F32 [B,S,D]");
    }

    const std::size_t batch_size = q_shape[0];
    const std::size_t sequence_length = q_shape[1];
    const std::size_t query_heads = q_shape[2];
    const std::size_t key_heads = k_shape[2];
    const std::size_t head_dim = q_shape[3];
    const std::size_t half_dim = head_dim / 2U;
    for (std::size_t batch = 0; batch < batch_size; ++batch) {
        for (std::size_t sequence = 0; sequence < sequence_length; ++sequence) {
            const std::size_t table_offset = (batch * sequence_length + sequence) * head_dim;
            for (std::size_t head = 0; head < query_heads; ++head) {
                const std::size_t head_offset =
                    ((batch * sequence_length + sequence) * query_heads + head) * head_dim;
                for (std::size_t index = 0; index < half_dim; ++index) {
                    const float first = query.get(head_offset + index);
                    const float second = query.get(head_offset + half_dim + index);
                    const float cosine = embeddings.cosine.get(table_offset + index);
                    const float sine = embeddings.sine.get(table_offset + index);
                    query.set(head_offset + index, first * cosine - second * sine);
                    query.set(head_offset + half_dim + index,
                              second * cosine + first * sine);
                }
            }
            for (std::size_t head = 0; head < key_heads; ++head) {
                const std::size_t head_offset =
                    ((batch * sequence_length + sequence) * key_heads + head) * head_dim;
                for (std::size_t index = 0; index < half_dim; ++index) {
                    const float first = key.get(head_offset + index);
                    const float second = key.get(head_offset + half_dim + index);
                    const float cosine = embeddings.cosine.get(table_offset + index);
                    const float sine = embeddings.sine.get(table_offset + index);
                    key.set(head_offset + index, first * cosine - second * sine);
                    key.set(head_offset + half_dim + index,
                            second * cosine + first * sine);
                }
            }
        }
    }
}

Tensor qwen3_grouped_query_attention_scores(
    const Tensor& query,
    const Tensor& key) {
    require_valid(query, "query");
    require_valid(key, "key");
    if (query.rank() != 4 || key.rank() != 4 ||
        !is_supported_activation_type(query.type()) ||
        !is_supported_activation_type(key.type())) {
        throw std::invalid_argument("Qwen3 attention scores expect F32/BF16 [B,N_heads,S,D] tensors");
    }
    const auto& q_shape = query.shape();
    const auto& k_shape = key.shape();
    if (q_shape[0] != k_shape[0] || q_shape[3] != k_shape[3] ||
        q_shape[1] == 0U || k_shape[1] == 0U || q_shape[3] == 0U ||
        q_shape[1] % k_shape[1] != 0U) {
        throw std::invalid_argument("Qwen3 GQA requires matching batch/head_dim and NQ divisible by NKV");
    }
    const std::size_t batch_size = q_shape[0];
    const std::size_t query_heads = q_shape[1];
    const std::size_t query_length = q_shape[2];
    const std::size_t key_heads = k_shape[1];
    const std::size_t key_length = k_shape[2];
    const std::size_t head_dim = q_shape[3];
    const std::size_t groups = query_heads / key_heads;
    const float scale = 1.0F / std::sqrt(static_cast<float>(head_dim));
    Tensor scores = Tensor::allocate(
        {batch_size, query_heads, query_length, key_length}, DataType::F32,
        output_memory(query, key));
    for (std::size_t batch = 0; batch < batch_size; ++batch) {
        for (std::size_t query_head = 0; query_head < query_heads; ++query_head) {
            const std::size_t kv_head = query_head / groups;
            for (std::size_t query_position = 0; query_position < query_length;
                 ++query_position) {
                const std::size_t query_offset =
                    ((batch * query_heads + query_head) * query_length + query_position) * head_dim;
                for (std::size_t key_position = 0; key_position < key_length; ++key_position) {
                    const std::size_t key_offset =
                        ((batch * key_heads + kv_head) * key_length + key_position) * head_dim;
                    float dot = 0.0F;
                    for (std::size_t dimension = 0; dimension < head_dim; ++dimension) {
                        dot += query.get(query_offset + dimension) *
                               key.get(key_offset + dimension);
                    }
                    const std::size_t score_offset =
                        ((batch * query_heads + query_head) * query_length + query_position) *
                        key_length + key_position;
                    scores.set(score_offset, dot * scale);
                }
            }
        }
    }
    return scores;
}

void qwen3_causal_masked_softmax_in_place(
    Tensor& scores,
    const Qwen3AttentionMask& mask) {
    require_valid(scores, "attention scores");
    if (scores.rank() != 4 || scores.type() != DataType::F32) {
        throw std::invalid_argument("causal masked softmax expects F32 scores [B,NQ,SQ,SK]");
    }
    const std::size_t batch_size = scores.shape()[0];
    const std::size_t query_heads = scores.shape()[1];
    const std::size_t query_length = scores.shape()[2];
    const std::size_t key_length = scores.shape()[3];
    validate_attention_mask(mask, batch_size, query_length, key_length);

    for (std::size_t batch = 0; batch < batch_size; ++batch) {
        for (std::size_t head = 0; head < query_heads; ++head) {
            for (std::size_t query_position = 0; query_position < query_length;
                 ++query_position) {
                const std::size_t row_offset =
                    ((batch * query_heads + head) * query_length + query_position) * key_length;
                std::size_t allowed_count = 0U;
                std::size_t positive_infinity_count = 0U;
                float maximum = -std::numeric_limits<float>::infinity();
                for (std::size_t key_position = 0; key_position < key_length; ++key_position) {
                    const std::size_t index = row_offset + key_position;
                    if (!attention_position_is_allowed(mask, batch, query_position,
                                                       key_position, query_length, key_length)) {
                        scores.set(index, -std::numeric_limits<float>::infinity());
                        continue;
                    }
                    const float value = scores.get(index);
                    if (std::isnan(value)) {
                        throw std::domain_error("unmasked attention score is NaN");
                    }
                    ++allowed_count;
                    if (value == std::numeric_limits<float>::infinity()) {
                        ++positive_infinity_count;
                    }
                    if (value > maximum) {
                        maximum = value;
                    }
                }

                if (allowed_count == 0U) {
                    for (std::size_t key_position = 0; key_position < key_length;
                         ++key_position) {
                        scores.set(row_offset + key_position, 0.0F);
                    }
                    continue;
                }
                if (positive_infinity_count != 0U) {
                    const float probability = 1.0F /
                        static_cast<float>(positive_infinity_count);
                    for (std::size_t key_position = 0; key_position < key_length;
                         ++key_position) {
                        const std::size_t index = row_offset + key_position;
                        const bool allowed = attention_position_is_allowed(
                            mask, batch, query_position, key_position,
                            query_length, key_length);
                        scores.set(index, allowed &&
                            scores.get(index) == std::numeric_limits<float>::infinity()
                                ? probability : 0.0F);
                    }
                    continue;
                }
                if (maximum == -std::numeric_limits<float>::infinity()) {
                    const float probability = 1.0F / static_cast<float>(allowed_count);
                    for (std::size_t key_position = 0; key_position < key_length;
                         ++key_position) {
                        const std::size_t index = row_offset + key_position;
                        scores.set(index,
                            attention_position_is_allowed(mask, batch, query_position,
                                key_position, query_length, key_length)
                                ? probability : 0.0F);
                    }
                    continue;
                }

                double denominator = 0.0;
                for (std::size_t key_position = 0; key_position < key_length;
                     ++key_position) {
                    if (!attention_position_is_allowed(mask, batch, query_position,
                                                       key_position, query_length, key_length)) {
                        continue;
                    }
                    denominator += std::exp(static_cast<double>(scores.get(row_offset + key_position) - maximum));
                }
                const double inverse_denominator = 1.0 / denominator;
                for (std::size_t key_position = 0; key_position < key_length;
                     ++key_position) {
                    const std::size_t index = row_offset + key_position;
                    if (!attention_position_is_allowed(mask, batch, query_position,
                                                       key_position, query_length, key_length)) {
                        scores.set(index, 0.0F);
                        continue;
                    }
                    const double exponential = std::exp(
                        static_cast<double>(scores.get(index) - maximum));
                    scores.set(index, static_cast<float>(exponential * inverse_denominator));
                }
            }
        }
    }
}

Qwen3AttentionResult qwen3_grouped_query_attention(
    const Tensor& query,
    const Tensor& key,
    const Tensor& value,
    const Qwen3AttentionMask& mask,
    const bool return_probabilities) {
    validate_qkv_shapes(query, key, value);
    const std::size_t batch_size = query.shape()[0];
    const std::size_t query_heads = query.shape()[1];
    const std::size_t query_length = query.shape()[2];
    const std::size_t head_dim = query.shape()[3];
    const std::size_t key_heads = key.shape()[1];
    const std::size_t key_length = key.shape()[2];
    validate_attention_mask(mask, batch_size, query_length, key_length);

    Tensor probabilities = qwen3_grouped_query_attention_scores(query, key);
    qwen3_causal_masked_softmax_in_place(probabilities, mask);
    Tensor output = Tensor::allocate(
        {batch_size, query_heads, query_length, head_dim}, DataType::F32,
        output_memory(query, value));
    const std::size_t groups = query_heads / key_heads;
    for (std::size_t batch = 0; batch < batch_size; ++batch) {
        for (std::size_t query_head = 0; query_head < query_heads; ++query_head) {
            const std::size_t kv_head = query_head / groups;
            for (std::size_t query_position = 0; query_position < query_length;
                 ++query_position) {
                const std::size_t probability_offset =
                    ((batch * query_heads + query_head) * query_length + query_position) *
                    key_length;
                const std::size_t output_offset =
                    ((batch * query_heads + query_head) * query_length + query_position) *
                    head_dim;
                for (std::size_t dimension = 0; dimension < head_dim; ++dimension) {
                    float accumulator = 0.0F;
                    for (std::size_t key_position = 0; key_position < key_length;
                         ++key_position) {
                        const std::size_t value_offset =
                            ((batch * key_heads + kv_head) * key_length + key_position) *
                            head_dim;
                        accumulator += probabilities.get(probability_offset + key_position) *
                                       value.get(value_offset + dimension);
                    }
                    output.set(output_offset + dimension, accumulator);
                }
            }
        }
    }
    if (return_probabilities) {
        return Qwen3AttentionResult{std::move(output), std::move(probabilities)};
    }
    return Qwen3AttentionResult{std::move(output), Tensor{}};
}

tensor::Tensor qwen3_mlp(
    const Tensor& input,
    const Tensor& gate_weight,
    const Tensor& up_weight,
    const Tensor& down_weight) {
    require_valid(input, "MLP input");
    require_valid(gate_weight, "gate projection weight");
    require_valid(up_weight, "up projection weight");
    require_valid(down_weight, "down projection weight");
    if (input.rank() == 0 || gate_weight.rank() != 2 || up_weight.rank() != 2 ||
        down_weight.rank() != 2) {
        throw std::invalid_argument("Qwen3 MLP expects rank-2 weights and input rank at least one");
    }
    if (gate_weight.shape()[1] != input.shape().back() ||
        up_weight.shape()[1] != input.shape().back() ||
        gate_weight.shape()[0] != up_weight.shape()[0] ||
        down_weight.shape()[1] != gate_weight.shape()[0] ||
        down_weight.shape()[0] != input.shape().back()) {
        throw std::invalid_argument("Qwen3 MLP projection dimensions are inconsistent");
    }

    Tensor gated_hidden;
    {
        const Tensor gate = tensor::ops::linear(gate_weight, input);
        const Tensor up = tensor::ops::linear(up_weight, input);
        const Tensor activated_gate = tensor::ops::silu(gate);
        gated_hidden = tensor::ops::multiply(activated_gate, up);
    }
    return tensor::ops::linear(down_weight, gated_hidden);
}

Qwen3DecoderLayer::Qwen3DecoderLayer(const std::size_t layer_index) noexcept
    : layer_index_(layer_index) {}

Tensor Qwen3DecoderLayer::forward(
    const Tensor& hidden_states,
    const Qwen3Weights& weights,
    const std::span<const std::size_t> position_ids,
    const std::span<const std::uint8_t> key_padding_mask) const {
    return forward_with_cache(
        hidden_states, weights, position_ids, nullptr, nullptr, position_ids,
        key_padding_mask).hidden_states;
}

Qwen3DecoderLayerResult Qwen3DecoderLayer::forward_with_cache(
    const Tensor& hidden_states,
    const Qwen3Weights& weights,
    const std::span<const std::size_t> position_ids,
    const Tensor* const past_key,
    const Tensor* const past_value,
    const std::span<const std::size_t> key_position_ids,
    const std::span<const std::uint8_t> key_padding_mask) const {
    try {
        require_valid(hidden_states, "decoder hidden states");
        const Qwen3Config& config = weights.config();
        config.validate();
        if (layer_index_ >= config.num_hidden_layers) {
            throw Qwen3TransformerError("Qwen3 decoder layer index is outside the configured layer count");
        }
        if (hidden_states.rank() != 3 || hidden_states.shape()[2] != config.hidden_size ||
            hidden_states.type() != DataType::F32) {
            throw std::invalid_argument("Qwen3 decoder input must be F32 [B,S,hidden_size]");
        }
        const auto weight_memory = weights.memory_manager();
        const auto activation_memory = hidden_states.memory_manager();
        if (activation_memory && weight_memory && activation_memory != weight_memory) {
            throw Qwen3TransformerError(
                "decoder activations and weights must share one MemoryManager for complete accounting");
        }

        const std::size_t batch_size = hidden_states.shape()[0];
        const std::size_t sequence_length = hidden_states.shape()[1];
        validate_position_ids(position_ids, batch_size, sequence_length, "position_ids");
        if ((past_key == nullptr) != (past_value == nullptr)) {
            throw std::invalid_argument("Qwen3 past_key and past_value must be supplied together");
        }
        std::size_t past_length = 0U;
        if (past_key != nullptr) {
            require_valid(*past_key, "past key");
            require_valid(*past_value, "past value");
            if (past_key->rank() != 4U || past_value->rank() != 4U ||
                past_key->type() != DataType::F32 || past_value->type() != DataType::F32 ||
                past_key->shape() != past_value->shape() ||
                past_key->shape()[0] != batch_size ||
                past_key->shape()[1] != config.num_key_value_heads ||
                past_key->shape()[3] != config.head_dim) {
                throw std::invalid_argument(
                    "Qwen3 past K/V must be matching F32 [B,NKV,S_past,D] tensors");
            }
            past_length = past_key->shape()[2];
            const auto past_memory = past_key->memory_manager();
            const auto past_value_memory = past_value->memory_manager();
            if ((past_memory && weight_memory && past_memory != weight_memory) ||
                (past_value_memory && weight_memory && past_value_memory != weight_memory) ||
                (past_memory && past_value_memory && past_memory != past_value_memory)) {
                throw Qwen3TransformerError(
                    "decoder KV cache and weights must share one MemoryManager for complete accounting");
            }
        }
        if (past_length > std::numeric_limits<std::size_t>::max() - sequence_length) {
            throw std::overflow_error("Qwen3 total key sequence length overflows size_t");
        }
        const std::size_t key_length = past_length + sequence_length;
        if (key_length > config.max_position_embeddings) {
            throw std::out_of_range("Qwen3 sequence exceeds max_position_embeddings");
        }
        std::vector<std::size_t> default_query_positions;
        std::span<const std::size_t> effective_query_positions = position_ids;
        if (effective_query_positions.empty() && past_length != 0U) {
            default_query_positions.resize(sequence_length);
            for (std::size_t index = 0U; index < sequence_length; ++index) {
                default_query_positions[index] = past_length + index;
            }
            effective_query_positions = default_query_positions;
        }
        validate_position_ids(effective_query_positions, batch_size, sequence_length,
                              "position_ids");
        validate_position_ids(key_position_ids, batch_size, key_length,
                              "key_position_ids");
        for (std::size_t batch = 0; batch < batch_size; ++batch) {
            for (std::size_t index = 0; index < sequence_length; ++index) {
                const std::size_t position = position_at(
                    effective_query_positions, batch, index, sequence_length, past_length);
                if (position >= config.max_position_embeddings) {
                    throw std::out_of_range("Qwen3 position ID exceeds max_position_embeddings");
                }
            }
            if (!key_position_ids.empty()) {
                for (std::size_t index = 0; index < key_length; ++index) {
                    const std::size_t position = position_at(
                        key_position_ids, batch, index, key_length, 0U);
                    if (position >= config.max_position_embeddings) {
                        throw std::out_of_range(
                            "Qwen3 key position ID exceeds max_position_embeddings");
                    }
                }
            }
        }

        const std::string prefix = layer_weight_prefix(layer_index_);
        const std::string attention_prefix = prefix + "self_attn.";
        const std::string mlp_prefix = prefix + "mlp.";
        const float epsilon = static_cast<float>(config.rms_norm_eps);
        const std::size_t query_projection_size = config.q_projection_size();
        const std::size_t kv_projection_size = config.kv_projection_size();

        const Tensor& input_norm_weight = weights.get(prefix + "input_layernorm.weight");
        const Tensor normalized = tensor::ops::rms_norm(
            hidden_states, input_norm_weight, epsilon);
        const Tensor& q_projection_weight = weights.get(attention_prefix + "q_proj.weight");
        const Tensor& k_projection_weight = weights.get(attention_prefix + "k_proj.weight");
        const Tensor& v_projection_weight = weights.get(attention_prefix + "v_proj.weight");

        Tensor query = tensor::ops::linear(q_projection_weight, normalized).reshape(
            {batch_size, sequence_length, config.num_attention_heads, config.head_dim});
        Tensor key = tensor::ops::linear(k_projection_weight, normalized).reshape(
            {batch_size, sequence_length, config.num_key_value_heads, config.head_dim});
        Tensor value = tensor::ops::linear(v_projection_weight, normalized).reshape(
            {batch_size, sequence_length, config.num_key_value_heads, config.head_dim});
        if (query.shape()[2] * query.shape()[3] != query_projection_size ||
            key.shape()[2] * key.shape()[3] != kv_projection_size) {
            throw Qwen3TransformerError("Qwen3 projection shapes disagree with config dimensions");
        }

        query = tensor::ops::rms_norm(
            query, weights.get(attention_prefix + "q_norm.weight"), epsilon);
        key = tensor::ops::rms_norm(
            key, weights.get(attention_prefix + "k_norm.weight"), epsilon);
        Qwen3RotaryEmbeddings embeddings = qwen3_rope_embeddings(
            batch_size, sequence_length, config.head_dim, config.rope_theta,
            effective_query_positions, weight_memory);
        apply_qwen3_rope_in_place(query, key, embeddings);

        const Tensor query_heads = query.transpose(1, 2);
        const Tensor current_key_heads = key.transpose(1, 2);
        const Tensor current_value_heads = value.transpose(1, 2);
        Tensor key_cache = past_key == nullptr
            ? current_key_heads : concatenate_cache(*past_key, current_key_heads);
        Tensor value_cache = past_value == nullptr
            ? current_value_heads : concatenate_cache(*past_value, current_value_heads);
        std::span<const std::size_t> attention_key_positions = key_position_ids;
        if (past_length == 0U && attention_key_positions.empty()) {
            attention_key_positions = effective_query_positions;
        }
        const Qwen3AttentionMask mask{
            effective_query_positions, attention_key_positions, key_padding_mask};
        Qwen3AttentionResult attention = qwen3_grouped_query_attention(
            query_heads, key_cache, value_cache, mask, false);
        const Tensor sequence_major = attention.output.transpose(1, 2);
        const Tensor flattened = tensor::ops::contiguous_copy(sequence_major).reshape(
            {batch_size, sequence_length, query_projection_size});
        const Tensor& output_projection_weight = weights.get(attention_prefix + "o_proj.weight");
        const Tensor projected_attention = tensor::ops::linear(
            output_projection_weight, flattened);
        const Tensor attention_residual = tensor::ops::residual_add(
            hidden_states, projected_attention);

        const Tensor& post_norm_weight = weights.get(prefix + "post_attention_layernorm.weight");
        const Tensor post_normalized = tensor::ops::rms_norm(
            attention_residual, post_norm_weight, epsilon);
        const Tensor feed_forward = qwen3_mlp(
            post_normalized,
            weights.get(mlp_prefix + "gate_proj.weight"),
            weights.get(mlp_prefix + "up_proj.weight"),
            weights.get(mlp_prefix + "down_proj.weight"));
        Tensor output = tensor::ops::residual_add(attention_residual, feed_forward);
        return Qwen3DecoderLayerResult{
            std::move(output), std::move(key_cache), std::move(value_cache)};
    } catch (const std::bad_alloc&) {
        throw Qwen3TransformerError(
            "Qwen3 decoder layer exhausted the shared memory budget or system memory");
    }
}

std::size_t Qwen3DecoderLayer::layer_index() const noexcept {
    return layer_index_;
}

}  // namespace jarvis::model
