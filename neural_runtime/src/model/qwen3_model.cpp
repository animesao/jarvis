#include "jarvis/model/qwen3_model.h"

#include "jarvis/model/qwen3_transformer.h"
#include "jarvis/tensor/ops.h"

#include <array>
#include <cmath>
#include <limits>
#include <new>
#include <string>
#include <utility>

namespace jarvis::model {
namespace {

using tensor::DataType;
using tensor::Tensor;

constexpr std::size_t kLayerTensorCount = 11U;
constexpr std::size_t kGlobalMaterializedTensorCount = 3U;
constexpr std::size_t kLargestExactlyAddressableVocabulary = 1U << 24U;

const Tensor &get_model_weight(const Qwen3Weights &weights, const std::string &name) {
    try {
        return weights.get(name);
    } catch (const Qwen3WeightsError &error) {
        throw Qwen3ModelError(error.what());
    }
}

void require_weight_shape(const Qwen3Weights &weights, const std::string &name,
                          const std::vector<std::size_t> &expected_shape) {
    const Tensor &value = get_model_weight(weights, name);
    if (!value.valid() || value.shape() != expected_shape) {
        throw Qwen3ModelError("Qwen3 model tensor '" + name +
                              "' does not have the configured shape");
    }
    if (value.type() != DataType::F32 && value.type() != DataType::BF16) {
        throw Qwen3ModelError("Qwen3 model tensor '" + name + "' must use F32 or BF16 storage");
    }
}

std::size_t expected_materialized_tensor_count(const Qwen3Config &config) {
    if (config.num_hidden_layers >
        (std::numeric_limits<std::size_t>::max() - kGlobalMaterializedTensorCount) /
            kLayerTensorCount) {
        throw Qwen3ModelError("Qwen3 configured tensor count overflows size_t");
    }
    return config.num_hidden_layers * kLayerTensorCount + kGlobalMaterializedTensorCount;
}

Tensor make_token_ids_tensor(const std::span<const std::size_t> token_ids,
                             const std::shared_ptr<memory::MemoryManager> &memory) {
    Tensor values = Tensor::allocate({1U, token_ids.size()}, DataType::F32, memory);
    for (std::size_t index = 0U; index < token_ids.size(); ++index) {
        values.set(index, static_cast<float>(token_ids[index]));
    }
    return values;
}

std::size_t greedy_argmax(const Tensor &logits, const std::size_t batch, const std::size_t sequence,
                          const std::size_t vocabulary) {
    const std::size_t offset = (batch * sequence + sequence - 1U) * vocabulary;
    std::size_t best_token = 0U;
    float best_logit = logits.get(offset);
    if (std::isnan(best_logit)) {
        throw Qwen3ModelError("Qwen3 greedy decoding encountered a NaN logit");
    }
    for (std::size_t token = 1U; token < vocabulary; ++token) {
        const float value = logits.get(offset + token);
        if (std::isnan(value)) {
            throw Qwen3ModelError("Qwen3 greedy decoding encountered a NaN logit");
        }
        // A strict comparison intentionally resolves ties to the smallest ID.
        if (value > best_logit) {
            best_logit = value;
            best_token = token;
        }
    }
    return best_token;
}

} // namespace

Qwen3KVCache::Qwen3KVCache(const std::size_t batch_size, const std::size_t layer_count,
                           std::weak_ptr<const std::uint8_t> owner)
    : batch_size_(batch_size), layers_(layer_count), owner_(std::move(owner)) {}

std::size_t Qwen3KVCache::batch_size() const noexcept { return batch_size_; }

std::size_t Qwen3KVCache::sequence_length() const noexcept { return sequence_length_; }

void Qwen3KVCache::reset() noexcept {
    for (LayerState &layer : layers_) {
        layer.key_segments.clear();
        layer.value_segments.clear();
        layer.segment_lengths.clear();
    }
    sequence_length_ = 0U;
}

Qwen3Model::Qwen3Model(Qwen3Weights weights)
    : weights_(std::move(weights)), cache_identity_(std::make_shared<const std::uint8_t>(0U)) {
    validate_weights();
}

const Qwen3Config &Qwen3Model::config() const noexcept { return weights_.config(); }

std::shared_ptr<memory::MemoryManager> Qwen3Model::memory_manager() const noexcept {
    return weights_.memory_manager();
}

Qwen3KVCache Qwen3Model::create_cache(const std::size_t batch_size) const {
    if (batch_size == 0U) {
        throw std::invalid_argument("Qwen3 KV cache batch size must be nonzero");
    }
    try {
        return Qwen3KVCache(batch_size, config().num_hidden_layers, cache_identity_);
    } catch (const std::bad_alloc &) {
        throw Qwen3ModelError("could not allocate Qwen3 KV cache metadata");
    }
}

Tensor Qwen3Model::forward(const Tensor &token_ids, Qwen3KVCache *const cache) const {
    try {
        if (!token_ids.valid() || token_ids.rank() != 2U || token_ids.type() != DataType::F32) {
            throw std::invalid_argument("Qwen3 model token IDs must be F32 [B,S]");
        }
        const std::size_t batch_size = token_ids.shape()[0];
        const std::size_t sequence_length = token_ids.shape()[1];
        if (batch_size == 0U || sequence_length == 0U) {
            throw std::invalid_argument("Qwen3 model requires a nonempty token batch and sequence");
        }

        const Qwen3Config &model_config = config();
        std::size_t past_length = 0U;
        if (cache != nullptr) {
            const std::shared_ptr<const std::uint8_t> cache_owner = cache->owner_.lock();
            if (!cache_owner || cache_owner != cache_identity_) {
                throw Qwen3ModelError("Qwen3 KV cache belongs to a different or expired model");
            }
            if (cache->batch_size_ != batch_size ||
                cache->layers_.size() != model_config.num_hidden_layers) {
                throw std::invalid_argument(
                    "Qwen3 KV cache batch or layer count does not match this input/model");
            }
            past_length = cache->sequence_length_;
            for (const Qwen3KVCache::LayerState &layer : cache->layers_) {
                if (past_length == 0U) {
                    if (!layer.key_segments.empty() || !layer.value_segments.empty() ||
                        !layer.segment_lengths.empty()) {
                        throw Qwen3ModelError(
                            "empty Qwen3 KV cache contains stale layer segments");
                    }
                    continue;
                }
                if (layer.key_segments.empty() ||
                    layer.key_segments.size() != layer.value_segments.size() ||
                    layer.key_segments.size() != layer.segment_lengths.size()) {
                    throw Qwen3ModelError(
                        "Qwen3 KV cache layer segment metadata is inconsistent with its cursor");
                }
                std::size_t layer_length = 0U;
                for (std::size_t segment = 0U; segment < layer.key_segments.size(); ++segment) {
                    const Tensor &key = layer.key_segments[segment];
                    const Tensor &value = layer.value_segments[segment];
                    const std::size_t used = layer.segment_lengths[segment];
                    if (!key.valid() || !value.valid() || key.rank() != 4U ||
                        value.rank() != 4U || key.type() != DataType::F32 ||
                        value.type() != DataType::F32 || key.shape() != value.shape() ||
                        key.shape()[0] != batch_size ||
                        key.shape()[1] != model_config.num_key_value_heads ||
                        key.shape()[2] < used || used == 0U ||
                        key.shape()[3] != model_config.head_dim ||
                        used > std::numeric_limits<std::size_t>::max() - layer_length) {
                        throw Qwen3ModelError(
                            "Qwen3 KV cache segment shape/dtype is inconsistent with its cursor");
                    }
                    layer_length += used;
                }
                if (layer_length != past_length) {
                    throw Qwen3ModelError(
                        "Qwen3 KV cache segment lengths are inconsistent with its cursor");
                }
            }
        }
        if (past_length > model_config.max_position_embeddings ||
            sequence_length > model_config.max_position_embeddings - past_length) {
            throw std::out_of_range("Qwen3 input exceeds max_position_embeddings");
        }
        const std::size_t total_length = past_length + sequence_length;

        const auto weight_memory = weights_.memory_manager();
        const auto input_memory = token_ids.memory_manager();
        if (weight_memory && input_memory && weight_memory != input_memory) {
            throw Qwen3ModelError(
                "token IDs and model weights must share one MemoryManager when both are accounted");
        }

        std::vector<std::size_t> query_positions(sequence_length);
        for (std::size_t index = 0U; index < sequence_length; ++index) {
            query_positions[index] = past_length + index;
        }
        std::vector<std::size_t> key_positions;
        if (cache != nullptr) {
            key_positions.resize(total_length);
            for (std::size_t index = 0U; index < total_length; ++index) {
                key_positions[index] = index;
            }
        }

        Tensor hidden_states =
            tensor::ops::embedding_lookup(weights_.get("model.embed_tokens.weight"), token_ids);
        std::vector<Qwen3KVCache::LayerState> next_cache;
        if (cache != nullptr) {
            next_cache.reserve(model_config.num_hidden_layers);
        }
        for (std::size_t layer_index = 0U; layer_index < model_config.num_hidden_layers;
             ++layer_index) {
            const Qwen3DecoderLayer layer(layer_index);
            if (cache == nullptr) {
                hidden_states = layer.forward(hidden_states, weights_, query_positions);
                continue;
            }

            const Qwen3KVCache::LayerState &past = cache->layers_[layer_index];
            std::vector<Tensor> next_keys;
            std::vector<Tensor> next_values;
            std::vector<std::size_t> next_segment_lengths;
            hidden_states = layer.forward_with_chunked_cache(
                hidden_states, weights_, query_positions, past.key_segments,
                past.value_segments, past.segment_lengths, past_length, key_positions, {},
                next_keys, next_values, next_segment_lengths);
            next_cache.push_back(Qwen3KVCache::LayerState{
                std::move(next_keys), std::move(next_values),
                std::move(next_segment_lengths)});
        }

        const float epsilon = static_cast<float>(model_config.rms_norm_eps);
        const Tensor normalized =
            tensor::ops::rms_norm(hidden_states, weights_.get("model.norm.weight"), epsilon);
        Tensor logits = tensor::ops::linear(weights_.get("lm_head.weight"), normalized);
        if (cache != nullptr) {
            cache->layers_ = std::move(next_cache);
            cache->sequence_length_ = total_length;
        }
        return logits;
    } catch (const std::bad_alloc &) {
        throw Qwen3ModelError(
            "Qwen3 model forward exhausted the shared memory budget or system memory");
    }
}

std::vector<std::size_t>
Qwen3Model::generate_greedy(const std::span<const std::size_t> prompt_token_ids,
                            const std::size_t max_new_tokens,
                            const std::optional<std::size_t> eos_token_id) const {
    try {
        std::vector<std::size_t> prompt(prompt_token_ids.begin(), prompt_token_ids.end());
        Qwen3GreedyGenerator generator =
            create_greedy_generator(std::move(prompt), max_new_tokens, eos_token_id);
        std::atomic_bool cancellation_requested{false};
        std::vector<std::size_t> generated;
        generated.reserve(max_new_tokens);
        std::size_t token_id = 0U;
        while (generator.next_token(token_id, cancellation_requested)) {
            generated.push_back(token_id);
        }
        return generated;
    } catch (const std::bad_alloc &) {
        throw Qwen3ModelError(
            "Qwen3 greedy generation exhausted the shared memory budget or system memory");
    }
}

Qwen3GreedyGenerator Qwen3Model::create_greedy_generator(
    std::vector<std::size_t> prompt_token_ids,
    const std::size_t max_new_tokens,
    const std::optional<std::size_t> eos_token_id) const {
    try {
        return Qwen3GreedyGenerator(*this, std::move(prompt_token_ids), max_new_tokens,
                                    eos_token_id);
    } catch (const std::bad_alloc &) {
        throw Qwen3ModelError(
            "could not allocate Qwen3 greedy generation state within the shared memory budget");
    }
}

Qwen3GreedyGenerator::Qwen3GreedyGenerator(
    const Qwen3Model &model,
    std::vector<std::size_t> prompt_token_ids,
    const std::size_t max_new_tokens,
    const std::optional<std::size_t> eos_token_id)
    : model_(&model), cache_(model.create_cache(1U)),
      prompt_token_ids_(std::move(prompt_token_ids)), eos_token_id_(eos_token_id),
      max_new_tokens_(max_new_tokens), prompt_token_count_(prompt_token_ids_.size()),
      context_limit_(model.config().max_position_embeddings) {
    const Qwen3Config &model_config = model.config();
    if (prompt_token_ids_.empty()) {
        throw std::invalid_argument("Qwen3 greedy generation requires a nonempty prompt");
    }
    if (prompt_token_ids_.size() > context_limit_) {
        throw std::out_of_range("Qwen3 prompt exceeds max_position_embeddings");
    }
    for (const std::size_t token_id : prompt_token_ids_) {
        if (token_id >= model_config.vocab_size) {
            throw std::out_of_range("Qwen3 prompt token ID is outside vocab_size");
        }
    }
    if (eos_token_id_ && *eos_token_id_ >= model_config.vocab_size) {
        throw std::out_of_range("Qwen3 EOS token ID is outside vocab_size");
    }
    const std::size_t available = context_limit_ - prompt_token_ids_.size();
    if (max_new_tokens_ > available) {
        throw std::out_of_range("Qwen3 generation exceeds max_position_embeddings");
    }
    if (max_new_tokens_ == 0U) {
        finish(Qwen3GenerationState::Completed);
    }
}

bool Qwen3GreedyGenerator::next_token(
    std::size_t &token_id,
    const std::atomic_bool &cancellation_requested) {
    if (state_ == Qwen3GenerationState::Completed ||
        state_ == Qwen3GenerationState::Cancelled || state_ == Qwen3GenerationState::Failed) {
        return false;
    }
    if (cancellation_requested.load(std::memory_order_acquire)) {
        finish(Qwen3GenerationState::Cancelled);
        return false;
    }

    state_ = Qwen3GenerationState::Running;
    try {
        if (!prompt_prefilled_) {
            Tensor input = make_token_ids_tensor(prompt_token_ids_, model_->memory_manager());
            logits_ = model_->forward(input, &cache_);
            prompt_prefilled_ = true;
        } else {
            const std::array<std::size_t, 1> input_token{{last_token_id_}};
            Tensor input = make_token_ids_tensor(input_token, model_->memory_manager());
            logits_ = model_->forward(input, &cache_);
        }
        // A forward is indivisible; cancellation requested while it ran is
        // observed here and the private cache is discarded before returning.
        if (cancellation_requested.load(std::memory_order_acquire)) {
            finish(Qwen3GenerationState::Cancelled);
            return false;
        }
        const std::size_t next =
            greedy_argmax(logits_, 0U, logits_.shape()[1], model_->config().vocab_size);
        if (cancellation_requested.load(std::memory_order_acquire)) {
            finish(Qwen3GenerationState::Cancelled);
            return false;
        }
        token_id = next;
        last_token_id_ = next;
        ++generated_token_count_;
        if ((eos_token_id_ && next == *eos_token_id_) ||
            generated_token_count_ == max_new_tokens_) {
            finish(Qwen3GenerationState::Completed);
        }
        return true;
    } catch (...) {
        finish(Qwen3GenerationState::Failed);
        throw;
    }
}

Qwen3GenerationState Qwen3GreedyGenerator::state() const noexcept { return state_; }

std::size_t Qwen3GreedyGenerator::generated_token_count() const noexcept {
    return generated_token_count_;
}

std::size_t Qwen3GreedyGenerator::max_new_tokens() const noexcept { return max_new_tokens_; }

std::size_t Qwen3GreedyGenerator::context_used() const noexcept {
    return prompt_token_count_ + generated_token_count_;
}

std::size_t Qwen3GreedyGenerator::context_limit() const noexcept { return context_limit_; }

void Qwen3GreedyGenerator::finish(const Qwen3GenerationState final_state) noexcept {
    state_ = final_state;
    cache_.reset();
    logits_ = Tensor{};
    std::vector<std::size_t>().swap(prompt_token_ids_);
}

void Qwen3Model::validate_weights() const {
    const Qwen3Config &model_config = weights_.config();
    try {
        model_config.validate();
    } catch (const Qwen3ConfigError &error) {
        throw Qwen3ModelError(error.what());
    }
    if (model_config.vocab_size > kLargestExactlyAddressableVocabulary) {
        throw Qwen3ModelError(
            "Qwen3 vocabulary exceeds the exact F32 token-ID range supported by Tensor");
    }
    const std::size_t expected_count = expected_materialized_tensor_count(model_config);
    if (weights_.tensor_count() != expected_count) {
        throw Qwen3ModelError("materialized Qwen3 weights do not match the configured tensor map");
    }

    require_weight_shape(weights_, "model.embed_tokens.weight",
                         {model_config.vocab_size, model_config.hidden_size});
    require_weight_shape(weights_, "model.norm.weight", {model_config.hidden_size});
    for (std::size_t layer = 0U; layer < model_config.num_hidden_layers; ++layer) {
        const std::string prefix = "model.layers." + std::to_string(layer) + ".";
        const std::string attention = prefix + "self_attn.";
        const std::string mlp = prefix + "mlp.";
        require_weight_shape(weights_, prefix + "input_layernorm.weight",
                             {model_config.hidden_size});
        require_weight_shape(weights_, prefix + "post_attention_layernorm.weight",
                             {model_config.hidden_size});
        require_weight_shape(weights_, attention + "q_proj.weight",
                             {model_config.q_projection_size(), model_config.hidden_size});
        require_weight_shape(weights_, attention + "k_proj.weight",
                             {model_config.kv_projection_size(), model_config.hidden_size});
        require_weight_shape(weights_, attention + "v_proj.weight",
                             {model_config.kv_projection_size(), model_config.hidden_size});
        require_weight_shape(weights_, attention + "o_proj.weight",
                             {model_config.hidden_size, model_config.q_projection_size()});
        require_weight_shape(weights_, attention + "q_norm.weight", {model_config.head_dim});
        require_weight_shape(weights_, attention + "k_norm.weight", {model_config.head_dim});
        require_weight_shape(weights_, mlp + "gate_proj.weight",
                             {model_config.intermediate_size, model_config.hidden_size});
        require_weight_shape(weights_, mlp + "up_proj.weight",
                             {model_config.intermediate_size, model_config.hidden_size});
        require_weight_shape(weights_, mlp + "down_proj.weight",
                             {model_config.hidden_size, model_config.intermediate_size});
    }
    require_weight_shape(weights_, "lm_head.weight",
                         {model_config.vocab_size, model_config.hidden_size});
    if (model_config.tie_word_embeddings &&
        get_model_weight(weights_, "model.embed_tokens.weight").data() !=
            get_model_weight(weights_, "lm_head.weight").data()) {
        throw Qwen3ModelError(
            "tied Qwen3 input/output embeddings do not share the same materialized storage");
    }
}

} // namespace jarvis::model
