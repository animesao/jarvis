#pragma once

#include "jarvis/tensor/tensor.h"

#include <algorithm>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <vector>

namespace jarvis::model::detail {

inline constexpr std::size_t kKVCacheSegmentTokens = 64U;

inline void append_cache_segments(
    const tensor::Tensor& current_key,
    const tensor::Tensor& current_value,
    const std::span<const tensor::Tensor> past_keys,
    const std::span<const tensor::Tensor> past_values,
    const std::span<const std::size_t> past_segment_lengths,
    const std::size_t past_length,
    const std::size_t maximum_length,
    const std::shared_ptr<memory::MemoryManager>& memory,
    std::vector<tensor::Tensor>& next_keys,
    std::vector<tensor::Tensor>& next_values,
    std::vector<std::size_t>& next_segment_lengths) {
    using tensor::DataType;
    using tensor::Tensor;

    if (past_keys.size() != past_values.size() ||
        past_keys.size() != past_segment_lengths.size()) {
        throw std::invalid_argument("Qwen3 KV-cache segment metadata lengths disagree");
    }
    if (!current_key.valid() || !current_value.valid() || current_key.rank() != 4U ||
        current_value.rank() != 4U || current_key.type() != DataType::F32 ||
        current_value.type() != DataType::F32) {
        throw std::invalid_argument("Qwen3 current K/V must be initialized rank-4 F32 tensors");
    }
    const std::size_t batch_size = current_key.shape()[0];
    const std::size_t key_heads = current_key.shape()[1];
    const std::size_t current_length = current_key.shape()[2];
    const std::size_t head_dim = current_key.shape()[3];
    if (current_value.shape() != current_key.shape() ||
        current_key.type() != DataType::F32 || current_value.type() != DataType::F32) {
        throw std::invalid_argument("Qwen3 current K/V must be matching F32 cache tensors");
    }
    if (current_length > std::numeric_limits<std::size_t>::max() - past_length ||
        past_length + current_length > maximum_length) {
        throw std::overflow_error("Qwen3 K/V cache append exceeds its checked length");
    }
    if (past_length == 0U) {
        if (!past_keys.empty() || !past_values.empty() || !past_segment_lengths.empty()) {
            throw std::invalid_argument("empty Qwen3 K/V cache contains segment metadata");
        }
        next_keys.push_back(current_key);
        next_values.push_back(current_value);
        next_segment_lengths.push_back(current_length);
        return;
    }

    next_keys.assign(past_keys.begin(), past_keys.end());
    next_values.assign(past_values.begin(), past_values.end());
    next_segment_lengths.assign(past_segment_lengths.begin(), past_segment_lengths.end());
    std::size_t copied_past_length = 0U;
    for (std::size_t segment = 0U; segment < next_keys.size(); ++segment) {
        if (!next_keys[segment].valid() || !next_values[segment].valid() ||
            next_keys[segment].rank() != 4U || next_values[segment].rank() != 4U ||
            next_keys[segment].type() != DataType::F32 ||
            next_values[segment].type() != DataType::F32 ||
            next_keys[segment].shape() != next_values[segment].shape() ||
            next_keys[segment].shape()[0] != batch_size ||
            next_keys[segment].shape()[1] != key_heads ||
            next_keys[segment].shape()[3] != head_dim ||
            next_segment_lengths[segment] > next_keys[segment].shape()[2] ||
            next_segment_lengths[segment] == 0U ||
            next_segment_lengths[segment] >
                std::numeric_limits<std::size_t>::max() - copied_past_length) {
            throw std::invalid_argument("Qwen3 cached K/V segment is malformed");
        }
        copied_past_length += next_segment_lengths[segment];
    }
    if (copied_past_length != past_length || next_keys.empty()) {
        throw std::invalid_argument("Qwen3 cached K/V segment lengths disagree with the cursor");
    }

    std::size_t appended = 0U;
    while (appended < current_length) {
        if (next_keys.empty() ||
            next_segment_lengths.back() == next_keys.back().shape()[2]) {
            const std::size_t current_absolute = past_length + appended;
            const std::size_t remaining_context = maximum_length - current_absolute;
            const std::size_t capacity = std::min(kKVCacheSegmentTokens, remaining_context);
            if (capacity == 0U) {
                throw std::overflow_error("Qwen3 K/V cache has no capacity for the append");
            }
            next_keys.push_back(Tensor::allocate(
                {batch_size, key_heads, capacity, head_dim}, DataType::F32, memory));
            next_values.push_back(Tensor::allocate(
                {batch_size, key_heads, capacity, head_dim}, DataType::F32, memory));
            next_segment_lengths.push_back(0U);
        }
        const std::size_t capacity = next_keys.back().shape()[2];
        const std::size_t used = next_segment_lengths.back();
        if (used > capacity) {
            throw std::invalid_argument("Qwen3 K/V cache segment used length exceeds capacity");
        }
        const std::size_t available = capacity - used;
        if (available == 0U) {
            throw std::logic_error("Qwen3 K/V cache append made no segment progress");
        }
        const std::size_t append_count = std::min(available, current_length - appended);
        for (std::size_t batch = 0U; batch < batch_size; ++batch) {
            for (std::size_t head = 0U; head < key_heads; ++head) {
                for (std::size_t position = 0U; position < append_count; ++position) {
                    const std::size_t source_position = appended + position;
                    const std::size_t destination_position = used + position;
                    for (std::size_t dimension = 0U; dimension < head_dim; ++dimension) {
                        const std::size_t source_offset =
                            ((batch * key_heads + head) * current_length + source_position) *
                                head_dim +
                            dimension;
                        const std::size_t destination_offset =
                            ((batch * key_heads + head) * capacity + destination_position) *
                                head_dim +
                            dimension;
                        next_keys.back().set(
                            destination_offset, current_key.get(source_offset));
                        next_values.back().set(
                            destination_offset, current_value.get(source_offset));
                    }
                }
            }
        }
        next_segment_lengths.back() += append_count;
        appended += append_count;
    }
}

}  // namespace jarvis::model::detail
