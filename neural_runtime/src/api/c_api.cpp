#include "jarvis/api/c_api.h"

#include "jarvis/model/qwen3_checkpoint.h"
#include "jarvis/model/qwen3_model.h"
#include "jarvis/model/qwen3_weights.h"
#include "jarvis/runtime/runtime.h"
#include "jarvis/tokenizer/chat_template.h"
#include "jarvis/tokenizer/incremental_decoder.h"
#include "jarvis/tokenizer/qwen3_tokenizer.h"
#include "jarvis/tokenizer/tokenizer_error.h"
#include "jarvis/tokenizer/unicode.h"
#include "jarvis/tensor/tensor.h"
#include "stop_sequence_filter.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <limits>
#include <locale>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

struct model_state final {
    explicit model_state(jarvis::model::Qwen3Weights weights)
        : implementation(std::move(weights)) {}

    jarvis::model::Qwen3Model implementation;
};

struct tokenizer_state final {
    tokenizer_state(jarvis::tokenizer::Qwen3Tokenizer tokenizer_value,
                    jarvis::tokenizer::Qwen3ChatTemplate renderer_value,
                    const std::uint32_t eos_value)
        : implementation(std::move(tokenizer_value)),
          renderer(std::move(renderer_value)), eos_token_id(eos_value) {}

    jarvis::tokenizer::Qwen3Tokenizer implementation;
    jarvis::tokenizer::Qwen3ChatTemplate renderer;
    std::uint32_t eos_token_id{0U};
};

struct runtime_state final {
    explicit runtime_state(const jarvis::runtime::RuntimeOptions &options)
        : implementation(options) {}

    std::atomic<bool> alive{true};
    jarvis::runtime::Runtime implementation;
    std::mutex error_mutex;
    std::string last_error;
    std::atomic<int> last_error_code{JARVIS_STATUS_OK};
    std::atomic<std::size_t> session_handles{0U};
    std::atomic<std::size_t> generation_handles{0U};
    std::atomic<std::size_t> active_generations{0U};
    std::atomic<std::size_t> tokenizer_handles{0U};
    std::atomic<std::size_t> text_generation_handles{0U};
    std::atomic<std::size_t> active_text_generations{0U};
    std::mutex model_mutex;
    std::weak_ptr<model_state> loaded_model;
};

constexpr std::size_t kMaximumModelPathBytes = 32U * 1024U;
constexpr std::string_view kCapabilitiesJson =
    R"json({"runtime_abi_version":1,"inference_api_version":1,"model_format":"Qwen3 config.json plus single-file or sharded Safetensors","token_id_type":"uint32","logits_type":"float32","model_loading":true,"token_id_forward":true,"independent_session_kv_cache":true,"session_reset":true,"greedy_generation":true,"token_id_streaming":true,"generation_cancellation":true,"session_operations_serialized":true,"generation_poll_operations_serialized":true,"generation_cancel_thread_safe":true,"concurrent_independent_sessions":true,"sampling":true,"text_generation_sampling":true,"tokenizer_integration":true,"tokenizer_assets_verified_at_load":true,"tokenizer_assets_provenance_verified":false,"chat_template_rendering":true,"stateful_text_decoding":true,"text_generation_api":true,"text_streaming_api":true,"text_stop_sequences":true,"text_generation":false,"official_qwen3_0_6b_checkpoint_validated":false})json";

void set_error(const std::shared_ptr<runtime_state> &state,
               const std::string_view message,
               const int status_code = -1) noexcept {
    if (!state) {
        return;
    }
    try {
        std::lock_guard<std::mutex> lock(state->error_mutex);
        if (message.empty()) {
            state->last_error.clear();
        } else {
            state->last_error.assign(message.data(), message.size());
        }
        if (status_code >= 0) {
            state->last_error_code.store(status_code, std::memory_order_release);
        }
    } catch (...) {
        // Error reporting is best-effort and never crosses the C ABI.
    }
}

jarvis_status_code fail(const std::shared_ptr<runtime_state> &state, const jarvis_status_code code,
                        const std::string_view message) noexcept {
    set_error(state, message, static_cast<int>(code));
    return code;
}

jarvis_status_code copy_utf8(const std::string_view value, char *buffer,
                             const std::size_t buffer_capacity,
                             std::size_t *required_bytes) noexcept {
    if (required_bytes == nullptr) {
        return JARVIS_STATUS_INVALID_ARGUMENT;
    }
    if (value.size() == std::numeric_limits<std::size_t>::max()) {
        return JARVIS_STATUS_INTERNAL_ERROR;
    }
    const std::size_t required = value.size() + 1U;
    *required_bytes = required;
    if (buffer == nullptr || buffer_capacity < required) {
        if (buffer != nullptr && buffer_capacity != 0U) {
            buffer[0] = '\0';
        }
        return JARVIS_STATUS_BUFFER_TOO_SMALL;
    }
    if (!value.empty()) {
        std::memcpy(buffer, value.data(), value.size());
    }
    buffer[value.size()] = '\0';
    return JARVIS_STATUS_OK;
}

jarvis::runtime::RuntimeOptions parse_runtime_options(const jarvis_runtime_options *options,
                                                      jarvis_status_code &status) noexcept {
    jarvis::runtime::RuntimeOptions parsed{};
    status = JARVIS_STATUS_OK;
    if (options == nullptr) {
        return parsed;
    }
    if (options->struct_size < sizeof(options->struct_size) ||
        options->struct_size <
            offsetof(jarvis_runtime_options, abi_version) + sizeof(options->abi_version)) {
        status = JARVIS_STATUS_INVALID_ARGUMENT;
        return parsed;
    }
    if (options->abi_version != JARVIS_RUNTIME_ABI_VERSION) {
        status = JARVIS_STATUS_ABI_MISMATCH;
        return parsed;
    }
    if (options->struct_size < sizeof(jarvis_runtime_options)) {
        status = JARVIS_STATUS_INVALID_ARGUMENT;
        return parsed;
    }
    if (options->memory_limit_bytes >
        static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())) {
        status = JARVIS_STATUS_INVALID_ARGUMENT;
        return parsed;
    }
    parsed.memory_limit_bytes = static_cast<std::size_t>(options->memory_limit_bytes);
    return parsed;
}

jarvis_status_code validate_model_options(const jarvis_model_options *options) noexcept {
    if (options == nullptr) {
        return JARVIS_STATUS_OK;
    }
    if (options->struct_size < sizeof(options->struct_size) ||
        options->struct_size <
            offsetof(jarvis_model_options, api_version) + sizeof(options->api_version) ||
        options->struct_size < sizeof(jarvis_model_options)) {
        return JARVIS_STATUS_INVALID_ARGUMENT;
    }
    if (options->api_version != JARVIS_INFERENCE_API_VERSION) {
        return JARVIS_STATUS_ABI_MISMATCH;
    }
    if (options->flags != 0U || options->reserved != 0U) {
        return JARVIS_STATUS_INVALID_ARGUMENT;
    }
    return JARVIS_STATUS_OK;
}

jarvis_status_code parse_session_options(const jarvis_session_options *options,
                                         std::size_t &batch_size) noexcept {
    batch_size = 1U;
    if (options == nullptr) {
        return JARVIS_STATUS_OK;
    }
    if (options->struct_size < sizeof(options->struct_size) ||
        options->struct_size <
            offsetof(jarvis_session_options, api_version) + sizeof(options->api_version) ||
        options->struct_size < sizeof(jarvis_session_options)) {
        return JARVIS_STATUS_INVALID_ARGUMENT;
    }
    if (options->api_version != JARVIS_INFERENCE_API_VERSION) {
        return JARVIS_STATUS_ABI_MISMATCH;
    }
    const std::uint64_t requested = options->batch_size == 0U ? 1U : options->batch_size;
    if constexpr (sizeof(std::size_t) < sizeof(std::uint64_t)) {
        if (requested > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())) {
            return JARVIS_STATUS_INVALID_ARGUMENT;
        }
    }
    batch_size = static_cast<std::size_t>(requested);
    return JARVIS_STATUS_OK;
}

bool bounded_path_length(const char *path, std::size_t &length) noexcept {
    if (path == nullptr) {
        return false;
    }
    for (length = 0U; length <= kMaximumModelPathBytes; ++length) {
        if (path[length] == '\0') {
            return length != 0U;
        }
    }
    return false;
}

std::filesystem::path path_from_utf8(const std::string_view value) {
    std::u8string encoded;
    encoded.reserve(value.size());
    for (const unsigned char byte : value) {
        encoded.push_back(static_cast<char8_t>(byte));
    }
    return std::filesystem::path(encoded);
}

bool checked_multiply(const std::size_t lhs, const std::size_t rhs, std::size_t &result) noexcept {
    if (lhs != 0U && rhs > std::numeric_limits<std::size_t>::max() / lhs) {
        return false;
    }
    result = lhs * rhs;
    return true;
}

bool checked_size_to_u64(const std::size_t value, std::uint64_t &result) noexcept {
    if constexpr (sizeof(std::size_t) > sizeof(std::uint64_t)) {
        if (value > static_cast<std::size_t>(std::numeric_limits<std::uint64_t>::max())) {
            return false;
        }
    }
    result = static_cast<std::uint64_t>(value);
    return true;
}

bool model_is_live(const std::shared_ptr<runtime_state> &runtime,
                   const std::shared_ptr<model_state> &model) noexcept {
    if (!runtime || !model || !runtime->alive.load(std::memory_order_acquire) ||
        !runtime->implementation.model_loaded()) {
        return false;
    }
    try {
        std::lock_guard<std::mutex> lock(runtime->model_mutex);
        const std::shared_ptr<model_state> active = runtime->loaded_model.lock();
        return active && active == model;
    } catch (...) {
        return false;
    }
}

std::string runtime_status_json(const std::shared_ptr<runtime_state> &state) {
    std::string result = state->implementation.status_json();
    if (result.empty() || result.back() != '}') {
        throw std::runtime_error("runtime status JSON has an invalid shape");
    }
    result.pop_back();
    const auto memory = state->implementation.memory_manager();
    result += ",\"runtime_library_available\":true,\"inference_api_version\":" +
              std::to_string(JARVIS_INFERENCE_API_VERSION);
    result += ",\"model_state\":\"";
    result += state->implementation.model_loaded() ? "loaded" : "unloaded";
    const std::size_t tokenizer_handles =
        state->tokenizer_handles.load(std::memory_order_acquire);
    result += "\",\"tokenizer_ready\":";
    result += tokenizer_handles != 0U ? "true" : "false";
    result += ",\"tokenizer_integration\":true,\"text_generation_api\":true"
              ",\"tokenizer_assets_provenance_verified\":false"
              ",\"text_generation_ready\":false,\"official_checkpoint_validated\":false";
    result += ",\"open_tokenizer_handles\":" + std::to_string(tokenizer_handles);
    result += ",\"open_text_generation_handles\":" +
              std::to_string(state->text_generation_handles.load(std::memory_order_acquire));
    result += ",\"active_text_generations\":" +
              std::to_string(state->active_text_generations.load(std::memory_order_acquire));
    result += ",\"open_session_handles\":" +
              std::to_string(state->session_handles.load(std::memory_order_acquire));
    result += ",\"generation_handles\":" +
              std::to_string(state->generation_handles.load(std::memory_order_acquire));
    result += ",\"active_generations\":" +
              std::to_string(state->active_generations.load(std::memory_order_acquire));
    result += ",\"memory_peak_used_bytes\":" +
              std::to_string(memory->peak_used_bytes());
    result += ",\"allocation_failures\":" +
              std::to_string(memory->allocation_failures());
    result += ",\"last_error_code\":" +
              std::to_string(state->last_error_code.load(std::memory_order_acquire));
    result.push_back('}');
    return result;
}

std::string model_status_json(const jarvis::model::Qwen3Model &model) {
    const jarvis::model::Qwen3Config &config = model.config();
    const auto memory = model.memory_manager();
    std::ostringstream output;
    output.imbue(std::locale::classic());
    output << "{\"api_version\":" << JARVIS_INFERENCE_API_VERSION
           << ",\"state\":\"ready\",\"model_type\":\"qwen3\",\"model_loaded\":true"
           << ",\"production_model_validated\":false"
           << ",\"tokenizer_assets_provenance_verified\":false"
           << ",\"text_generation_ready\":false"
           << ",\"memory_used_bytes\":" << memory->used_bytes()
           << ",\"memory_peak_used_bytes\":" << memory->peak_used_bytes()
           << ",\"memory_limit_bytes\":" << memory->limit_bytes()
           << ",\"allocation_failures\":" << memory->allocation_failures()
           << ",\"hidden_size\":" << config.hidden_size
           << ",\"intermediate_size\":" << config.intermediate_size
           << ",\"num_hidden_layers\":" << config.num_hidden_layers
           << ",\"num_attention_heads\":" << config.num_attention_heads
           << ",\"num_key_value_heads\":" << config.num_key_value_heads
           << ",\"head_dim\":" << config.head_dim << ",\"vocab_size\":" << config.vocab_size
           << ",\"max_position_embeddings\":" << config.max_position_embeddings << '}';
    return output.str();
}

jarvis_status_code write_model_config(jarvis_model_config *output,
                                      const jarvis::model::Qwen3Config &config) noexcept {
    jarvis_model_config value{};
    value.struct_size = static_cast<std::uint32_t>(sizeof(value));
    value.api_version = JARVIS_INFERENCE_API_VERSION;
    if (!checked_size_to_u64(config.hidden_size, value.hidden_size) ||
        !checked_size_to_u64(config.intermediate_size, value.intermediate_size) ||
        !checked_size_to_u64(config.num_hidden_layers, value.num_hidden_layers) ||
        !checked_size_to_u64(config.num_attention_heads, value.num_attention_heads) ||
        !checked_size_to_u64(config.num_key_value_heads, value.num_key_value_heads) ||
        !checked_size_to_u64(config.head_dim, value.head_dim) ||
        !checked_size_to_u64(config.vocab_size, value.vocab_size) ||
        !checked_size_to_u64(config.max_position_embeddings, value.max_position_embeddings)) {
        return JARVIS_STATUS_INTERNAL_ERROR;
    }
    value.rms_norm_eps = config.rms_norm_eps;
    value.rope_theta = config.rope_theta;
    value.partial_rotary_factor = config.partial_rotary_factor;
    value.attention_dropout = config.attention_dropout;
    value.tie_word_embeddings = config.tie_word_embeddings ? 1U : 0U;
    value.attention_bias = config.attention_bias ? 1U : 0U;
    value.use_sliding_window = config.use_sliding_window ? 1U : 0U;
    *output = value;
    return JARVIS_STATUS_OK;
}

jarvis_status_code exception_status_for_load(const std::exception &error) noexcept {
    const std::string_view message(error.what() == nullptr ? "" : error.what());
    if (message.find("memory budget") != std::string_view::npos ||
        message.find("system memory") != std::string_view::npos ||
        message.find("out of memory") != std::string_view::npos) {
        return JARVIS_STATUS_OUT_OF_MEMORY;
    }
    return JARVIS_STATUS_MODEL_LOAD_FAILED;
}

jarvis_status_code tokenizer_error_status(
    const jarvis::tokenizer::TokenizerError &error,
    const bool template_operation = false) noexcept {
    using jarvis::tokenizer::TokenizerErrorCode;
    switch (error.code()) {
        case TokenizerErrorCode::invalid_utf8:
            return JARVIS_STATUS_INVALID_UTF8;
        case TokenizerErrorCode::unknown_token:
            return JARVIS_STATUS_UNKNOWN_TOKEN;
        case TokenizerErrorCode::unsupported_profile:
            return template_operation ? JARVIS_STATUS_TEMPLATE_UNSUPPORTED
                                      : JARVIS_STATUS_TOKENIZER_LOAD_FAILED;
        case TokenizerErrorCode::io_error:
        case TokenizerErrorCode::size_limit:
        case TokenizerErrorCode::integrity_mismatch:
            return JARVIS_STATUS_TOKENIZER_LOAD_FAILED;
        case TokenizerErrorCode::invalid_data:
            return template_operation ? JARVIS_STATUS_INVALID_ARGUMENT
                                      : JARVIS_STATUS_TOKENIZER_LOAD_FAILED;
    }
    return JARVIS_STATUS_INTERNAL_ERROR;
}

constexpr std::size_t kMaximumTextInputBytes = 16U * 1024U * 1024U;
constexpr std::size_t kMaximumChatMessages = 4096U;

bool make_text_view(const char *data, const std::size_t bytes,
                    std::string_view &view) noexcept {
    if ((data == nullptr && bytes != 0U) || bytes > kMaximumTextInputBytes) {
        return false;
    }
    view = std::string_view(data == nullptr ? "" : data, bytes);
    return true;
}

jarvis_status_code parse_chat_options(
    const jarvis_chat_template_options *options,
    jarvis::tokenizer::ChatTemplateOptions &parsed) noexcept {
    if (options == nullptr) {
        parsed = jarvis::tokenizer::ChatTemplateOptions{};
        return JARVIS_STATUS_OK;
    }
    if (options->struct_size < sizeof(jarvis_chat_template_options)) {
        return JARVIS_STATUS_INVALID_ARGUMENT;
    }
    if (options->api_version != JARVIS_INFERENCE_API_VERSION) {
        return JARVIS_STATUS_ABI_MISMATCH;
    }
    if (options->add_generation_prompt > 1U || options->enable_thinking > 1U) {
        return JARVIS_STATUS_INVALID_ARGUMENT;
    }
    parsed.add_generation_prompt = options->add_generation_prompt != 0U;
    parsed.enable_thinking = options->enable_thinking != 0U;
    return JARVIS_STATUS_OK;
}

constexpr std::size_t kMaximumStopSequenceCount = 16U;
constexpr std::size_t kMaximumStopSequenceBytes = 1024U;
constexpr std::size_t kMaximumTotalStopSequenceBytes = 16U * 1024U;

jarvis_status_code parse_text_generation_options(
    const jarvis_text_generation_options *options,
    std::vector<std::string> &stop_sequences,
    jarvis::model::Qwen3SamplingOptions &sampling) {
    sampling = jarvis::model::Qwen3SamplingOptions{};
    if (options == nullptr) {
        return JARVIS_STATUS_OK;
    }
    // The pre-sampling layout ended at stop_sequence_count. A struct_size
    // below that minimum is malformed; a size that covers the legacy fields
    // but not the sampling tail still means greedy defaults.
    if (options->struct_size <
        static_cast<std::uint32_t>(offsetof(jarvis_text_generation_options, temperature))) {
        return JARVIS_STATUS_INVALID_ARGUMENT;
    }
    if (options->api_version != JARVIS_INFERENCE_API_VERSION) {
        return JARVIS_STATUS_ABI_MISMATCH;
    }
    if (options->stop_sequence_count > kMaximumStopSequenceCount ||
        (options->stop_sequence_count != 0U && options->stop_sequences == nullptr)) {
        return JARVIS_STATUS_INVALID_ARGUMENT;
    }

    std::size_t total_bytes = 0U;
    stop_sequences.reserve(options->stop_sequence_count);
    for (std::size_t index = 0U; index < options->stop_sequence_count; ++index) {
        const jarvis_utf8_span &span = options->stop_sequences[index];
        if (span.data == nullptr || span.bytes == 0U ||
            span.bytes > kMaximumStopSequenceBytes ||
            span.bytes > kMaximumTotalStopSequenceBytes - total_bytes) {
            return JARVIS_STATUS_INVALID_ARGUMENT;
        }
        const std::string_view value(span.data, span.bytes);
        if (!jarvis::tokenizer::unicode::is_valid_utf8(value)) {
            return JARVIS_STATUS_INVALID_UTF8;
        }
        if (value.find('\0') != std::string_view::npos) {
            return JARVIS_STATUS_INVALID_ARGUMENT;
        }
        total_bytes += span.bytes;
        if (std::find(stop_sequences.begin(), stop_sequences.end(), value) ==
            stop_sequences.end()) {
            stop_sequences.emplace_back(value);
        }
    }
    if (options->struct_size >= sizeof(jarvis_text_generation_options)) {
        // All-zero sampling fields are the legacy aggregate form; they mean
        // greedy defaults (notably top_p 0.0, which would be invalid on its
        // own). Any other combination must validate as real sampling options.
        const bool all_zero = options->temperature == 0.0 && options->top_k == 0U &&
                              options->top_p == 0.0 && options->has_seed == 0U &&
                              options->reserved == 0U && options->seed == 0U;
        if (all_zero) {
            return JARVIS_STATUS_OK;
        }
        if (options->reserved != 0U || options->has_seed > 1U ||
            !std::isfinite(options->temperature) || options->temperature < 0.0 ||
            !std::isfinite(options->top_p) || options->top_p <= 0.0 || options->top_p > 1.0) {
            return JARVIS_STATUS_INVALID_ARGUMENT;
        }
        sampling.temperature = options->temperature;
        sampling.top_k = static_cast<std::size_t>(options->top_k);
        sampling.top_p = options->top_p;
        if (options->has_seed != 0U) {
            sampling.seed = options->seed;
        }
    }
    return JARVIS_STATUS_OK;
}

} // namespace

struct jarvis_runtime final {
    explicit jarvis_runtime(const jarvis::runtime::RuntimeOptions &options)
        : state(std::make_shared<runtime_state>(options)) {}

    std::shared_ptr<runtime_state> state;
};

struct jarvis_model final {
    std::shared_ptr<runtime_state> runtime;
    std::shared_ptr<model_state> implementation;
};

struct jarvis_tokenizer final {
    jarvis_tokenizer(std::shared_ptr<runtime_state> runtime_state_value,
                     std::shared_ptr<tokenizer_state> tokenizer_state_value)
        : runtime(std::move(runtime_state_value)),
          implementation(std::move(tokenizer_state_value)) {
        runtime->tokenizer_handles.fetch_add(1U, std::memory_order_relaxed);
    }

    ~jarvis_tokenizer() {
        runtime->tokenizer_handles.fetch_sub(1U, std::memory_order_relaxed);
    }

    std::shared_ptr<runtime_state> runtime;
    std::shared_ptr<tokenizer_state> implementation;
};

struct jarvis_session final {
    jarvis_session(std::shared_ptr<runtime_state> runtime_state_value,
                   const std::shared_ptr<model_state> &model_state_value,
                   jarvis::model::Qwen3KVCache cache_value)
        : runtime(std::move(runtime_state_value)), model(model_state_value),
          cache(std::move(cache_value)) {
        runtime->session_handles.fetch_add(1U, std::memory_order_relaxed);
    }

    ~jarvis_session() {
        runtime->session_handles.fetch_sub(1U, std::memory_order_relaxed);
    }

    std::shared_ptr<runtime_state> runtime;
    std::weak_ptr<model_state> model;
    jarvis::model::Qwen3KVCache cache;
    std::mutex operation_mutex;
};

struct jarvis_generation final {
    jarvis_generation(std::shared_ptr<runtime_state> runtime_state_value,
                      std::shared_ptr<model_state> model_state_value,
                      jarvis::model::Qwen3GreedyGenerator generator_value)
        : runtime(std::move(runtime_state_value)), model(std::move(model_state_value)),
          generator(std::move(generator_value)) {
        runtime->generation_handles.fetch_add(1U, std::memory_order_relaxed);
        if (generator.state() == jarvis::model::Qwen3GenerationState::Ready ||
            generator.state() == jarvis::model::Qwen3GenerationState::Running) {
            runtime->active_generations.fetch_add(1U, std::memory_order_relaxed);
            active_counted = true;
        }
    }

    ~jarvis_generation() {
        if (active_counted) {
            runtime->active_generations.fetch_sub(1U, std::memory_order_relaxed);
        }
        runtime->generation_handles.fetch_sub(1U, std::memory_order_relaxed);
    }

    void synchronize_activity_count() noexcept {
        const auto state = generator.state();
        if (active_counted && state != jarvis::model::Qwen3GenerationState::Ready &&
            state != jarvis::model::Qwen3GenerationState::Running) {
            runtime->active_generations.fetch_sub(1U, std::memory_order_relaxed);
            active_counted = false;
        }
    }

    std::shared_ptr<runtime_state> runtime;
    std::shared_ptr<model_state> model;
    jarvis::model::Qwen3GreedyGenerator generator;
    std::atomic_bool cancellation_requested{false};
    std::atomic_bool model_expired{false};
    std::mutex operation_mutex;
    bool active_counted{false};
};

struct jarvis_text_generation final {
    jarvis_text_generation(
        std::shared_ptr<runtime_state> runtime_state_value,
        std::shared_ptr<model_state> model_state_value,
        std::shared_ptr<tokenizer_state> tokenizer_state_value,
        std::unique_ptr<jarvis_generation> generation_value,
        const std::size_t prompt_count,
        const std::size_t requested_max,
        const std::size_t effective_max,
        const std::size_t context_limit_value,
        const std::uint32_t eos_value,
        const std::uint32_t initial_state,
        const std::uint32_t initial_reason,
        std::vector<std::string> stop_sequence_values)
        : runtime(std::move(runtime_state_value)), model(std::move(model_state_value)),
          tokenizer(std::move(tokenizer_state_value)),
          generation(std::move(generation_value)),
          decoder(tokenizer->implementation, true),
          stop_filter(std::move(stop_sequence_values)), prompt_token_count(prompt_count),
          requested_max_new_tokens(requested_max),
          effective_max_new_tokens(effective_max), context_limit(context_limit_value),
          eos_token_id(eos_value), state(initial_state), stop_reason(initial_reason) {
        runtime->tokenizer_handles.fetch_add(1U, std::memory_order_relaxed);
        runtime->text_generation_handles.fetch_add(1U, std::memory_order_relaxed);
        if (state == JARVIS_TEXT_GENERATION_READY ||
            state == JARVIS_TEXT_GENERATION_RUNNING) {
            runtime->active_text_generations.fetch_add(1U, std::memory_order_relaxed);
            active_counted = true;
        }
    }

    ~jarvis_text_generation() {
        if (active_counted) {
            runtime->active_text_generations.fetch_sub(1U, std::memory_order_relaxed);
        }
        runtime->text_generation_handles.fetch_sub(1U, std::memory_order_relaxed);
        runtime->tokenizer_handles.fetch_sub(1U, std::memory_order_relaxed);
    }

    void synchronize_activity_count() noexcept {
        const bool active = state == JARVIS_TEXT_GENERATION_READY ||
                            state == JARVIS_TEXT_GENERATION_RUNNING;
        if (active_counted && !active) {
            runtime->active_text_generations.fetch_sub(1U, std::memory_order_relaxed);
            active_counted = false;
        } else if (!active_counted && active) {
            runtime->active_text_generations.fetch_add(1U, std::memory_order_relaxed);
            active_counted = true;
        }
    }

    void flush_decoder() {
        if (!decoder_finished) {
            const std::string tail = decoder.finish();
            const jarvis::api::StopSequenceAppendResult result = stop_filter.append(tail);
            pending_text.append(result.text);
            if (result.matched) {
                stop_sequence_matched = true;
            }
            decoder_finished = true;
        }
        pending_text.append(stop_filter.finish());
    }

    std::shared_ptr<runtime_state> runtime;
    std::shared_ptr<model_state> model;
    std::shared_ptr<tokenizer_state> tokenizer;
    std::unique_ptr<jarvis_generation> generation;
    jarvis::tokenizer::Qwen3IncrementalDecoder decoder;
    jarvis::api::StopSequenceFilter stop_filter;
    std::mutex operation_mutex;
    std::string pending_text;
    std::size_t prompt_token_count{0U};
    std::size_t requested_max_new_tokens{0U};
    std::size_t effective_max_new_tokens{0U};
    std::size_t context_limit{0U};
    std::uint32_t eos_token_id{0U};
    std::uint32_t state{JARVIS_TEXT_GENERATION_READY};
    std::uint32_t stop_reason{JARVIS_TEXT_STOP_NONE};
    std::uint32_t error_code{JARVIS_STATUS_OK};
    bool decoder_finished{false};
    bool stop_sequence_matched{false};
    bool active_counted{false};
};

namespace {

bool text_generation_is_active(const jarvis_text_generation &generation) noexcept {
    return generation.state == JARVIS_TEXT_GENERATION_READY ||
           generation.state == JARVIS_TEXT_GENERATION_RUNNING;
}

void discard_token_generation_after_stop(jarvis_generation &generation) {
    std::lock_guard<std::mutex> operation_lock(generation.operation_mutex);
    const auto state = generation.generator.state();
    if (state == jarvis::model::Qwen3GenerationState::Ready ||
        state == jarvis::model::Qwen3GenerationState::Running) {
        generation.cancellation_requested.store(true, std::memory_order_release);
        std::size_t discarded_token = 0U;
        (void)generation.generator.next_token(
            discarded_token, generation.cancellation_requested);
    }
    generation.synchronize_activity_count();
}

void terminate_text_generation(jarvis_text_generation &generation,
                               const std::uint32_t requested_state,
                               const std::uint32_t requested_reason,
                               const std::uint32_t requested_error_code) {
    generation.flush_decoder();
    const bool completed =
        requested_state == JARVIS_TEXT_GENERATION_COMPLETED &&
        generation.stop_sequence_matched;
    generation.state = completed
        ? static_cast<std::uint32_t>(JARVIS_TEXT_GENERATION_COMPLETED)
        : requested_state;
    generation.stop_reason = completed
        ? static_cast<std::uint32_t>(JARVIS_TEXT_STOP_SEQUENCE)
        : requested_reason;
    generation.error_code = completed
        ? static_cast<std::uint32_t>(JARVIS_STATUS_OK)
        : requested_error_code;
    generation.synchronize_activity_count();
}

void complete_text_generation(jarvis_text_generation &generation,
                              const bool eos) {
    const std::uint32_t state =
        !eos && generation.requested_max_new_tokens >
                    generation.effective_max_new_tokens
            ? JARVIS_TEXT_GENERATION_PARTIAL
            : JARVIS_TEXT_GENERATION_COMPLETED;
    const std::uint32_t reason = eos
        ? JARVIS_TEXT_STOP_EOS
        : state == JARVIS_TEXT_GENERATION_PARTIAL
            ? JARVIS_TEXT_STOP_CONTEXT_EXHAUSTED
            : JARVIS_TEXT_STOP_MAX_NEW_TOKENS;
    terminate_text_generation(generation, state, reason, JARVIS_STATUS_OK);
}

}  // namespace

extern "C" {

uint32_t jarvis_get_abi_version(void) { return JARVIS_RUNTIME_ABI_VERSION; }

uint32_t jarvis_get_inference_api_version(void) { return JARVIS_INFERENCE_API_VERSION; }

jarvis_status_code jarvis_runtime_create(const jarvis_runtime_options *options,
                                         jarvis_runtime **out_runtime) {
    if (out_runtime == nullptr) {
        return JARVIS_STATUS_INVALID_ARGUMENT;
    }
    *out_runtime = nullptr;

    jarvis_status_code parse_status = JARVIS_STATUS_OK;
    const auto runtime_options = parse_runtime_options(options, parse_status);
    if (parse_status != JARVIS_STATUS_OK) {
        return parse_status;
    }
    try {
        *out_runtime = new jarvis_runtime(runtime_options);
        return JARVIS_STATUS_OK;
    } catch (const std::bad_alloc &) {
        return JARVIS_STATUS_OUT_OF_MEMORY;
    } catch (...) {
        return JARVIS_STATUS_INTERNAL_ERROR;
    }
}

void jarvis_runtime_destroy(jarvis_runtime *runtime) {
    if (runtime == nullptr) {
        return;
    }
    const std::shared_ptr<runtime_state> state = runtime->state;
    state->alive.store(false, std::memory_order_release);
    state->implementation.set_model_loaded(false);
    try {
        std::lock_guard<std::mutex> lock(state->model_mutex);
        state->loaded_model.reset();
    } catch (...) {
        // The shared state still marks every child handle as expired.
    }
    delete runtime;
}

jarvis_status_code jarvis_get_runtime_status(jarvis_runtime *runtime, char *buffer,
                                             const size_t buffer_capacity, size_t *required_bytes) {
    if (runtime == nullptr || required_bytes == nullptr) {
        return JARVIS_STATUS_INVALID_ARGUMENT;
    }
    try {
        const std::string status = runtime_status_json(runtime->state);
        const jarvis_status_code result =
            copy_utf8(status, buffer, buffer_capacity, required_bytes);
        if (result != JARVIS_STATUS_OK && result != JARVIS_STATUS_BUFFER_TOO_SMALL) {
            set_error(runtime->state, "could not copy runtime status to caller buffer");
        }
        return result;
    } catch (const std::bad_alloc &) {
        return fail(runtime->state, JARVIS_STATUS_OUT_OF_MEMORY,
                    "out of memory while creating runtime status");
    } catch (const std::exception &error) {
        return fail(runtime->state, JARVIS_STATUS_INTERNAL_ERROR, error.what());
    } catch (...) {
        return fail(runtime->state, JARVIS_STATUS_INTERNAL_ERROR,
                    "unknown error while creating runtime status");
    }
}

jarvis_status_code jarvis_get_last_error(jarvis_runtime *runtime, char *buffer,
                                         const size_t buffer_capacity, size_t *required_bytes) {
    if (runtime == nullptr || required_bytes == nullptr) {
        return JARVIS_STATUS_INVALID_ARGUMENT;
    }
    try {
        std::string message;
        {
            std::lock_guard<std::mutex> lock(runtime->state->error_mutex);
            message = runtime->state->last_error;
        }
        return copy_utf8(message, buffer, buffer_capacity, required_bytes);
    } catch (const std::bad_alloc &) {
        return JARVIS_STATUS_OUT_OF_MEMORY;
    } catch (...) {
        return JARVIS_STATUS_INTERNAL_ERROR;
    }
}

jarvis_status_code jarvis_clear_last_error(jarvis_runtime *runtime) {
    if (runtime == nullptr) {
        return JARVIS_STATUS_INVALID_ARGUMENT;
    }
    try {
        std::lock_guard<std::mutex> lock(runtime->state->error_mutex);
        runtime->state->last_error.clear();
        runtime->state->last_error_code.store(JARVIS_STATUS_OK, std::memory_order_release);
        return JARVIS_STATUS_OK;
    } catch (...) {
        return JARVIS_STATUS_INTERNAL_ERROR;
    }
}

jarvis_status_code jarvis_get_capabilities(char *buffer, const size_t buffer_capacity,
                                           size_t *required_bytes) {
    return copy_utf8(kCapabilitiesJson, buffer, buffer_capacity, required_bytes);
}

jarvis_status_code jarvis_tokenizer_load(jarvis_runtime *runtime,
                                         const char *asset_directory,
                                         jarvis_tokenizer **out_tokenizer) {
    if (out_tokenizer == nullptr) {
        return runtime == nullptr ? JARVIS_STATUS_INVALID_ARGUMENT
                                  : fail(runtime->state, JARVIS_STATUS_INVALID_ARGUMENT,
                                         "out_tokenizer must not be NULL");
    }
    *out_tokenizer = nullptr;
    if (runtime == nullptr) {
        return JARVIS_STATUS_INVALID_ARGUMENT;
    }
    if (!runtime->state->alive.load(std::memory_order_acquire)) {
        return fail(runtime->state, JARVIS_STATUS_HANDLE_EXPIRED,
                    "runtime has been destroyed; tokenizer loading is unavailable");
    }
    std::size_t path_length = 0U;
    if (!bounded_path_length(asset_directory, path_length)) {
        return fail(runtime->state, JARVIS_STATUS_INVALID_ARGUMENT,
                    "asset_directory must be a nonempty UTF-8 path shorter than 32769 bytes");
    }
    try {
        const std::string path_bytes(asset_directory, path_length);
        if (!jarvis::tokenizer::unicode::is_valid_utf8(path_bytes)) {
            return fail(runtime->state, JARVIS_STATUS_INVALID_UTF8,
                        "tokenizer asset directory is not valid UTF-8");
        }
        const std::filesystem::path path = path_from_utf8(path_bytes);
        jarvis::tokenizer::Qwen3Tokenizer tokenizer =
            jarvis::tokenizer::Qwen3Tokenizer::load(path);
        jarvis::tokenizer::Qwen3ChatTemplate renderer =
            jarvis::tokenizer::Qwen3ChatTemplate::from_config(tokenizer.config());
        if (!tokenizer.config().eos_token()) {
            return fail(runtime->state, JARVIS_STATUS_TOKENIZER_LOAD_FAILED,
                        "pinned Qwen3 tokenizer has no configured EOS token");
        }
        const std::optional<std::uint32_t> eos =
            tokenizer.id_for_token(*tokenizer.config().eos_token());
        if (!eos || !tokenizer.added_tokens().is_special(*eos)) {
            return fail(runtime->state, JARVIS_STATUS_TOKENIZER_LOAD_FAILED,
                        "pinned Qwen3 EOS token is absent or not marked special");
        }
        auto state = std::make_shared<tokenizer_state>(
            std::move(tokenizer), std::move(renderer), *eos);
        *out_tokenizer = new jarvis_tokenizer(runtime->state, std::move(state));
        return JARVIS_STATUS_OK;
    } catch (const std::bad_alloc &) {
        return fail(runtime->state, JARVIS_STATUS_OUT_OF_MEMORY,
                    "not enough memory to load the pinned Qwen3 tokenizer");
    } catch (const jarvis::tokenizer::TokenizerError &error) {
        return fail(runtime->state, JARVIS_STATUS_TOKENIZER_LOAD_FAILED, error.what());
    } catch (const std::exception &error) {
        return fail(runtime->state, JARVIS_STATUS_TOKENIZER_LOAD_FAILED, error.what());
    } catch (...) {
        return fail(runtime->state, JARVIS_STATUS_TOKENIZER_LOAD_FAILED,
                    "unknown error while loading the pinned Qwen3 tokenizer");
    }
}

void jarvis_tokenizer_destroy(jarvis_tokenizer *tokenizer) { delete tokenizer; }

jarvis_status_code jarvis_tokenizer_get_info(jarvis_tokenizer *tokenizer,
                                             jarvis_tokenizer_info *info) {
    if (tokenizer == nullptr || info == nullptr) {
        return tokenizer == nullptr ? JARVIS_STATUS_INVALID_ARGUMENT
                                    : fail(tokenizer->runtime, JARVIS_STATUS_INVALID_ARGUMENT,
                                           "tokenizer info output must not be NULL");
    }
    if (!tokenizer->runtime->alive.load(std::memory_order_acquire)) {
        return fail(tokenizer->runtime, JARVIS_STATUS_HANDLE_EXPIRED,
                    "runtime has been destroyed; tokenizer handle is expired");
    }
    if (info->struct_size < sizeof(jarvis_tokenizer_info)) {
        return fail(tokenizer->runtime, JARVIS_STATUS_INVALID_ARGUMENT,
                    "jarvis_tokenizer_info.struct_size is too small");
    }
    if (info->api_version != JARVIS_INFERENCE_API_VERSION) {
        return fail(tokenizer->runtime, JARVIS_STATUS_ABI_MISMATCH,
                    "unsupported inference API version in tokenizer info output");
    }
    const auto &implementation = tokenizer->implementation->implementation;
    std::uint64_t base_vocab_size = 0U;
    std::uint64_t vocab_size = 0U;
    std::uint64_t model_max_length = 0U;
    if (!checked_size_to_u64(implementation.base_vocab_size(), base_vocab_size) ||
        !checked_size_to_u64(implementation.vocab_size(), vocab_size) ||
        !checked_size_to_u64(implementation.config().model_max_length(), model_max_length)) {
        return fail(tokenizer->runtime, JARVIS_STATUS_INTERNAL_ERROR,
                    "tokenizer dimensions do not fit the C ABI representation");
    }
    info->struct_size = static_cast<std::uint32_t>(sizeof(*info));
    info->api_version = JARVIS_INFERENCE_API_VERSION;
    info->base_vocab_size = base_vocab_size;
    info->vocab_size = vocab_size;
    info->model_max_length = model_max_length;
    info->has_eos_token = 1U;
    info->eos_token_id = tokenizer->implementation->eos_token_id;
    return JARVIS_STATUS_OK;
}

jarvis_status_code jarvis_tokenizer_encode(jarvis_tokenizer *tokenizer,
                                           const char *input_utf8,
                                           const size_t input_bytes,
                                           uint32_t *output_token_ids,
                                           const size_t output_capacity,
                                           size_t *required_token_count) {
    if (tokenizer == nullptr || required_token_count == nullptr) {
        return JARVIS_STATUS_INVALID_ARGUMENT;
    }
    *required_token_count = 0U;
    if (!tokenizer->runtime->alive.load(std::memory_order_acquire)) {
        return fail(tokenizer->runtime, JARVIS_STATUS_HANDLE_EXPIRED,
                    "runtime has been destroyed; tokenizer handle is expired");
    }
    std::string_view input;
    if (!make_text_view(input_utf8, input_bytes, input)) {
        return fail(tokenizer->runtime, JARVIS_STATUS_INVALID_ARGUMENT,
                    "tokenizer input pointer/length is invalid or exceeds 16 MiB");
    }
    try {
        const auto &implementation = tokenizer->implementation->implementation;
        const std::vector<std::uint32_t> token_ids = implementation.encode(input);
        if (token_ids.size() > implementation.config().model_max_length()) {
            return fail(tokenizer->runtime, JARVIS_STATUS_CONTEXT_OVERFLOW,
                        "encoded text exceeds tokenizer model_max_length; input was not truncated");
        }
        *required_token_count = token_ids.size();
        if (output_capacity < token_ids.size() ||
            (!token_ids.empty() && output_token_ids == nullptr)) {
            return JARVIS_STATUS_BUFFER_TOO_SMALL;
        }
        std::copy(token_ids.begin(), token_ids.end(), output_token_ids);
        return JARVIS_STATUS_OK;
    } catch (const std::bad_alloc &) {
        return fail(tokenizer->runtime, JARVIS_STATUS_OUT_OF_MEMORY,
                    "not enough memory to encode tokenizer input");
    } catch (const jarvis::tokenizer::TokenizerError &error) {
        return fail(tokenizer->runtime, tokenizer_error_status(error), error.what());
    } catch (const std::exception &error) {
        return fail(tokenizer->runtime, JARVIS_STATUS_INTERNAL_ERROR, error.what());
    } catch (...) {
        return fail(tokenizer->runtime, JARVIS_STATUS_INTERNAL_ERROR,
                    "unknown error while encoding tokenizer input");
    }
}

jarvis_status_code jarvis_tokenizer_decode(jarvis_tokenizer *tokenizer,
                                           const uint32_t *token_ids,
                                           const size_t token_count,
                                           const uint32_t skip_special_tokens,
                                           char *output_utf8,
                                           const size_t output_capacity,
                                           size_t *required_bytes) {
    if (tokenizer == nullptr || required_bytes == nullptr ||
        (token_ids == nullptr && token_count != 0U) || skip_special_tokens > 1U) {
        return tokenizer == nullptr ? JARVIS_STATUS_INVALID_ARGUMENT
                                    : fail(tokenizer->runtime, JARVIS_STATUS_INVALID_ARGUMENT,
                                           "invalid tokenizer decode arguments");
    }
    *required_bytes = 0U;
    if (!tokenizer->runtime->alive.load(std::memory_order_acquire)) {
        return fail(tokenizer->runtime, JARVIS_STATUS_HANDLE_EXPIRED,
                    "runtime has been destroyed; tokenizer handle is expired");
    }
    if (token_count > 1024U * 1024U) {
        return fail(tokenizer->runtime, JARVIS_STATUS_OUT_OF_RANGE,
                    "tokenizer decode input exceeds one million token IDs");
    }
    try {
        const std::string text = tokenizer->implementation->implementation.decode(
            std::span<const std::uint32_t>(token_ids, token_count),
            skip_special_tokens != 0U);
        return copy_utf8(text, output_utf8, output_capacity, required_bytes);
    } catch (const std::bad_alloc &) {
        return fail(tokenizer->runtime, JARVIS_STATUS_OUT_OF_MEMORY,
                    "not enough memory to decode tokenizer IDs");
    } catch (const jarvis::tokenizer::TokenizerError &error) {
        return fail(tokenizer->runtime, tokenizer_error_status(error), error.what());
    } catch (const std::exception &error) {
        return fail(tokenizer->runtime, JARVIS_STATUS_INTERNAL_ERROR, error.what());
    } catch (...) {
        return fail(tokenizer->runtime, JARVIS_STATUS_INTERNAL_ERROR,
                    "unknown error while decoding tokenizer IDs");
    }
}

jarvis_status_code jarvis_tokenizer_render_chat(
    jarvis_tokenizer *tokenizer, const jarvis_chat_message *messages,
    const size_t message_count, const jarvis_chat_template_options *options,
    char *output_utf8, const size_t output_capacity, size_t *required_bytes) {
    if (tokenizer == nullptr || required_bytes == nullptr || messages == nullptr ||
        message_count == 0U || message_count > kMaximumChatMessages) {
        return tokenizer == nullptr ? JARVIS_STATUS_INVALID_ARGUMENT
                                    : fail(tokenizer->runtime, JARVIS_STATUS_INVALID_ARGUMENT,
                                           "chat messages must be a nonempty bounded array");
    }
    *required_bytes = 0U;
    if (!tokenizer->runtime->alive.load(std::memory_order_acquire)) {
        return fail(tokenizer->runtime, JARVIS_STATUS_HANDLE_EXPIRED,
                    "runtime has been destroyed; tokenizer handle is expired");
    }
    jarvis::tokenizer::ChatTemplateOptions parsed_options;
    const jarvis_status_code options_status = parse_chat_options(options, parsed_options);
    if (options_status != JARVIS_STATUS_OK) {
        return fail(tokenizer->runtime, options_status,
                    options_status == JARVIS_STATUS_ABI_MISMATCH
                        ? "unsupported inference API version in chat-template options"
                        : "invalid chat-template options structure or flags");
    }

    try {
        std::vector<jarvis::tokenizer::ChatMessage> native_messages;
        native_messages.reserve(message_count);
        std::size_t total_input_bytes = 0U;
        for (std::size_t index = 0U; index < message_count; ++index) {
            const jarvis_chat_message &message = messages[index];
            if (message.has_reasoning_content > 1U || message.reserved != 0U) {
                return fail(tokenizer->runtime, JARVIS_STATUS_INVALID_ARGUMENT,
                            "chat message has invalid reasoning or reserved flags");
            }
            std::string_view role;
            std::string_view content;
            std::string_view reasoning;
            if (!make_text_view(message.role_utf8, message.role_bytes, role) ||
                !make_text_view(message.content_utf8, message.content_bytes, content) ||
                !make_text_view(message.reasoning_content_utf8,
                                message.reasoning_content_bytes, reasoning)) {
                return fail(tokenizer->runtime, JARVIS_STATUS_INVALID_ARGUMENT,
                            "chat message contains an invalid pointer/length or exceeds 16 MiB");
            }
            const std::size_t message_bytes = role.size() + content.size() + reasoning.size();
            if (message_bytes > kMaximumTextInputBytes - total_input_bytes) {
                return fail(tokenizer->runtime, JARVIS_STATUS_OUT_OF_RANGE,
                            "chat input exceeds the 16 MiB aggregate limit");
            }
            total_input_bytes += message_bytes;
            jarvis::tokenizer::ChatMessage native_message;
            native_message.role.assign(role);
            native_message.content.assign(content);
            if (message.has_reasoning_content != 0U) {
                native_message.reasoning_content = std::string(reasoning);
            }
            native_messages.push_back(std::move(native_message));
        }
        const std::string rendered = tokenizer->implementation->renderer.render(
            native_messages, parsed_options);
        if (rendered.size() > kMaximumTextInputBytes) {
            return fail(tokenizer->runtime, JARVIS_STATUS_OUT_OF_RANGE,
                        "rendered chat prompt exceeds the 16 MiB limit");
        }
        return copy_utf8(rendered, output_utf8, output_capacity, required_bytes);
    } catch (const std::bad_alloc &) {
        return fail(tokenizer->runtime, JARVIS_STATUS_OUT_OF_MEMORY,
                    "not enough memory to render the Qwen3 chat template");
    } catch (const jarvis::tokenizer::TokenizerError &error) {
        return fail(tokenizer->runtime, tokenizer_error_status(error, true), error.what());
    } catch (const std::exception &error) {
        return fail(tokenizer->runtime, JARVIS_STATUS_INTERNAL_ERROR, error.what());
    } catch (...) {
        return fail(tokenizer->runtime, JARVIS_STATUS_INTERNAL_ERROR,
                    "unknown error while rendering the Qwen3 chat template");
    }
}

jarvis_status_code jarvis_model_load(jarvis_runtime *runtime, const char *model_directory,
                                     const jarvis_model_options *options,
                                     jarvis_model **out_model) {
    if (out_model == nullptr) {
        return runtime == nullptr ? JARVIS_STATUS_INVALID_ARGUMENT
                                  : fail(runtime->state, JARVIS_STATUS_INVALID_ARGUMENT,
                                         "out_model must not be NULL");
    }
    *out_model = nullptr;
    if (runtime == nullptr) {
        return JARVIS_STATUS_INVALID_ARGUMENT;
    }
    if (!runtime->state->alive.load(std::memory_order_acquire)) {
        return fail(runtime->state, JARVIS_STATUS_HANDLE_EXPIRED, "runtime has been destroyed");
    }
    if (model_directory == nullptr) {
        return fail(runtime->state, JARVIS_STATUS_INVALID_ARGUMENT,
                    "model_directory must be a nonempty UTF-8 path");
    }
    const jarvis_status_code options_status = validate_model_options(options);
    if (options_status != JARVIS_STATUS_OK) {
        const char *message = options_status == JARVIS_STATUS_ABI_MISMATCH
                                  ? "unsupported inference API version in model options"
                                  : "invalid model options structure or nonzero reserved flags";
        return fail(runtime->state, options_status, message);
    }

    std::size_t path_length = 0U;
    if (!bounded_path_length(model_directory, path_length)) {
        return fail(runtime->state, JARVIS_STATUS_INVALID_ARGUMENT,
                    "model_directory must be nonempty and shorter than 32769 UTF-8 bytes");
    }

    try {
        const std::string path_bytes(model_directory, path_length);
        const std::filesystem::path path = path_from_utf8(path_bytes);
        std::lock_guard<std::mutex> lock(runtime->state->model_mutex);
        if (runtime->state->implementation.model_loaded() ||
            !runtime->state->loaded_model.expired()) {
            return fail(
                runtime->state, JARVIS_STATUS_MODEL_ALREADY_LOADED,
                "this runtime already has a loaded model; destroy it before loading another");
        }

        const jarvis::model::Qwen3Checkpoint checkpoint =
            jarvis::model::Qwen3Checkpoint::open(path);
        jarvis::model::Qwen3Weights weights = jarvis::model::Qwen3Weights::load(
            checkpoint, runtime->state->implementation.memory_manager());
        const std::shared_ptr<model_state> implementation =
            std::make_shared<model_state>(std::move(weights));
        std::unique_ptr<jarvis_model> handle = std::make_unique<jarvis_model>();
        handle->runtime = runtime->state;
        handle->implementation = implementation;
        runtime->state->loaded_model = implementation;
        runtime->state->implementation.set_model_loaded(true);
        *out_model = handle.release();
        return JARVIS_STATUS_OK;
    } catch (const std::bad_alloc &) {
        return fail(runtime->state, JARVIS_STATUS_OUT_OF_MEMORY,
                    "model load exhausted the configured memory budget or system memory");
    } catch (const std::exception &error) {
        return fail(runtime->state, exception_status_for_load(error), error.what());
    } catch (...) {
        return fail(runtime->state, JARVIS_STATUS_MODEL_LOAD_FAILED,
                    "unknown error while loading and validating the Qwen3 checkpoint");
    }
}

void jarvis_model_destroy(jarvis_model *model) {
    if (model == nullptr) {
        return;
    }
    const std::shared_ptr<runtime_state> runtime = model->runtime;
    const std::shared_ptr<model_state> implementation = model->implementation;
    try {
        if (runtime && implementation) {
            std::lock_guard<std::mutex> lock(runtime->model_mutex);
            const std::shared_ptr<model_state> active = runtime->loaded_model.lock();
            if (active && active == implementation) {
                runtime->loaded_model.reset();
                runtime->implementation.set_model_loaded(false);
            }
        }
    } catch (...) {
        // Destroy remains noexcept across the C ABI.
    }
    delete model;
}

jarvis_status_code jarvis_model_get_status(jarvis_model *model, char *buffer,
                                           const size_t buffer_capacity, size_t *required_bytes) {
    if (model == nullptr || required_bytes == nullptr) {
        return JARVIS_STATUS_INVALID_ARGUMENT;
    }
    if (!model_is_live(model->runtime, model->implementation)) {
        return fail(model->runtime, JARVIS_STATUS_HANDLE_EXPIRED,
                    "model handle is no longer attached to a live runtime");
    }
    try {
        const std::string status = model_status_json(model->implementation->implementation);
        const jarvis_status_code result =
            copy_utf8(status, buffer, buffer_capacity, required_bytes);
        if (result != JARVIS_STATUS_OK && result != JARVIS_STATUS_BUFFER_TOO_SMALL) {
            set_error(model->runtime, "could not copy model status to caller buffer");
        }
        return result;
    } catch (const std::bad_alloc &) {
        return fail(model->runtime, JARVIS_STATUS_OUT_OF_MEMORY,
                    "out of memory while creating model status");
    } catch (const std::exception &error) {
        return fail(model->runtime, JARVIS_STATUS_INTERNAL_ERROR, error.what());
    } catch (...) {
        return fail(model->runtime, JARVIS_STATUS_INTERNAL_ERROR,
                    "unknown error while creating model status");
    }
}

jarvis_status_code jarvis_model_get_config(jarvis_model *model, jarvis_model_config *config) {
    if (model == nullptr || config == nullptr) {
        return JARVIS_STATUS_INVALID_ARGUMENT;
    }
    if (!model_is_live(model->runtime, model->implementation)) {
        return fail(model->runtime, JARVIS_STATUS_HANDLE_EXPIRED,
                    "model handle is no longer attached to a live runtime");
    }
    if (config->struct_size < sizeof(jarvis_model_config)) {
        return fail(model->runtime, JARVIS_STATUS_INVALID_ARGUMENT,
                    "jarvis_model_config.struct_size is too small");
    }
    if (config->api_version != JARVIS_INFERENCE_API_VERSION) {
        return fail(model->runtime, JARVIS_STATUS_ABI_MISMATCH,
                    "unsupported inference API version in model config output");
    }
    const jarvis_status_code result =
        write_model_config(config, model->implementation->implementation.config());
    if (result != JARVIS_STATUS_OK) {
        return fail(model->runtime, result,
                    "model configuration dimension does not fit the C ABI representation");
    }
    return JARVIS_STATUS_OK;
}

jarvis_status_code
jarvis_model_generate_greedy(jarvis_model *model, const uint32_t *prompt_token_ids,
                             const size_t prompt_token_count, const size_t max_new_tokens,
                             const uint32_t has_eos_token, const uint32_t eos_token_id,
                             uint32_t *output_token_ids, const size_t output_capacity,
                             size_t *required_capacity, size_t *generated_count) {
    if (model == nullptr || required_capacity == nullptr || generated_count == nullptr) {
        return JARVIS_STATUS_INVALID_ARGUMENT;
    }
    *required_capacity = max_new_tokens;
    *generated_count = 0U;
    if (!model_is_live(model->runtime, model->implementation)) {
        return fail(model->runtime, JARVIS_STATUS_HANDLE_EXPIRED,
                    "model handle is no longer attached to a live runtime");
    }
    const jarvis::model::Qwen3Config &config = model->implementation->implementation.config();
    if (prompt_token_ids == nullptr || prompt_token_count == 0U) {
        return fail(model->runtime, JARVIS_STATUS_INVALID_ARGUMENT,
                    "greedy generation requires a nonempty prompt token array");
    }
    if (has_eos_token > 1U) {
        return fail(model->runtime, JARVIS_STATUS_INVALID_ARGUMENT,
                    "has_eos_token must be zero or one");
    }
    if (prompt_token_count > config.max_position_embeddings ||
        max_new_tokens > config.max_position_embeddings - prompt_token_count) {
        return fail(model->runtime, JARVIS_STATUS_OUT_OF_RANGE,
                    "prompt plus requested generation exceeds max_position_embeddings");
    }
    for (std::size_t index = 0U; index < prompt_token_count; ++index) {
        if (prompt_token_ids[index] >= config.vocab_size) {
            return fail(model->runtime, JARVIS_STATUS_OUT_OF_RANGE,
                        "prompt token ID is outside the loaded model vocabulary");
        }
    }
    if (has_eos_token != 0U && eos_token_id >= config.vocab_size) {
        return fail(model->runtime, JARVIS_STATUS_OUT_OF_RANGE,
                    "EOS token ID is outside the loaded model vocabulary");
    }
    if (output_capacity < max_new_tokens || (max_new_tokens != 0U && output_token_ids == nullptr)) {
        return JARVIS_STATUS_BUFFER_TOO_SMALL;
    }

    try {
        std::vector<std::size_t> prompt;
        prompt.reserve(prompt_token_count);
        for (std::size_t index = 0U; index < prompt_token_count; ++index) {
            prompt.push_back(static_cast<std::size_t>(prompt_token_ids[index]));
        }
        const std::optional<std::size_t> eos =
            has_eos_token != 0U ? std::optional<std::size_t>(static_cast<std::size_t>(eos_token_id))
                                : std::nullopt;
        auto generator = model->implementation->implementation.create_greedy_generator(
            std::move(prompt), max_new_tokens, eos);
        std::atomic_bool cancellation_requested{false};
        std::size_t token_id = 0U;
        while (generator.next_token(token_id, cancellation_requested)) {
            output_token_ids[*generated_count] = static_cast<std::uint32_t>(token_id);
            ++*generated_count;
        }
        return JARVIS_STATUS_OK;
    } catch (const std::bad_alloc &) {
        return fail(model->runtime, JARVIS_STATUS_OUT_OF_MEMORY,
                    "greedy generation exhausted the configured memory budget or system memory");
    } catch (const std::invalid_argument &error) {
        return fail(model->runtime, JARVIS_STATUS_INVALID_ARGUMENT, error.what());
    } catch (const std::out_of_range &error) {
        return fail(model->runtime, JARVIS_STATUS_OUT_OF_RANGE, error.what());
    } catch (const std::exception &error) {
        const std::string_view message(error.what() == nullptr ? "" : error.what());
        const jarvis_status_code status =
            message.find("memory budget") != std::string_view::npos ||
                    message.find("system memory") != std::string_view::npos
                ? JARVIS_STATUS_OUT_OF_MEMORY
                : JARVIS_STATUS_INFERENCE_FAILED;
        return fail(model->runtime, status, error.what());
    } catch (...) {
        return fail(model->runtime, JARVIS_STATUS_INFERENCE_FAILED,
                    "unknown error during greedy token-ID generation");
    }
}

jarvis_status_code jarvis_generation_create(
    jarvis_model *model, const uint32_t *prompt_token_ids, const size_t prompt_token_count,
    const size_t max_new_tokens, const uint32_t has_eos_token, const uint32_t eos_token_id,
    jarvis_generation **out_generation) {
    if (out_generation == nullptr) {
        return model == nullptr ? JARVIS_STATUS_INVALID_ARGUMENT
                                : fail(model->runtime, JARVIS_STATUS_INVALID_ARGUMENT,
                                       "out_generation must not be NULL");
    }
    *out_generation = nullptr;
    if (model == nullptr) {
        return JARVIS_STATUS_INVALID_ARGUMENT;
    }
    if (!model_is_live(model->runtime, model->implementation)) {
        return fail(model->runtime, JARVIS_STATUS_HANDLE_EXPIRED,
                    "cannot start generation for an expired model handle");
    }
    const jarvis::model::Qwen3Config &config = model->implementation->implementation.config();
    if (prompt_token_ids == nullptr || prompt_token_count == 0U) {
        return fail(model->runtime, JARVIS_STATUS_INVALID_ARGUMENT,
                    "incremental generation requires a nonempty prompt token array");
    }
    if (has_eos_token > 1U) {
        return fail(model->runtime, JARVIS_STATUS_INVALID_ARGUMENT,
                    "has_eos_token must be zero or one");
    }
    if (prompt_token_count > config.max_position_embeddings ||
        max_new_tokens > config.max_position_embeddings - prompt_token_count) {
        return fail(model->runtime, JARVIS_STATUS_OUT_OF_RANGE,
                    "prompt plus requested generation exceeds max_position_embeddings");
    }
    for (std::size_t index = 0U; index < prompt_token_count; ++index) {
        if (prompt_token_ids[index] >= config.vocab_size) {
            return fail(model->runtime, JARVIS_STATUS_OUT_OF_RANGE,
                        "prompt token ID is outside the loaded model vocabulary");
        }
    }
    if (has_eos_token != 0U && eos_token_id >= config.vocab_size) {
        return fail(model->runtime, JARVIS_STATUS_OUT_OF_RANGE,
                    "EOS token ID is outside the loaded model vocabulary");
    }

    try {
        std::vector<std::size_t> prompt;
        prompt.reserve(prompt_token_count);
        for (std::size_t index = 0U; index < prompt_token_count; ++index) {
            prompt.push_back(static_cast<std::size_t>(prompt_token_ids[index]));
        }
        const std::optional<std::size_t> eos =
            has_eos_token != 0U
                ? std::optional<std::size_t>(static_cast<std::size_t>(eos_token_id))
                : std::nullopt;
        auto generator = model->implementation->implementation.create_greedy_generator(
            std::move(prompt), max_new_tokens, eos);
        *out_generation = new jarvis_generation(model->runtime, model->implementation,
                                                std::move(generator));
        return JARVIS_STATUS_OK;
    } catch (const std::bad_alloc &) {
        return fail(model->runtime, JARVIS_STATUS_OUT_OF_MEMORY,
                    "could not allocate incremental generation state");
    } catch (const std::invalid_argument &error) {
        return fail(model->runtime, JARVIS_STATUS_INVALID_ARGUMENT, error.what());
    } catch (const std::out_of_range &error) {
        return fail(model->runtime, JARVIS_STATUS_OUT_OF_RANGE, error.what());
    } catch (const std::exception &error) {
        const std::string_view message(error.what() == nullptr ? "" : error.what());
        const jarvis_status_code code =
            message.find("memory budget") != std::string_view::npos ||
                    message.find("system memory") != std::string_view::npos
                ? JARVIS_STATUS_OUT_OF_MEMORY
                : JARVIS_STATUS_INFERENCE_FAILED;
        return fail(model->runtime, code, error.what());
    } catch (...) {
        return fail(model->runtime, JARVIS_STATUS_INTERNAL_ERROR,
                    "unknown error while creating incremental generation state");
    }
}

jarvis_status_code jarvis_generation_next(jarvis_generation *generation,
                                          uint32_t *output_token_id,
                                          uint32_t *has_token) {
    if (generation == nullptr || output_token_id == nullptr || has_token == nullptr) {
        return JARVIS_STATUS_INVALID_ARGUMENT;
    }
    *output_token_id = 0U;
    *has_token = 0U;
    std::lock_guard<std::mutex> operation_lock(generation->operation_mutex);

    if (generation->model_expired.load(std::memory_order_acquire)) {
        return fail(generation->runtime, JARVIS_STATUS_HANDLE_EXPIRED,
                    "model or runtime was destroyed during token generation");
    }
    const auto current_state = generation->generator.state();
    if (current_state == jarvis::model::Qwen3GenerationState::Completed) {
        return JARVIS_STATUS_OK;
    }
    if (current_state == jarvis::model::Qwen3GenerationState::Cancelled) {
        return fail(generation->runtime, JARVIS_STATUS_CANCELLED,
                    "incremental token generation was cancelled");
    }
    if (current_state == jarvis::model::Qwen3GenerationState::Failed) {
        return fail(generation->runtime, JARVIS_STATUS_INFERENCE_FAILED,
                    "incremental token generation is in a failed terminal state");
    }
    if (!generation->runtime->alive.load(std::memory_order_acquire) ||
        !model_is_live(generation->runtime, generation->model)) {
        generation->model_expired.store(true, std::memory_order_release);
        generation->cancellation_requested.store(true, std::memory_order_release);
        std::size_t discarded_token = 0U;
        (void)generation->generator.next_token(discarded_token,
                                               generation->cancellation_requested);
        generation->synchronize_activity_count();
        return fail(generation->runtime, JARVIS_STATUS_HANDLE_EXPIRED,
                    "model or runtime was destroyed during token generation");
    }

    try {
        std::size_t token_id = 0U;
        const bool produced = generation->generator.next_token(
            token_id, generation->cancellation_requested);
        generation->synchronize_activity_count();
        if (generation->generator.state() == jarvis::model::Qwen3GenerationState::Cancelled) {
            return fail(generation->runtime, JARVIS_STATUS_CANCELLED,
                        "incremental token generation was cancelled");
        }
        if (produced) {
            *output_token_id = static_cast<std::uint32_t>(token_id);
            *has_token = 1U;
        }
        return JARVIS_STATUS_OK;
    } catch (const std::bad_alloc &) {
        generation->synchronize_activity_count();
        return fail(generation->runtime, JARVIS_STATUS_OUT_OF_MEMORY,
                    "incremental generation exhausted the shared memory budget or system memory");
    } catch (const std::exception &error) {
        generation->synchronize_activity_count();
        const std::string_view message(error.what() == nullptr ? "" : error.what());
        const jarvis_status_code code =
            message.find("memory budget") != std::string_view::npos ||
                    message.find("system memory") != std::string_view::npos
                ? JARVIS_STATUS_OUT_OF_MEMORY
                : JARVIS_STATUS_INFERENCE_FAILED;
        return fail(generation->runtime, code, error.what());
    } catch (...) {
        generation->synchronize_activity_count();
        return fail(generation->runtime, JARVIS_STATUS_INFERENCE_FAILED,
                    "unknown error during incremental token generation");
    }
}

jarvis_status_code jarvis_generation_cancel(jarvis_generation *generation) {
    if (generation == nullptr) {
        return JARVIS_STATUS_INVALID_ARGUMENT;
    }
    generation->cancellation_requested.store(true, std::memory_order_release);
    return JARVIS_STATUS_OK;
}

jarvis_status_code jarvis_generation_get_status(jarvis_generation *generation,
                                                jarvis_generation_status *status) {
    if (generation == nullptr || status == nullptr) {
        return JARVIS_STATUS_INVALID_ARGUMENT;
    }
    if (status->struct_size < sizeof(jarvis_generation_status)) {
        return fail(generation->runtime, JARVIS_STATUS_INVALID_ARGUMENT,
                    "jarvis_generation_status.struct_size is too small");
    }
    if (status->api_version != JARVIS_INFERENCE_API_VERSION) {
        return fail(generation->runtime, JARVIS_STATUS_ABI_MISMATCH,
                    "unsupported inference API version in generation status output");
    }
    try {
        std::lock_guard<std::mutex> lock(generation->operation_mutex);
        const auto current_state = generation->generator.state();
        if ((current_state == jarvis::model::Qwen3GenerationState::Ready ||
             current_state == jarvis::model::Qwen3GenerationState::Running) &&
            (!generation->runtime->alive.load(std::memory_order_acquire) ||
             !model_is_live(generation->runtime, generation->model))) {
            generation->model_expired.store(true, std::memory_order_release);
            generation->cancellation_requested.store(true, std::memory_order_release);
            std::size_t discarded_token = 0U;
            (void)generation->generator.next_token(
                discarded_token, generation->cancellation_requested);
            generation->synchronize_activity_count();
        }
        std::uint64_t token_count = 0U;
        std::uint64_t maximum = 0U;
        std::uint64_t context_used = 0U;
        std::uint64_t context_limit = 0U;
        if (!checked_size_to_u64(generation->generator.generated_token_count(), token_count) ||
            !checked_size_to_u64(generation->generator.max_new_tokens(), maximum) ||
            !checked_size_to_u64(generation->generator.context_used(), context_used) ||
            !checked_size_to_u64(generation->generator.context_limit(), context_limit)) {
            return fail(generation->runtime, JARVIS_STATUS_INTERNAL_ERROR,
                        "generation counters do not fit the C ABI representation");
        }
        if (generation->model_expired.load(std::memory_order_acquire)) {
            status->state = JARVIS_GENERATION_FAILED;
        } else {
            switch (generation->generator.state()) {
                case jarvis::model::Qwen3GenerationState::Ready:
                    status->state = JARVIS_GENERATION_READY;
                    break;
                case jarvis::model::Qwen3GenerationState::Running:
                    status->state = JARVIS_GENERATION_RUNNING;
                    break;
                case jarvis::model::Qwen3GenerationState::Completed:
                    status->state = JARVIS_GENERATION_COMPLETED;
                    break;
                case jarvis::model::Qwen3GenerationState::Cancelled:
                    status->state = JARVIS_GENERATION_CANCELLED;
                    break;
                case jarvis::model::Qwen3GenerationState::Failed:
                    status->state = JARVIS_GENERATION_FAILED;
                    break;
            }
        }
        status->struct_size = static_cast<std::uint32_t>(sizeof(*status));
        status->api_version = JARVIS_INFERENCE_API_VERSION;
        status->cancellation_requested =
            generation->cancellation_requested.load(std::memory_order_acquire) ? 1U : 0U;
        status->generated_token_count = token_count;
        status->max_new_tokens = maximum;
        status->context_used = context_used;
        status->context_limit = context_limit;
        return JARVIS_STATUS_OK;
    } catch (const std::exception &error) {
        return fail(generation->runtime, JARVIS_STATUS_INTERNAL_ERROR, error.what());
    } catch (...) {
        return fail(generation->runtime, JARVIS_STATUS_INTERNAL_ERROR,
                    "unknown error while querying token generation status");
    }
}

void jarvis_generation_destroy(jarvis_generation *generation) { delete generation; }

jarvis_status_code jarvis_text_generation_create_with_options(
    jarvis_model *model, jarvis_tokenizer *tokenizer,
    const char *prompt_utf8, const size_t prompt_bytes,
    const size_t max_new_tokens,
    const jarvis_text_generation_options *options,
    jarvis_text_generation **out_generation) {
    if (out_generation == nullptr) {
        return model == nullptr ? JARVIS_STATUS_INVALID_ARGUMENT
                                : fail(model->runtime, JARVIS_STATUS_INVALID_ARGUMENT,
                                       "out_generation must not be NULL");
    }
    *out_generation = nullptr;
    if (model == nullptr || tokenizer == nullptr) {
        return model != nullptr
            ? fail(model->runtime, JARVIS_STATUS_INVALID_ARGUMENT,
                   "model and tokenizer handles are required for text generation")
            : JARVIS_STATUS_INVALID_ARGUMENT;
    }
    if (model->runtime != tokenizer->runtime) {
        return fail(model->runtime, JARVIS_STATUS_INVALID_ARGUMENT,
                    "model and tokenizer must belong to the same runtime");
    }
    if (!model_is_live(model->runtime, model->implementation) ||
        !tokenizer->runtime->alive.load(std::memory_order_acquire)) {
        return fail(model->runtime, JARVIS_STATUS_HANDLE_EXPIRED,
                    "model, tokenizer, or runtime handle is expired");
    }
    std::string_view prompt_text;
    if (!make_text_view(prompt_utf8, prompt_bytes, prompt_text)) {
        return fail(model->runtime, JARVIS_STATUS_INVALID_ARGUMENT,
                    "text prompt pointer/length is invalid or exceeds 16 MiB");
    }

    try {
        std::vector<std::string> stop_sequences;
        jarvis::model::Qwen3SamplingOptions sampling;
        const jarvis_status_code options_status =
            parse_text_generation_options(options, stop_sequences, sampling);
        if (options_status != JARVIS_STATUS_OK) {
            const std::string_view message = options_status == JARVIS_STATUS_INVALID_UTF8
                ? "text-generation stop sequence is not valid UTF-8"
                : options_status == JARVIS_STATUS_ABI_MISMATCH
                    ? "unsupported inference API version in text-generation options"
                    : "text-generation options are invalid";
            return fail(model->runtime, options_status, message);
        }
        const auto &native_tokenizer = tokenizer->implementation->implementation;
        const auto &model_config = model->implementation->implementation.config();
        if (native_tokenizer.vocab_size() > model_config.vocab_size) {
            return fail(model->runtime, JARVIS_STATUS_OUT_OF_RANGE,
                        "pinned tokenizer vocabulary exceeds the loaded model vocabulary");
        }
        const std::size_t context_limit = std::min(
            model_config.max_position_embeddings,
            native_tokenizer.config().model_max_length());
        const std::vector<std::uint32_t> encoded = native_tokenizer.encode(prompt_text);
        if (encoded.size() > native_tokenizer.config().model_max_length()) {
            return fail(model->runtime, JARVIS_STATUS_CONTEXT_OVERFLOW,
                        "encoded prompt exceeds tokenizer model_max_length; prompt was not truncated");
        }
        if (encoded.empty()) {
            return fail(model->runtime, JARVIS_STATUS_INVALID_ARGUMENT,
                        "text generation requires a nonempty encoded prompt");
        }
        if (encoded.size() > context_limit) {
            return fail(model->runtime, JARVIS_STATUS_CONTEXT_OVERFLOW,
                        "encoded prompt exceeds model context; prompt was not truncated");
        }
        if (tokenizer->implementation->eos_token_id >= model_config.vocab_size) {
            return fail(model->runtime, JARVIS_STATUS_OUT_OF_RANGE,
                        "pinned tokenizer EOS ID is outside the loaded model vocabulary");
        }
        std::vector<std::size_t> prompt;
        prompt.reserve(encoded.size());
        for (const std::uint32_t token_id : encoded) {
            if (token_id >= model_config.vocab_size) {
                return fail(model->runtime, JARVIS_STATUS_OUT_OF_RANGE,
                            "encoded prompt token is outside the loaded model vocabulary");
            }
            prompt.push_back(static_cast<std::size_t>(token_id));
        }

        const std::size_t available = context_limit - prompt.size();
        const std::size_t effective_max = std::min(max_new_tokens, available);
        const bool context_limited = max_new_tokens > available;
        std::uint32_t initial_state = JARVIS_TEXT_GENERATION_READY;
        std::uint32_t initial_reason = JARVIS_TEXT_STOP_NONE;
        if (max_new_tokens == 0U) {
            initial_state = JARVIS_TEXT_GENERATION_COMPLETED;
            initial_reason = JARVIS_TEXT_STOP_MAX_NEW_TOKENS;
        } else if (effective_max == 0U && context_limited) {
            initial_state = JARVIS_TEXT_GENERATION_PARTIAL;
            initial_reason = JARVIS_TEXT_STOP_CONTEXT_EXHAUSTED;
        }

        auto native_generator =
            model->implementation->implementation.create_generator(
                std::move(prompt), effective_max,
                static_cast<std::size_t>(tokenizer->implementation->eos_token_id),
                sampling);
        auto token_generation = std::make_unique<jarvis_generation>(
            model->runtime, model->implementation, std::move(native_generator));
        *out_generation = new jarvis_text_generation(
            model->runtime, model->implementation, tokenizer->implementation,
            std::move(token_generation), encoded.size(), max_new_tokens, effective_max,
            context_limit, tokenizer->implementation->eos_token_id,
            initial_state, initial_reason, std::move(stop_sequences));
        return JARVIS_STATUS_OK;
    } catch (const std::bad_alloc &) {
        return fail(model->runtime, JARVIS_STATUS_OUT_OF_MEMORY,
                    "not enough memory to encode the prompt or create text-generation state");
    } catch (const jarvis::tokenizer::TokenizerError &error) {
        return fail(model->runtime, tokenizer_error_status(error), error.what());
    } catch (const std::invalid_argument &error) {
        return fail(model->runtime, JARVIS_STATUS_INVALID_ARGUMENT, error.what());
    } catch (const std::out_of_range &error) {
        return fail(model->runtime, JARVIS_STATUS_OUT_OF_RANGE, error.what());
    } catch (const std::exception &error) {
        const std::string_view message(error.what() == nullptr ? "" : error.what());
        const jarvis_status_code code =
            message.find("memory budget") != std::string_view::npos ||
                    message.find("system memory") != std::string_view::npos
                ? JARVIS_STATUS_OUT_OF_MEMORY
                : JARVIS_STATUS_INFERENCE_FAILED;
        return fail(model->runtime, code, error.what());
    } catch (...) {
        return fail(model->runtime, JARVIS_STATUS_INTERNAL_ERROR,
                    "unknown error while creating native text generation");
    }
}

jarvis_status_code jarvis_text_generation_create(
    jarvis_model *model, jarvis_tokenizer *tokenizer,
    const char *prompt_utf8, const size_t prompt_bytes,
    const size_t max_new_tokens, jarvis_text_generation **out_generation) {
    return jarvis_text_generation_create_with_options(
        model, tokenizer, prompt_utf8, prompt_bytes, max_new_tokens, nullptr,
        out_generation);
}

jarvis_status_code jarvis_text_generation_next(
    jarvis_text_generation *generation, char *output_utf8,
    const size_t output_capacity, size_t *required_bytes,
    uint32_t *has_text_chunk) {
    if (generation == nullptr || required_bytes == nullptr || has_text_chunk == nullptr) {
        return JARVIS_STATUS_INVALID_ARGUMENT;
    }
    *required_bytes = 0U;
    *has_text_chunk = 0U;
    std::lock_guard<std::mutex> operation_lock(generation->operation_mutex);

    try {
        while (generation->pending_text.empty() &&
               text_generation_is_active(*generation)) {
            generation->state = JARVIS_TEXT_GENERATION_RUNNING;
            generation->synchronize_activity_count();
            std::uint32_t token_id = 0U;
            std::uint32_t has_token = 0U;
            const jarvis_status_code next_status = jarvis_generation_next(
                generation->generation.get(), &token_id, &has_token);
            if (next_status == JARVIS_STATUS_CANCELLED) {
                terminate_text_generation(*generation,
                    JARVIS_TEXT_GENERATION_CANCELLED, JARVIS_TEXT_STOP_CANCELLED,
                    JARVIS_STATUS_CANCELLED);
                break;
            }
            if (next_status != JARVIS_STATUS_OK) {
                terminate_text_generation(*generation, JARVIS_TEXT_GENERATION_FAILED,
                    JARVIS_TEXT_STOP_ERROR, static_cast<std::uint32_t>(next_status));
                break;
            }

            jarvis_generation_status token_status{};
            token_status.struct_size = static_cast<std::uint32_t>(sizeof(token_status));
            token_status.api_version = JARVIS_INFERENCE_API_VERSION;
            const jarvis_status_code query_status = jarvis_generation_get_status(
                generation->generation.get(), &token_status);
            if (query_status != JARVIS_STATUS_OK) {
                terminate_text_generation(*generation, JARVIS_TEXT_GENERATION_FAILED,
                    JARVIS_TEXT_STOP_ERROR, static_cast<std::uint32_t>(query_status));
                break;
            }

            if (has_token != 0U) {
                if (token_id == generation->eos_token_id) {
                    complete_text_generation(*generation, true);
                    break;
                }
                try {
                    const std::string decoded = generation->decoder.push(token_id);
                    const jarvis::api::StopSequenceAppendResult filtered =
                        generation->stop_filter.append(decoded);
                    generation->pending_text.append(filtered.text);
                    if (filtered.matched) {
                        generation->stop_sequence_matched = true;
                        discard_token_generation_after_stop(*generation->generation);
                        terminate_text_generation(*generation,
                            JARVIS_TEXT_GENERATION_COMPLETED,
                            JARVIS_TEXT_STOP_SEQUENCE, JARVIS_STATUS_OK);
                        break;
                    }
                } catch (const jarvis::tokenizer::TokenizerError &error) {
                    const jarvis_status_code error_status = tokenizer_error_status(error);
                    set_error(generation->runtime, error.what(),
                              static_cast<int>(error_status));
                    terminate_text_generation(*generation, JARVIS_TEXT_GENERATION_FAILED,
                        JARVIS_TEXT_STOP_ERROR, static_cast<std::uint32_t>(error_status));
                    break;
                }
                if (token_status.state == JARVIS_GENERATION_COMPLETED) {
                    complete_text_generation(*generation, false);
                    break;
                }
            } else if (token_status.state == JARVIS_GENERATION_COMPLETED) {
                complete_text_generation(*generation, false);
                break;
            } else if (token_status.state == JARVIS_GENERATION_CANCELLED) {
                terminate_text_generation(*generation,
                    JARVIS_TEXT_GENERATION_CANCELLED, JARVIS_TEXT_STOP_CANCELLED,
                    JARVIS_STATUS_CANCELLED);
                break;
            } else if (token_status.state == JARVIS_GENERATION_FAILED) {
                terminate_text_generation(*generation, JARVIS_TEXT_GENERATION_FAILED,
                    JARVIS_TEXT_STOP_ERROR, JARVIS_STATUS_INFERENCE_FAILED);
                break;
            }
        }

        if (generation->pending_text.empty()) {
            if (output_utf8 != nullptr && output_capacity != 0U) {
                output_utf8[0] = '\0';
            }
            return JARVIS_STATUS_OK;
        }
        *has_text_chunk = 1U;
        const jarvis_status_code copy_status = copy_utf8(
            generation->pending_text, output_utf8, output_capacity, required_bytes);
        if (copy_status == JARVIS_STATUS_OK) {
            generation->pending_text.clear();
        }
        return copy_status;
    } catch (const std::bad_alloc &) {
        try {
            terminate_text_generation(*generation, JARVIS_TEXT_GENERATION_FAILED,
                JARVIS_TEXT_STOP_ERROR, JARVIS_STATUS_OUT_OF_MEMORY);
        } catch (...) {
            generation->state = JARVIS_TEXT_GENERATION_FAILED;
            generation->stop_reason = JARVIS_TEXT_STOP_ERROR;
            generation->error_code = JARVIS_STATUS_OUT_OF_MEMORY;
            generation->synchronize_activity_count();
        }
        set_error(generation->runtime, "not enough memory while decoding a text stream",
                  JARVIS_STATUS_OUT_OF_MEMORY);
        return JARVIS_STATUS_OK;
    } catch (const std::exception &error) {
        try {
            terminate_text_generation(*generation, JARVIS_TEXT_GENERATION_FAILED,
                JARVIS_TEXT_STOP_ERROR, JARVIS_STATUS_INFERENCE_FAILED);
        } catch (...) {
            generation->state = JARVIS_TEXT_GENERATION_FAILED;
            generation->stop_reason = JARVIS_TEXT_STOP_ERROR;
            generation->error_code = JARVIS_STATUS_INFERENCE_FAILED;
            generation->synchronize_activity_count();
        }
        set_error(generation->runtime, error.what(), JARVIS_STATUS_INFERENCE_FAILED);
        return JARVIS_STATUS_OK;
    } catch (...) {
        try {
            terminate_text_generation(*generation, JARVIS_TEXT_GENERATION_FAILED,
                JARVIS_TEXT_STOP_ERROR, JARVIS_STATUS_INTERNAL_ERROR);
        } catch (...) {
            generation->state = JARVIS_TEXT_GENERATION_FAILED;
            generation->stop_reason = JARVIS_TEXT_STOP_ERROR;
            generation->error_code = JARVIS_STATUS_INTERNAL_ERROR;
            generation->synchronize_activity_count();
        }
        set_error(generation->runtime, "unknown error during native text generation",
                  JARVIS_STATUS_INTERNAL_ERROR);
        return JARVIS_STATUS_OK;
    }
}

jarvis_status_code jarvis_text_generation_cancel(
    jarvis_text_generation *generation) {
    if (generation == nullptr) {
        return JARVIS_STATUS_INVALID_ARGUMENT;
    }
    return jarvis_generation_cancel(generation->generation.get());
}

jarvis_status_code jarvis_text_generation_get_status(
    jarvis_text_generation *generation,
    jarvis_text_generation_status *status) {
    if (generation == nullptr || status == nullptr) {
        return JARVIS_STATUS_INVALID_ARGUMENT;
    }
    if (status->struct_size < sizeof(jarvis_text_generation_status)) {
        return fail(generation->runtime, JARVIS_STATUS_INVALID_ARGUMENT,
                    "jarvis_text_generation_status.struct_size is too small");
    }
    if (status->api_version != JARVIS_INFERENCE_API_VERSION) {
        return fail(generation->runtime, JARVIS_STATUS_ABI_MISMATCH,
                    "unsupported inference API version in text-generation status output");
    }
    std::lock_guard<std::mutex> operation_lock(generation->operation_mutex);
    jarvis_generation_status token_status{};
    token_status.struct_size = static_cast<std::uint32_t>(sizeof(token_status));
    token_status.api_version = JARVIS_INFERENCE_API_VERSION;
    const jarvis_status_code result = jarvis_generation_get_status(
        generation->generation.get(), &token_status);
    if (result != JARVIS_STATUS_OK) {
        return fail(generation->runtime, result,
                    "underlying token-generation status query failed");
    }
    if (text_generation_is_active(*generation) &&
        token_status.state == JARVIS_GENERATION_FAILED) {
        try {
            terminate_text_generation(*generation, JARVIS_TEXT_GENERATION_FAILED,
                JARVIS_TEXT_STOP_ERROR, JARVIS_STATUS_HANDLE_EXPIRED);
        } catch (...) {
            generation->state = JARVIS_TEXT_GENERATION_FAILED;
            generation->stop_reason = JARVIS_TEXT_STOP_ERROR;
            generation->error_code = JARVIS_STATUS_HANDLE_EXPIRED;
            generation->synchronize_activity_count();
        }
    }

    std::uint64_t generated_count = 0U;
    std::uint64_t requested_max = 0U;
    std::uint64_t effective_max = 0U;
    std::uint64_t context_limit = 0U;
    if (!checked_size_to_u64(token_status.generated_token_count, generated_count) ||
        !checked_size_to_u64(generation->requested_max_new_tokens, requested_max) ||
        !checked_size_to_u64(generation->effective_max_new_tokens, effective_max) ||
        !checked_size_to_u64(generation->context_limit, context_limit)) {
        return fail(generation->runtime, JARVIS_STATUS_INTERNAL_ERROR,
                    "text-generation counters do not fit the C ABI representation");
    }
    status->struct_size = static_cast<std::uint32_t>(sizeof(*status));
    status->api_version = JARVIS_INFERENCE_API_VERSION;
    status->state = generation->state;
    status->stop_reason = generation->stop_reason;
    status->cancellation_requested =
        generation->stop_reason ==
            static_cast<std::uint32_t>(JARVIS_TEXT_STOP_SEQUENCE)
            ? 0U
            : token_status.cancellation_requested;
    status->error_code = generation->error_code;
    status->generated_token_count = generated_count;
    status->requested_max_new_tokens = requested_max;
    status->effective_max_new_tokens = effective_max;
    status->context_used = token_status.context_used;
    status->context_limit = context_limit;
    return JARVIS_STATUS_OK;
}

void jarvis_text_generation_destroy(jarvis_text_generation *generation) {
    delete generation;
}

jarvis_status_code jarvis_session_create(jarvis_model *model, const jarvis_session_options *options,
                                         jarvis_session **out_session) {
    if (out_session == nullptr) {
        return model == nullptr ? JARVIS_STATUS_INVALID_ARGUMENT
                                : fail(model->runtime, JARVIS_STATUS_INVALID_ARGUMENT,
                                       "out_session must not be NULL");
    }
    *out_session = nullptr;
    if (model == nullptr) {
        return JARVIS_STATUS_INVALID_ARGUMENT;
    }
    if (!model_is_live(model->runtime, model->implementation)) {
        return fail(model->runtime, JARVIS_STATUS_HANDLE_EXPIRED,
                    "cannot create a session for an expired model handle");
    }
    std::size_t batch_size = 1U;
    const jarvis_status_code options_status = parse_session_options(options, batch_size);
    if (options_status != JARVIS_STATUS_OK) {
        const char *message = options_status == JARVIS_STATUS_ABI_MISMATCH
                                  ? "unsupported inference API version in session options"
                                  : "invalid session options structure or batch size";
        return fail(model->runtime, options_status, message);
    }

    try {
        jarvis::model::Qwen3KVCache cache =
            model->implementation->implementation.create_cache(batch_size);
        *out_session = new jarvis_session(model->runtime, model->implementation, std::move(cache));
        return JARVIS_STATUS_OK;
    } catch (const std::bad_alloc &) {
        return fail(model->runtime, JARVIS_STATUS_OUT_OF_MEMORY,
                    "could not allocate Qwen3 session cache metadata");
    } catch (const std::invalid_argument &error) {
        return fail(model->runtime, JARVIS_STATUS_INVALID_ARGUMENT, error.what());
    } catch (const std::exception &error) {
        return fail(model->runtime, JARVIS_STATUS_INFERENCE_FAILED, error.what());
    } catch (...) {
        return fail(model->runtime, JARVIS_STATUS_INTERNAL_ERROR,
                    "unknown error while creating a Qwen3 session");
    }
}

void jarvis_session_destroy(jarvis_session *session) { delete session; }

jarvis_status_code jarvis_session_reset(jarvis_session *session) {
    if (session == nullptr) {
        return JARVIS_STATUS_INVALID_ARGUMENT;
    }
    try {
        std::lock_guard<std::mutex> lock(session->operation_mutex);
        session->cache.reset();
        return JARVIS_STATUS_OK;
    } catch (...) {
        return fail(session->runtime, JARVIS_STATUS_INTERNAL_ERROR,
                    "unknown error while resetting a Qwen3 session");
    }
}

jarvis_status_code jarvis_session_get_status(jarvis_session *session,
                                             jarvis_session_status *status) {
    if (session == nullptr || status == nullptr) {
        return JARVIS_STATUS_INVALID_ARGUMENT;
    }
    if (status->struct_size < sizeof(jarvis_session_status)) {
        return fail(session->runtime, JARVIS_STATUS_INVALID_ARGUMENT,
                    "jarvis_session_status.struct_size is too small");
    }
    if (status->api_version != JARVIS_INFERENCE_API_VERSION) {
        return fail(session->runtime, JARVIS_STATUS_ABI_MISMATCH,
                    "unsupported inference API version in session status output");
    }
    if (!session->runtime->alive.load(std::memory_order_acquire)) {
        return fail(session->runtime, JARVIS_STATUS_HANDLE_EXPIRED,
                    "runtime has been destroyed; session status is unavailable");
    }
    const std::shared_ptr<model_state> model = session->model.lock();
    if (!model_is_live(session->runtime, model)) {
        return fail(session->runtime, JARVIS_STATUS_HANDLE_EXPIRED,
                    "session belongs to a destroyed or unloaded model");
    }
    try {
        std::lock_guard<std::mutex> lock(session->operation_mutex);
        std::uint64_t batch_size = 0U;
        std::uint64_t sequence_length = 0U;
        std::uint64_t context_limit = 0U;
        if (!checked_size_to_u64(session->cache.batch_size(), batch_size) ||
            !checked_size_to_u64(session->cache.sequence_length(), sequence_length) ||
            !checked_size_to_u64(model->implementation.config().max_position_embeddings,
                                 context_limit)) {
            return fail(session->runtime, JARVIS_STATUS_INTERNAL_ERROR,
                        "session dimensions do not fit the C ABI representation");
        }
        status->struct_size = static_cast<std::uint32_t>(sizeof(*status));
        status->api_version = JARVIS_INFERENCE_API_VERSION;
        status->batch_size = batch_size;
        status->sequence_length = sequence_length;
        status->context_limit = context_limit;
        return JARVIS_STATUS_OK;
    } catch (const std::exception &error) {
        return fail(session->runtime, JARVIS_STATUS_INTERNAL_ERROR, error.what());
    } catch (...) {
        return fail(session->runtime, JARVIS_STATUS_INTERNAL_ERROR,
                    "unknown error while querying Qwen3 session status");
    }
}

jarvis_status_code jarvis_session_forward(jarvis_session *session, const uint32_t *token_ids,
                                          const size_t token_count, const size_t sequence_length,
                                          float *logits, const size_t logits_capacity,
                                          size_t *required_logit_elements) {
    if (session == nullptr || required_logit_elements == nullptr) {
        return JARVIS_STATUS_INVALID_ARGUMENT;
    }
    *required_logit_elements = 0U;
    if (!session->runtime->alive.load(std::memory_order_acquire)) {
        return fail(session->runtime, JARVIS_STATUS_HANDLE_EXPIRED,
                    "runtime has been destroyed; session inference is unavailable");
    }

    try {
        std::lock_guard<std::mutex> lock(session->operation_mutex);
        const std::shared_ptr<model_state> model = session->model.lock();
        if (!model_is_live(session->runtime, model)) {
            return fail(session->runtime, JARVIS_STATUS_HANDLE_EXPIRED,
                        "session belongs to a destroyed or unloaded model");
        }
        const std::size_t batch_size = session->cache.batch_size();
        const jarvis::model::Qwen3Config &config = model->implementation.config();
        std::size_t expected_token_count = 0U;
        if (sequence_length == 0U ||
            !checked_multiply(batch_size, sequence_length, expected_token_count) ||
            expected_token_count != token_count || token_ids == nullptr) {
            return fail(session->runtime, JARVIS_STATUS_INVALID_ARGUMENT,
                        "token_count must match a nonempty [batch, sequence] token-ID input");
        }
        const std::size_t past_length = session->cache.sequence_length();
        if (past_length > config.max_position_embeddings ||
            sequence_length > config.max_position_embeddings - past_length) {
            return fail(session->runtime, JARVIS_STATUS_OUT_OF_RANGE,
                        "session input exceeds max_position_embeddings");
        }

        std::size_t output_elements = 0U;
        std::size_t output_bytes = 0U;
        if (!checked_multiply(expected_token_count, config.vocab_size, output_elements) ||
            !checked_multiply(output_elements, sizeof(float), output_bytes)) {
            return fail(session->runtime, JARVIS_STATUS_OUT_OF_RANGE,
                        "requested logits buffer size overflows size_t");
        }
        *required_logit_elements = output_elements;
        if (logits == nullptr || logits_capacity < output_elements) {
            return JARVIS_STATUS_BUFFER_TOO_SMALL;
        }
        for (std::size_t index = 0U; index < token_count; ++index) {
            if (token_ids[index] >= config.vocab_size) {
                return fail(session->runtime, JARVIS_STATUS_OUT_OF_RANGE,
                            "input token ID is outside the loaded model vocabulary");
            }
        }

        jarvis::tensor::Tensor input = jarvis::tensor::Tensor::allocate(
            {batch_size, sequence_length}, jarvis::tensor::DataType::F32,
            model->implementation.memory_manager());
        for (std::size_t index = 0U; index < token_count; ++index) {
            input.set(index, static_cast<float>(token_ids[index]));
        }
        const jarvis::tensor::Tensor output = model->implementation.forward(input, &session->cache);
        std::memcpy(logits, output.data(), output_bytes);
        return JARVIS_STATUS_OK;
    } catch (const std::bad_alloc &) {
        return fail(session->runtime, JARVIS_STATUS_OUT_OF_MEMORY,
                    "session forward exhausted system memory");
    } catch (const std::invalid_argument &error) {
        return fail(session->runtime, JARVIS_STATUS_INVALID_ARGUMENT, error.what());
    } catch (const std::out_of_range &error) {
        return fail(session->runtime, JARVIS_STATUS_OUT_OF_RANGE, error.what());
    } catch (const std::exception &error) {
        const std::string_view message(error.what() == nullptr ? "" : error.what());
        const jarvis_status_code error_code =
            message.find("memory budget") != std::string_view::npos ||
                    message.find("system memory") != std::string_view::npos
                ? JARVIS_STATUS_OUT_OF_MEMORY
                : JARVIS_STATUS_INFERENCE_FAILED;
        return fail(session->runtime, error_code, error.what());
    } catch (...) {
        return fail(session->runtime, JARVIS_STATUS_INFERENCE_FAILED,
                    "unknown error during Qwen3 session forward");
    }
}

} // extern "C"
