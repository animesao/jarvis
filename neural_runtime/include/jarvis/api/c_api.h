#ifndef JARVIS_NATIVE_C_API_H
#define JARVIS_NATIVE_C_API_H

#include <stddef.h>
#include <stdint.h>

#include "jarvis/api/export.h"

#ifdef __cplusplus
extern "C" {
#endif

// The original runtime contract remains ABI v1. Inference is an additive,
// separately versioned API; callers should check both version functions. All
// non-NULL pointers must reference valid memory; input/output buffers and
// separate out-parameters must not overlap unless a function explicitly says so.
#define JARVIS_RUNTIME_ABI_VERSION 1u
#define JARVIS_INFERENCE_API_VERSION 1u

typedef struct jarvis_runtime jarvis_runtime;
typedef struct jarvis_model jarvis_model;
typedef struct jarvis_session jarvis_session;
typedef struct jarvis_generation jarvis_generation;
typedef struct jarvis_tokenizer jarvis_tokenizer;
typedef struct jarvis_text_generation jarvis_text_generation;

typedef enum jarvis_status_code {
    JARVIS_STATUS_OK = 0,
    JARVIS_STATUS_INVALID_ARGUMENT = 1,
    JARVIS_STATUS_ABI_MISMATCH = 2,
    JARVIS_STATUS_OUT_OF_MEMORY = 3,
    JARVIS_STATUS_INTERNAL_ERROR = 4,
    JARVIS_STATUS_BUFFER_TOO_SMALL = 5,
    JARVIS_STATUS_MODEL_NOT_READY = 6,
    JARVIS_STATUS_MODEL_ALREADY_LOADED = 7,
    JARVIS_STATUS_MODEL_LOAD_FAILED = 8,
    JARVIS_STATUS_OUT_OF_RANGE = 9,
    JARVIS_STATUS_INFERENCE_FAILED = 10,
    JARVIS_STATUS_HANDLE_EXPIRED = 11,
    JARVIS_STATUS_CANCELLED = 12,
    JARVIS_STATUS_OPERATION_IN_PROGRESS = 13,
    JARVIS_STATUS_TOKENIZER_LOAD_FAILED = 14,
    JARVIS_STATUS_INVALID_UTF8 = 15,
    JARVIS_STATUS_CONTEXT_OVERFLOW = 16,
    JARVIS_STATUS_UNKNOWN_TOKEN = 17,
    JARVIS_STATUS_TEMPLATE_UNSUPPORTED = 18
} jarvis_status_code;

typedef struct jarvis_runtime_options {
    uint32_t struct_size;
    uint32_t abi_version;
    uint64_t memory_limit_bytes; /* zero means unlimited */
} jarvis_runtime_options;

typedef struct jarvis_model_options {
    uint32_t struct_size;
    uint32_t api_version;
    uint32_t flags;    /* must be zero in inference API v1 */
    uint32_t reserved; /* must be zero */
} jarvis_model_options;

typedef struct jarvis_session_options {
    uint32_t struct_size;
    uint32_t api_version;
    uint64_t batch_size; /* zero selects one */
} jarvis_session_options;

// All dimensions are element counts, not byte counts. The API currently loads
// validated Qwen3 configurations only. Fields are fixed-width for C callers.
typedef struct jarvis_model_config {
    uint32_t struct_size;
    uint32_t api_version;
    uint64_t hidden_size;
    uint64_t intermediate_size;
    uint64_t num_hidden_layers;
    uint64_t num_attention_heads;
    uint64_t num_key_value_heads;
    uint64_t head_dim;
    uint64_t vocab_size;
    uint64_t max_position_embeddings;
    double rms_norm_eps;
    double rope_theta;
    double partial_rotary_factor;
    double attention_dropout;
    uint32_t tie_word_embeddings;
    uint32_t attention_bias;
    uint32_t use_sliding_window;
    uint32_t reserved[5];
} jarvis_model_config;

typedef struct jarvis_session_status {
    uint32_t struct_size;
    uint32_t api_version;
    uint64_t batch_size;
    uint64_t sequence_length;
    uint64_t context_limit;
} jarvis_session_status;

typedef enum jarvis_generation_state {
    JARVIS_GENERATION_READY = 0,
    JARVIS_GENERATION_RUNNING = 1,
    JARVIS_GENERATION_COMPLETED = 2,
    JARVIS_GENERATION_CANCELLED = 3,
    JARVIS_GENERATION_FAILED = 4
} jarvis_generation_state;

typedef struct jarvis_generation_status {
    uint32_t struct_size;
    uint32_t api_version;
    uint32_t state;
    uint32_t cancellation_requested;
    uint64_t generated_token_count;
    uint64_t max_new_tokens;
    uint64_t context_used;
    uint64_t context_limit;
} jarvis_generation_status;

typedef struct jarvis_tokenizer_info {
    uint32_t struct_size;
    uint32_t api_version;
    uint64_t base_vocab_size;
    uint64_t vocab_size;
    uint64_t model_max_length;
    uint32_t has_eos_token;
    uint32_t eos_token_id;
} jarvis_tokenizer_info;

typedef struct jarvis_chat_message {
    const char *role_utf8;
    size_t role_bytes;
    const char *content_utf8;
    size_t content_bytes;
    const char *reasoning_content_utf8;
    size_t reasoning_content_bytes;
    uint32_t has_reasoning_content;
    uint32_t reserved;
} jarvis_chat_message;

typedef struct jarvis_chat_template_options {
    uint32_t struct_size;
    uint32_t api_version;
    uint32_t add_generation_prompt;
    uint32_t enable_thinking;
} jarvis_chat_template_options;

typedef struct jarvis_utf8_span {
    const char *data;
    size_t bytes;
} jarvis_utf8_span;

typedef struct jarvis_text_generation_options {
    uint32_t struct_size;
    uint32_t api_version;
    const jarvis_utf8_span *stop_sequences;
    size_t stop_sequence_count;
    /* Sampling (additive extension of inference API v1). Callers built
     * against the pre-sampling layout pass a smaller struct_size and get
     * deterministic greedy decoding; the sampling fields are read only
     * when struct_size covers them. temperature 0.0 means greedy, top_k 0
     * disables top-k, top_p 1.0 disables nucleus filtering, has_seed != 0
     * makes seed authoritative. A caller that leaves every sampling field
     * zero (including the aggregate-initialised legacy form) also gets
     * greedy defaults. */
    double temperature;
    uint64_t top_k;
    double top_p;
    uint32_t has_seed;
    uint32_t reserved; /* must be zero */
    uint64_t seed;
} jarvis_text_generation_options;

typedef enum jarvis_text_generation_state {
    JARVIS_TEXT_GENERATION_READY = 0,
    JARVIS_TEXT_GENERATION_RUNNING = 1,
    JARVIS_TEXT_GENERATION_COMPLETED = 2,
    JARVIS_TEXT_GENERATION_PARTIAL = 3,
    JARVIS_TEXT_GENERATION_CANCELLED = 4,
    JARVIS_TEXT_GENERATION_FAILED = 5
} jarvis_text_generation_state;

typedef enum jarvis_text_generation_stop_reason {
    JARVIS_TEXT_STOP_NONE = 0,
    JARVIS_TEXT_STOP_EOS = 1,
    JARVIS_TEXT_STOP_MAX_NEW_TOKENS = 2,
    JARVIS_TEXT_STOP_CONTEXT_EXHAUSTED = 3,
    JARVIS_TEXT_STOP_CANCELLED = 4,
    JARVIS_TEXT_STOP_ERROR = 5,
    JARVIS_TEXT_STOP_SEQUENCE = 6
} jarvis_text_generation_stop_reason;

typedef struct jarvis_text_generation_status {
    uint32_t struct_size;
    uint32_t api_version;
    uint32_t state;
    uint32_t stop_reason;
    uint32_t cancellation_requested;
    uint32_t error_code;
    uint64_t generated_token_count;
    uint64_t requested_max_new_tokens;
    uint64_t effective_max_new_tokens;
    uint64_t context_used;
    uint64_t context_limit;
} jarvis_text_generation_status;

JARVIS_NATIVE_API uint32_t jarvis_get_abi_version(void);
JARVIS_NATIVE_API uint32_t jarvis_get_inference_api_version(void);

// options may be NULL to use defaults. On failure, *out_runtime is NULL.
JARVIS_NATIVE_API jarvis_status_code jarvis_runtime_create(const jarvis_runtime_options *options,
                                                           jarvis_runtime **out_runtime);
JARVIS_NATIVE_API void jarvis_runtime_destroy(jarvis_runtime *runtime);

// Strings are UTF-8. required_bytes includes the trailing NUL. Passing a NULL
// buffer or a short buffer reports the required size and returns BUFFER_TOO_SMALL.
JARVIS_NATIVE_API jarvis_status_code jarvis_get_runtime_status(jarvis_runtime *runtime,
                                                               char *buffer, size_t buffer_capacity,
                                                               size_t *required_bytes);
JARVIS_NATIVE_API jarvis_status_code jarvis_get_last_error(jarvis_runtime *runtime, char *buffer,
                                                           size_t buffer_capacity,
                                                           size_t *required_bytes);
JARVIS_NATIVE_API jarvis_status_code jarvis_clear_last_error(jarvis_runtime *runtime);

// Returns a caller-owned UTF-8 JSON capability document using the same
// required_bytes/buffer contract as runtime status. It describes implemented
// API features, not official-checkpoint compatibility or performance.
JARVIS_NATIVE_API jarvis_status_code jarvis_get_capabilities(char *buffer, size_t buffer_capacity,
                                                             size_t *required_bytes);

// Load only the exact pinned Qwen3-0.6B tokenizer profile from a local asset
// directory. The four files are independently bounded and SHA-256 checked by
// the native loader; no download or substitute tokenizer is attempted. A
// tokenizer belongs to its runtime and must be destroyed before runtime teardown.
JARVIS_NATIVE_API jarvis_status_code jarvis_tokenizer_load(
    jarvis_runtime *runtime, const char *asset_directory,
    jarvis_tokenizer **out_tokenizer);
JARVIS_NATIVE_API void jarvis_tokenizer_destroy(jarvis_tokenizer *tokenizer);
JARVIS_NATIVE_API jarvis_status_code jarvis_tokenizer_get_info(
    jarvis_tokenizer *tokenizer, jarvis_tokenizer_info *info);
// input_utf8 is a pointer/length pair and may be empty. required_token_count
// reports the exact ID count. Empty text encodes to zero IDs; inputs beyond the
// tokenizer profile's model_max_length are rejected, never truncated.
JARVIS_NATIVE_API jarvis_status_code jarvis_tokenizer_encode(
    jarvis_tokenizer *tokenizer, const char *input_utf8, size_t input_bytes,
    uint32_t *output_token_ids, size_t output_capacity,
    size_t *required_token_count);
JARVIS_NATIVE_API jarvis_status_code jarvis_tokenizer_decode(
    jarvis_tokenizer *tokenizer, const uint32_t *token_ids, size_t token_count,
    uint32_t skip_special_tokens, char *output_utf8, size_t output_capacity,
    size_t *required_bytes);
// C ABI chat messages are the application's current text-only role/content
// shape. Rendering delegates to the pinned Qwen3ChatTemplate; no fallback or
// hand-invented template is used. required_bytes includes the trailing NUL.
JARVIS_NATIVE_API jarvis_status_code jarvis_tokenizer_render_chat(
    jarvis_tokenizer *tokenizer, const jarvis_chat_message *messages,
    size_t message_count, const jarvis_chat_template_options *options,
    char *output_utf8, size_t output_capacity, size_t *required_bytes);

// Load config.json and a single-file or standard sharded Safetensors checkpoint
// from model_directory. The returned model is ready only after the checkpoint
// has been parsed, materialized, and validated by Qwen3Model. At most one model
// may be loaded by a runtime. No synthetic/test-only construction is exposed.
// model_directory must be a valid NUL-terminated UTF-8 path. options may be NULL.
// Destroying the runtime expires child operations; child handles remain safe to destroy.
JARVIS_NATIVE_API jarvis_status_code jarvis_model_load(jarvis_runtime *runtime,
                                                       const char *model_directory,
                                                       const jarvis_model_options *options,
                                                       jarvis_model **out_model);
JARVIS_NATIVE_API void jarvis_model_destroy(jarvis_model *model);

// Model status is JSON. A returned model always has state "ready"; failures
// return a status code and are recorded by jarvis_get_last_error.
JARVIS_NATIVE_API jarvis_status_code jarvis_model_get_status(jarvis_model *model, char *buffer,
                                                             size_t buffer_capacity,
                                                             size_t *required_bytes);
JARVIS_NATIVE_API jarvis_status_code jarvis_model_get_config(jarvis_model *model,
                                                             jarvis_model_config *config);

// Stateless greedy token-ID generation. The prompt must be nonempty. The
// caller must provide capacity >= max_new_tokens before inference begins;
// required_capacity reports that bound, while generated_count reports the
// actual number emitted (which may be shorter after EOS). A final generated
// token is included. Generation does not modify any session cache.
JARVIS_NATIVE_API jarvis_status_code jarvis_model_generate_greedy(
    jarvis_model *model, const uint32_t *prompt_token_ids, size_t prompt_token_count,
    size_t max_new_tokens, uint32_t has_eos_token, uint32_t eos_token_id,
    uint32_t *output_token_ids, size_t output_capacity, size_t *required_capacity,
    size_t *generated_count);

// Incremental deterministic greedy token-ID generation. Creation copies the
// prompt and allocates a private KV cache but does not run inference. Each
// next() call returns at most one token; *has_token is zero at normal end.
// JARVIS_STATUS_CANCELLED means cancellation was observed and the private
// cache has been discarded. Concurrent next/status calls on one handle are
// serialized; when next is called concurrently, each caller may consume one
// successive token and caller-to-token assignment is unspecified. Cancellation
// is atomic and safe from another thread while next() executes; it takes effect
// after the current forward operation if one is already in progress. The caller
// owns the handle and must not destroy it concurrently with another API call.
JARVIS_NATIVE_API jarvis_status_code jarvis_generation_create(
    jarvis_model *model, const uint32_t *prompt_token_ids, size_t prompt_token_count,
    size_t max_new_tokens, uint32_t has_eos_token, uint32_t eos_token_id,
    jarvis_generation **out_generation);
JARVIS_NATIVE_API jarvis_status_code jarvis_generation_next(
    jarvis_generation *generation, uint32_t *output_token_id, uint32_t *has_token);
JARVIS_NATIVE_API jarvis_status_code jarvis_generation_cancel(jarvis_generation *generation);
JARVIS_NATIVE_API jarvis_status_code jarvis_generation_get_status(
    jarvis_generation *generation, jarvis_generation_status *status);
JARVIS_NATIVE_API void jarvis_generation_destroy(jarvis_generation *generation);

// Text generation encodes the complete UTF-8 prompt with the loaded pinned
// tokenizer and reuses the existing incremental greedy KV-cache generator. The
// prompt is never truncated. If requested output exceeds the remaining model
// context, generation stops with state PARTIAL / stop_reason CONTEXT_EXHAUSTED.
// A text poll consumes only enough token IDs to produce one nonempty, valid
// UTF-8 chunk or reach a terminal outcome. A NULL/short output buffer may
// advance generation once and cache that chunk; retry with the reported size
// to retrieve it without consuming another token. required_bytes includes NUL.
JARVIS_NATIVE_API jarvis_status_code jarvis_text_generation_create(
    jarvis_model *model, jarvis_tokenizer *tokenizer,
    const char *prompt_utf8, size_t prompt_bytes, size_t max_new_tokens,
    jarvis_text_generation **out_generation);
// Additive v1 API: the options structure is copied during this call. At most
// 16 nonempty UTF-8 stop strings of at most 1024 bytes each are accepted.
// Matching is exact and may span generated token/text chunks. The matched stop
// string and all following generated bytes are suppressed; status reports
// JARVIS_TEXT_STOP_SEQUENCE. A NULL options pointer is equivalent to no stops.
JARVIS_NATIVE_API jarvis_status_code jarvis_text_generation_create_with_options(
    jarvis_model *model, jarvis_tokenizer *tokenizer,
    const char *prompt_utf8, size_t prompt_bytes, size_t max_new_tokens,
    const jarvis_text_generation_options *options,
    jarvis_text_generation **out_generation);
JARVIS_NATIVE_API jarvis_status_code jarvis_text_generation_next(
    jarvis_text_generation *generation, char *output_utf8,
    size_t output_capacity, size_t *required_bytes, uint32_t *has_text_chunk);
JARVIS_NATIVE_API jarvis_status_code jarvis_text_generation_cancel(
    jarvis_text_generation *generation);
JARVIS_NATIVE_API jarvis_status_code jarvis_text_generation_get_status(
    jarvis_text_generation *generation, jarvis_text_generation_status *status);
JARVIS_NATIVE_API void jarvis_text_generation_destroy(
    jarvis_text_generation *generation);

// Each session owns an independent fixed-batch KV cache. Destroying its model
// makes the still-live session expired; reset and destroy remain safe. Calls
// that mutate/query one session are serialized by the implementation.
JARVIS_NATIVE_API jarvis_status_code jarvis_session_create(jarvis_model *model,
                                                           const jarvis_session_options *options,
                                                           jarvis_session **out_session);
JARVIS_NATIVE_API void jarvis_session_destroy(jarvis_session *session);
JARVIS_NATIVE_API jarvis_status_code jarvis_session_reset(jarvis_session *session);
JARVIS_NATIVE_API jarvis_status_code jarvis_session_get_status(jarvis_session *session,
                                                               jarvis_session_status *status);

// token_count must equal session batch_size * sequence_length. token IDs are
// uint32, logits are contiguous F32 [batch, sequence, vocab] in batch-major
// order. required_logit_elements reports the exact output size. A NULL/short
// logits buffer returns BUFFER_TOO_SMALL without running inference or advancing
// the cache. On any failed inference the cache cursor remains unchanged.
JARVIS_NATIVE_API jarvis_status_code jarvis_session_forward(
    jarvis_session *session, const uint32_t *token_ids, size_t token_count, size_t sequence_length,
    float *logits, size_t logits_capacity, size_t *required_logit_elements);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* JARVIS_NATIVE_C_API_H */
