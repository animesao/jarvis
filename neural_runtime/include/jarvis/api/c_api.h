#ifndef JARVIS_NATIVE_C_API_H
#define JARVIS_NATIVE_C_API_H

#include <stddef.h>
#include <stdint.h>

#include "jarvis/api/export.h"

#ifdef __cplusplus
extern "C" {
#endif

#define JARVIS_RUNTIME_ABI_VERSION 1u

typedef struct jarvis_runtime jarvis_runtime;

typedef enum jarvis_status_code {
    JARVIS_STATUS_OK = 0,
    JARVIS_STATUS_INVALID_ARGUMENT = 1,
    JARVIS_STATUS_ABI_MISMATCH = 2,
    JARVIS_STATUS_OUT_OF_MEMORY = 3,
    JARVIS_STATUS_INTERNAL_ERROR = 4,
    JARVIS_STATUS_BUFFER_TOO_SMALL = 5
} jarvis_status_code;

typedef struct jarvis_runtime_options {
    uint32_t struct_size;
    uint32_t abi_version;
    uint64_t memory_limit_bytes; /* zero means unlimited */
} jarvis_runtime_options;

JARVIS_NATIVE_API uint32_t jarvis_get_abi_version(void);

// options may be NULL to use defaults. On failure, *out_runtime is NULL.
JARVIS_NATIVE_API jarvis_status_code jarvis_runtime_create(
    const jarvis_runtime_options* options,
    jarvis_runtime** out_runtime);
JARVIS_NATIVE_API void jarvis_runtime_destroy(jarvis_runtime* runtime);

// Strings are UTF-8. required_bytes includes the trailing NUL. Passing a NULL
// buffer or a short buffer reports the required size and returns BUFFER_TOO_SMALL.
JARVIS_NATIVE_API jarvis_status_code jarvis_get_runtime_status(
    jarvis_runtime* runtime,
    char* buffer,
    size_t buffer_capacity,
    size_t* required_bytes);
JARVIS_NATIVE_API jarvis_status_code jarvis_get_last_error(
    jarvis_runtime* runtime,
    char* buffer,
    size_t buffer_capacity,
    size_t* required_bytes);
JARVIS_NATIVE_API jarvis_status_code jarvis_clear_last_error(jarvis_runtime* runtime);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* JARVIS_NATIVE_C_API_H */
