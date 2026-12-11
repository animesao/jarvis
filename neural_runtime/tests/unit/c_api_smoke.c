#include "jarvis/api/c_api.h"

#include <stdio.h>
#include <string.h>

int main(void) {
    jarvis_runtime* runtime = NULL;
    jarvis_runtime_options options;
    options.struct_size = (uint32_t)sizeof(options);
    options.abi_version = JARVIS_RUNTIME_ABI_VERSION;
    options.memory_limit_bytes = 4096;

    if (jarvis_get_abi_version() != JARVIS_RUNTIME_ABI_VERSION) {
        fprintf(stderr, "unexpected native runtime ABI version\n");
        return 1;
    }
    if (jarvis_runtime_create(&options, &runtime) != JARVIS_STATUS_OK || runtime == NULL) {
        fprintf(stderr, "runtime create failed\n");
        return 2;
    }

    char status[512];
    size_t required = 0;
    if (jarvis_get_runtime_status(runtime, status, sizeof(status), &required) !=
        JARVIS_STATUS_OK) {
        fprintf(stderr, "runtime status query failed\n");
        jarvis_runtime_destroy(runtime);
        return 3;
    }
    if (strstr(status, "\"backend\":\"scalar\"") == NULL ||
        strstr(status, "\"model_loaded\":false") == NULL || required == 0) {
        fprintf(stderr, "runtime status does not report the implemented state\n");
        jarvis_runtime_destroy(runtime);
        return 4;
    }

    char too_small[1] = {'x'};
    if (jarvis_get_runtime_status(runtime, too_small, sizeof(too_small), &required) !=
        JARVIS_STATUS_BUFFER_TOO_SMALL || too_small[0] != '\0' || required <= sizeof(too_small)) {
        fprintf(stderr, "small output buffer was not handled safely\n");
        jarvis_runtime_destroy(runtime);
        return 5;
    }

    char error[64];
    if (jarvis_get_last_error(runtime, error, sizeof(error), &required) != JARVIS_STATUS_OK ||
        error[0] != '\0') {
        fprintf(stderr, "expected an empty initial error string\n");
        jarvis_runtime_destroy(runtime);
        return 6;
    }
    if (jarvis_clear_last_error(runtime) != JARVIS_STATUS_OK) {
        fprintf(stderr, "clear last error failed\n");
        jarvis_runtime_destroy(runtime);
        return 7;
    }

    options.abi_version += 1;
    jarvis_runtime* rejected = NULL;
    if (jarvis_runtime_create(&options, &rejected) != JARVIS_STATUS_ABI_MISMATCH ||
        rejected != NULL) {
        fprintf(stderr, "ABI mismatch was not rejected\n");
        jarvis_runtime_destroy(runtime);
        return 8;
    }

    options.abi_version = JARVIS_RUNTIME_ABI_VERSION;
    options.struct_size = (uint32_t)sizeof(options.abi_version);
    if (jarvis_runtime_create(&options, &rejected) != JARVIS_STATUS_INVALID_ARGUMENT ||
        rejected != NULL) {
        fprintf(stderr, "truncated options struct was not rejected\\n");
        jarvis_runtime_destroy(runtime);
        return 9;
    }

    jarvis_runtime_destroy(runtime);
    jarvis_runtime_destroy(NULL);
    puts("C ABI smoke test passed.");
    return 0;
}
