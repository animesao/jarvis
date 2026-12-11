#include "jarvis/api/c_api.h"

#include "jarvis/runtime/runtime.h"

#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <string>

struct jarvis_runtime final {
    explicit jarvis_runtime(const jarvis::runtime::RuntimeOptions& options)
        : implementation(options) {}

    jarvis::runtime::Runtime implementation;
    std::mutex error_mutex;
    std::string last_error;
};

namespace {

void set_error(jarvis_runtime* runtime, const std::string& message) noexcept {
    if (runtime == nullptr) {
        return;
    }
    try {
        std::lock_guard<std::mutex> lock(runtime->error_mutex);
        runtime->last_error = message;
    } catch (...) {
        // Error reporting must not throw through the C ABI.
    }
}

jarvis_status_code copy_utf8(const std::string& value,
                             char* buffer,
                             const std::size_t buffer_capacity,
                             std::size_t* required_bytes) noexcept {
    if (required_bytes == nullptr) {
        return JARVIS_STATUS_INVALID_ARGUMENT;
    }
    if (value.size() == std::numeric_limits<std::size_t>::max()) {
        return JARVIS_STATUS_INTERNAL_ERROR;
    }
    const std::size_t required = value.size() + 1;
    *required_bytes = required;
    if (buffer == nullptr || buffer_capacity < required) {
        if (buffer != nullptr && buffer_capacity != 0) {
            buffer[0] = '\0';
        }
        return JARVIS_STATUS_BUFFER_TOO_SMALL;
    }
    std::memcpy(buffer, value.c_str(), required);
    return JARVIS_STATUS_OK;
}

jarvis::runtime::RuntimeOptions parse_options(const jarvis_runtime_options* options,
                                               jarvis_status_code& status) {
    jarvis::runtime::RuntimeOptions parsed{};
    status = JARVIS_STATUS_OK;
    if (options == nullptr) {
        return parsed;
    }
    if (options->struct_size < sizeof(options->struct_size) ||
        options->struct_size < offsetof(jarvis_runtime_options, abi_version) +
                                   sizeof(options->abi_version)) {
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

}  // namespace

extern "C" {

uint32_t jarvis_get_abi_version(void) {
    return JARVIS_RUNTIME_ABI_VERSION;
}

jarvis_status_code jarvis_runtime_create(const jarvis_runtime_options* options,
                                         jarvis_runtime** out_runtime) {
    if (out_runtime == nullptr) {
        return JARVIS_STATUS_INVALID_ARGUMENT;
    }
    *out_runtime = nullptr;

    jarvis_status_code parse_status = JARVIS_STATUS_OK;
    const auto runtime_options = parse_options(options, parse_status);
    if (parse_status != JARVIS_STATUS_OK) {
        return parse_status;
    }
    try {
        *out_runtime = new jarvis_runtime(runtime_options);
        return JARVIS_STATUS_OK;
    } catch (const std::bad_alloc&) {
        return JARVIS_STATUS_OUT_OF_MEMORY;
    } catch (...) {
        return JARVIS_STATUS_INTERNAL_ERROR;
    }
}

void jarvis_runtime_destroy(jarvis_runtime* runtime) {
    delete runtime;
}

jarvis_status_code jarvis_get_runtime_status(jarvis_runtime* runtime,
                                             char* buffer,
                                             const size_t buffer_capacity,
                                             size_t* required_bytes) {
    if (runtime == nullptr || required_bytes == nullptr) {
        return JARVIS_STATUS_INVALID_ARGUMENT;
    }
    try {
        const jarvis_status_code result = copy_utf8(
            runtime->implementation.status_json(), buffer, buffer_capacity, required_bytes);
        if (result != JARVIS_STATUS_OK && result != JARVIS_STATUS_BUFFER_TOO_SMALL) {
            set_error(runtime, "could not copy runtime status to caller buffer");
        }
        return result;
    } catch (const std::bad_alloc&) {
        set_error(runtime, "out of memory while creating runtime status");
        return JARVIS_STATUS_OUT_OF_MEMORY;
    } catch (const std::exception& error) {
        set_error(runtime, error.what());
        return JARVIS_STATUS_INTERNAL_ERROR;
    } catch (...) {
        set_error(runtime, "unknown error while creating runtime status");
        return JARVIS_STATUS_INTERNAL_ERROR;
    }
}

jarvis_status_code jarvis_get_last_error(jarvis_runtime* runtime,
                                         char* buffer,
                                         const size_t buffer_capacity,
                                         size_t* required_bytes) {
    if (runtime == nullptr || required_bytes == nullptr) {
        return JARVIS_STATUS_INVALID_ARGUMENT;
    }
    try {
        std::string message;
        {
            std::lock_guard<std::mutex> lock(runtime->error_mutex);
            message = runtime->last_error;
        }
        return copy_utf8(message, buffer, buffer_capacity, required_bytes);
    } catch (const std::bad_alloc&) {
        return JARVIS_STATUS_OUT_OF_MEMORY;
    } catch (...) {
        return JARVIS_STATUS_INTERNAL_ERROR;
    }
}

jarvis_status_code jarvis_clear_last_error(jarvis_runtime* runtime) {
    if (runtime == nullptr) {
        return JARVIS_STATUS_INVALID_ARGUMENT;
    }
    try {
        std::lock_guard<std::mutex> lock(runtime->error_mutex);
        runtime->last_error.clear();
        return JARVIS_STATUS_OK;
    } catch (...) {
        return JARVIS_STATUS_INTERNAL_ERROR;
    }
}

}  // extern "C"
