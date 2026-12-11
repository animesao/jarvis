#pragma once

#include "jarvis/api/export.h"
#include "jarvis/backend/cpu/cpu_features.h"
#include "jarvis/memory/memory_manager.h"

#include <cstddef>
#include <memory>
#include <string>

namespace jarvis::runtime {

struct RuntimeOptions final {
    // Zero means no hard limit. A real model load is not implemented yet.
    std::size_t memory_limit_bytes{0};
};

class JARVIS_NATIVE_API Runtime final {
public:
    explicit Runtime(RuntimeOptions options = {});

    [[nodiscard]] const RuntimeOptions& options() const noexcept;
    [[nodiscard]] const backend::cpu::CpuFeatures& cpu_features() const noexcept;
    [[nodiscard]] const char* active_backend() const noexcept;
    [[nodiscard]] bool model_loaded() const noexcept;
    [[nodiscard]] std::shared_ptr<memory::MemoryManager> memory_manager() const noexcept;
    [[nodiscard]] std::string status_json() const;

private:
    RuntimeOptions options_;
    backend::cpu::CpuFeatures cpu_features_;
    std::shared_ptr<memory::MemoryManager> memory_manager_;
};

}  // namespace jarvis::runtime
