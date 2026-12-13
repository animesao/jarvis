#include "jarvis/runtime/runtime.h"
#include "jarvis/api/c_api.h"

#include <locale>
#include <sstream>

namespace jarvis::runtime {

Runtime::Runtime(RuntimeOptions options)
    : options_(options), cpu_features_(backend::cpu::detect_cpu_features()),
      memory_manager_(std::make_shared<memory::MemoryManager>(options.memory_limit_bytes)) {}

const RuntimeOptions &Runtime::options() const noexcept { return options_; }

const backend::cpu::CpuFeatures &Runtime::cpu_features() const noexcept { return cpu_features_; }

const char *Runtime::active_backend() const noexcept {
    // The scalar path remains the general fallback; selected F32 matrix
    // operations dispatch separately and are reported in status_json().
    return "scalar";
}

bool Runtime::model_loaded() const noexcept {
    return model_loaded_.load(std::memory_order_acquire);
}

void Runtime::set_model_loaded(const bool loaded) noexcept {
    model_loaded_.store(loaded, std::memory_order_release);
}

std::shared_ptr<memory::MemoryManager> Runtime::memory_manager() const noexcept {
    return memory_manager_;
}

std::string Runtime::status_json() const {
    std::ostringstream output;
    output.imbue(std::locale::classic());
    output << "{\"abi_version\":" << JARVIS_RUNTIME_ABI_VERSION << ",\"state\":\"initialized\""
           << ",\"backend\":\"" << active_backend() << "\""
           << ",\"model_loaded\":" << (model_loaded() ? "true" : "false")
           << ",\"avx2_available\":" << (cpu_features_.avx2 ? "true" : "false")
           << ",\"fma3_available\":" << (cpu_features_.fma3 ? "true" : "false")
           << ",\"avx2_fma_kernels_available\":"
           << (backend::cpu::avx2_fma_kernels_available() ? "true" : "false")
           << ",\"memory_used_bytes\":" << memory_manager_->used_bytes()
           << ",\"memory_limit_bytes\":" << memory_manager_->limit_bytes() << '}';
    return output.str();
}

} // namespace jarvis::runtime
