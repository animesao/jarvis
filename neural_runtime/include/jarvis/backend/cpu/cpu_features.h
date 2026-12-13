#pragma once

#include "jarvis/api/export.h"

namespace jarvis::backend::cpu {

struct CpuFeatures final {
    bool x86{false};
    bool os_avx_state{false};
    bool avx2{false};
    bool fma3{false};
};

// Detects both CPU ISA support and OS-managed YMM state. Detection is safe on
// non-x86 systems and never executes AVX instructions.
[[nodiscard]] JARVIS_NATIVE_API CpuFeatures detect_cpu_features() noexcept;

// True only when this build contains the AVX2/FMA kernels and the current CPU
// and OS can execute them safely. Other operations remain on the scalar path.
[[nodiscard]] JARVIS_NATIVE_API bool avx2_fma_kernels_available() noexcept;

}  // namespace jarvis::backend::cpu
