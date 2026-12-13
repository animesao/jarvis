#include "jarvis/backend/cpu/cpu_features.h"

#include <cstdint>

#if defined(_MSC_VER) && (defined(_M_IX86) || defined(_M_X64))
#  include <intrin.h>
#elif defined(__GNUC__) && (defined(__i386__) || defined(__x86_64__))
#  include <cpuid.h>
#endif

namespace jarvis::backend::cpu {

CpuFeatures detect_cpu_features() noexcept {
    CpuFeatures result{};

#if defined(_MSC_VER) && (defined(_M_IX86) || defined(_M_X64))
    result.x86 = true;
    int registers[4] = {0, 0, 0, 0};
    __cpuid(registers, 0);
    const int max_leaf = registers[0];
    if (max_leaf < 1) {
        return result;
    }

    __cpuidex(registers, 1, 0);
    const unsigned int ecx = static_cast<unsigned int>(registers[2]);
    const bool hardware_avx = (ecx & (1U << 28U)) != 0;
    const bool hardware_fma = (ecx & (1U << 12U)) != 0;
    const bool osxsave = (ecx & (1U << 27U)) != 0;
    if (!hardware_avx || !osxsave) {
        return result;
    }
    result.os_avx_state = (_xgetbv(0) & 0x6U) == 0x6U;
    result.fma3 = result.os_avx_state && hardware_fma;
    if (result.os_avx_state && max_leaf >= 7) {
        __cpuidex(registers, 7, 0);
        result.avx2 = (static_cast<unsigned int>(registers[1]) & (1U << 5U)) != 0;
    }
#elif defined(__GNUC__) && (defined(__i386__) || defined(__x86_64__))
    result.x86 = true;
    unsigned int eax = 0;
    unsigned int ebx = 0;
    unsigned int ecx = 0;
    unsigned int edx = 0;
    const unsigned int max_leaf = __get_cpuid_max(0, nullptr);
    if (max_leaf < 1 || !__get_cpuid(1, &eax, &ebx, &ecx, &edx)) {
        return result;
    }

    const bool hardware_avx = (ecx & bit_AVX) != 0;
    const bool hardware_fma = (ecx & bit_FMA) != 0;
    const bool osxsave = (ecx & bit_OSXSAVE) != 0;
    if (!hardware_avx || !osxsave) {
        return result;
    }

    std::uint32_t xcr0_low = 0;
    std::uint32_t xcr0_high = 0;
    __asm__ volatile("xgetbv" : "=a"(xcr0_low), "=d"(xcr0_high) : "c"(0));
    const std::uint64_t xcr0 = (static_cast<std::uint64_t>(xcr0_high) << 32U) |
                               static_cast<std::uint64_t>(xcr0_low);
    result.os_avx_state = (xcr0 & 0x6U) == 0x6U;
    result.fma3 = result.os_avx_state && hardware_fma;
    if (result.os_avx_state && max_leaf >= 7) {
        unsigned int subleaf_eax = 0;
        unsigned int subleaf_ebx = 0;
        unsigned int subleaf_ecx = 0;
        unsigned int subleaf_edx = 0;
        if (__get_cpuid_count(7, 0, &subleaf_eax, &subleaf_ebx,
                              &subleaf_ecx, &subleaf_edx)) {
            result.avx2 = (subleaf_ebx & bit_AVX2) != 0;
        }
    }
#else
    // Scalar backend remains valid on non-x86 targets.
#endif

    return result;
}

bool avx2_fma_kernels_available() noexcept {
#if defined(JARVIS_HAVE_AVX2_FMA_KERNELS)
    static const CpuFeatures features = detect_cpu_features();
    return features.os_avx_state && features.avx2 && features.fma3;
#else
    return false;
#endif
}

}  // namespace jarvis::backend::cpu
