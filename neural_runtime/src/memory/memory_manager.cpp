#include "jarvis/memory/memory_manager.h"

#include <limits>

namespace jarvis::memory {

MemoryManager::MemoryManager(const std::size_t limit_bytes) noexcept
    : limit_bytes_(limit_bytes) {}

bool MemoryManager::try_reserve(const std::size_t bytes) noexcept {
    std::size_t current = used_bytes_.load(std::memory_order_relaxed);
    for (;;) {
        if (bytes > std::numeric_limits<std::size_t>::max() - current ||
            (limit_bytes_ != 0 &&
             (current > limit_bytes_ || bytes > limit_bytes_ - current))) {
            record_allocation_failure();
            return false;
        }
        if (used_bytes_.compare_exchange_weak(
                current, current + bytes,
                std::memory_order_acq_rel,
                std::memory_order_relaxed)) {
            std::size_t peak = peak_used_bytes_.load(std::memory_order_relaxed);
            const std::size_t now = current + bytes;
            while (peak < now &&
                   !peak_used_bytes_.compare_exchange_weak(
                       peak, now, std::memory_order_release, std::memory_order_relaxed)) {}
            return true;
        }
    }
}

void MemoryManager::release(const std::size_t bytes) noexcept {
    std::size_t current = used_bytes_.load(std::memory_order_relaxed);
    for (;;) {
        // Saturating subtraction keeps this noexcept even if a future caller
        // accidentally releases twice; normal tensor ownership releases once.
        const std::size_t next = current >= bytes ? current - bytes : 0;
        if (used_bytes_.compare_exchange_weak(
                current, next,
                std::memory_order_acq_rel,
                std::memory_order_relaxed)) {
            return;
        }
    }
}

std::size_t MemoryManager::used_bytes() const noexcept {
    return used_bytes_.load(std::memory_order_acquire);
}

std::size_t MemoryManager::peak_used_bytes() const noexcept {
    return peak_used_bytes_.load(std::memory_order_acquire);
}

std::size_t MemoryManager::limit_bytes() const noexcept {
    return limit_bytes_;
}

std::size_t MemoryManager::allocation_failures() const noexcept {
    return allocation_failures_.load(std::memory_order_acquire);
}

void MemoryManager::record_allocation_failure() noexcept {
    std::size_t current = allocation_failures_.load(std::memory_order_relaxed);
    while (current != std::numeric_limits<std::size_t>::max() &&
           !allocation_failures_.compare_exchange_weak(
               current, current + 1U,
               std::memory_order_relaxed,
               std::memory_order_relaxed)) {}
}

}  // namespace jarvis::memory
