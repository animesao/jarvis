#pragma once

#include "jarvis/api/export.h"

#include <atomic>
#include <cstddef>

namespace jarvis::memory {

// A small accounting/budget primitive shared by tensor storage. A zero limit
// means that accounting remains enabled but no hard cap is applied.
class JARVIS_NATIVE_API MemoryManager final {
public:
    explicit MemoryManager(std::size_t limit_bytes = 0) noexcept;

    MemoryManager(const MemoryManager&) = delete;
    MemoryManager& operator=(const MemoryManager&) = delete;

    [[nodiscard]] bool try_reserve(std::size_t bytes) noexcept;
    void release(std::size_t bytes) noexcept;

    [[nodiscard]] std::size_t used_bytes() const noexcept;
    [[nodiscard]] std::size_t peak_used_bytes() const noexcept;
    [[nodiscard]] std::size_t limit_bytes() const noexcept;
    [[nodiscard]] std::size_t allocation_failures() const noexcept;

    // Records a system allocator failure that occurred after a successful
    // reservation. Budget rejections are counted by try_reserve itself.
    void record_allocation_failure() noexcept;

private:
    const std::size_t limit_bytes_;
    std::atomic<std::size_t> used_bytes_{0};
    std::atomic<std::size_t> peak_used_bytes_{0};
    std::atomic<std::size_t> allocation_failures_{0};
};

}  // namespace jarvis::memory
