#pragma once

#include "jarvis/api/export.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace jarvis::memory {
class MemoryManager;
}

namespace jarvis::tensor {

enum class DataType : std::uint8_t {
    F32 = 1,
    BF16 = 2,
};

inline constexpr std::size_t kTensorAlignment = 64;

[[nodiscard]] JARVIS_NATIVE_API std::size_t data_type_size(DataType type);
[[nodiscard]] JARVIS_NATIVE_API const char* data_type_name(DataType type) noexcept;

// Owning tensors and views share an aligned storage allocation. Shapes and
// strides are measured in elements; views currently support non-negative
// strides only. get()/set() use a row-major logical linear index.
class JARVIS_NATIVE_API Tensor final {
public:
    Tensor() noexcept = default;

    [[nodiscard]] static Tensor allocate(
        std::vector<std::size_t> shape,
        DataType type = DataType::F32,
        std::shared_ptr<memory::MemoryManager> memory = {});

    [[nodiscard]] static Tensor from_f32(
        std::vector<std::size_t> shape,
        std::span<const float> values,
        std::shared_ptr<memory::MemoryManager> memory = {});

    // Copies a little-endian F32/BF16 payload into aligned owning storage.
    [[nodiscard]] static Tensor from_little_endian_bytes(
        std::vector<std::size_t> shape,
        DataType type,
        std::span<const std::byte> values,
        std::shared_ptr<memory::MemoryManager> memory = {});

    [[nodiscard]] bool valid() const noexcept;
    [[nodiscard]] DataType type() const;
    [[nodiscard]] const std::vector<std::size_t>& shape() const noexcept;
    [[nodiscard]] const std::vector<std::size_t>& strides() const noexcept;
    [[nodiscard]] std::size_t rank() const noexcept;
    [[nodiscard]] std::size_t element_count() const noexcept;
    [[nodiscard]] std::size_t storage_bytes() const noexcept;
    [[nodiscard]] std::size_t offset_elements() const noexcept;
    [[nodiscard]] bool is_contiguous() const noexcept;
    [[nodiscard]] std::shared_ptr<memory::MemoryManager> memory_manager() const noexcept;

    // data() points at this view's first logical element. Non-contiguous views
    // require consumers to honor strides; tensor kernels do so automatically.
    [[nodiscard]] void* data();
    [[nodiscard]] const void* data() const;

    [[nodiscard]] float get(std::size_t logical_index) const;
    void set(std::size_t logical_index, float value);

    // relative_offset is measured from this view's first element. The child
    // view must stay within the parent's enclosing physical address range.
    [[nodiscard]] Tensor view(
        std::vector<std::size_t> shape,
        std::vector<std::size_t> strides,
        std::size_t relative_offset = 0) const;

    [[nodiscard]] Tensor reshape(std::vector<std::size_t> new_shape) const;
    [[nodiscard]] Tensor transpose(std::size_t axis_a, std::size_t axis_b) const;

private:
    struct Storage;

    Tensor(std::shared_ptr<Storage> storage,
           std::vector<std::size_t> shape,
           std::vector<std::size_t> strides,
           std::size_t offset_elements,
           std::size_t element_count) noexcept;

    [[nodiscard]] std::size_t physical_offset(std::size_t logical_index) const;

    std::shared_ptr<Storage> storage_;
    std::vector<std::size_t> shape_;
    std::vector<std::size_t> strides_;
    std::size_t offset_elements_{0};
    std::size_t element_count_{0};
};

}  // namespace jarvis::tensor
