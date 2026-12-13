#include "jarvis/tensor/tensor.h"

#include "jarvis/memory/memory_manager.h"

#include <bit>
#include <cstring>
#include <limits>
#include <new>
#include <stdexcept>
#include <string>
#include <utility>

namespace jarvis::tensor {
namespace {

std::size_t checked_element_count(const std::vector<std::size_t>& shape) {
    std::size_t count = 1;
    for (const std::size_t dimension : shape) {
        if (dimension == 0) {
            return 0;
        }
        if (count > std::numeric_limits<std::size_t>::max() / dimension) {
            throw std::overflow_error("tensor element count overflows size_t");
        }
        count *= dimension;
    }
    return count;
}

std::vector<std::size_t> make_contiguous_strides(
    const std::vector<std::size_t>& shape) {
    std::vector<std::size_t> strides(shape.size(), 1);
    std::size_t stride = 1;
    for (std::size_t axis = shape.size(); axis > 0; --axis) {
        const std::size_t index = axis - 1;
        strides[index] = stride;
        const std::size_t dimension = shape[index];
        if (dimension != 0 &&
            stride > std::numeric_limits<std::size_t>::max() / dimension) {
            throw std::overflow_error("tensor strides overflow size_t");
        }
        stride *= dimension;
    }
    return strides;
}

std::size_t maximum_reachable_offset(
    const std::vector<std::size_t>& shape,
    const std::vector<std::size_t>& strides,
    const std::size_t offset,
    const std::size_t element_count) {
    if (element_count == 0) {
        return offset;
    }

    std::size_t maximum = offset;
    for (std::size_t axis = 0; axis < shape.size(); ++axis) {
        const std::size_t extent = shape[axis] - 1;
        if (strides[axis] != 0 &&
            extent > (std::numeric_limits<std::size_t>::max() - maximum) /
                         strides[axis]) {
            throw std::overflow_error("tensor view offset overflows size_t");
        }
        maximum += extent * strides[axis];
    }
    return maximum;
}

std::uint16_t float_to_bf16(const float value) noexcept {
    std::uint32_t bits = std::bit_cast<std::uint32_t>(value);
    const std::uint32_t exponent = bits & 0x7f800000U;
    const std::uint32_t mantissa = bits & 0x007fffffU;
    if (exponent == 0x7f800000U && mantissa != 0) {
        // Preserve NaN rather than rounding a small payload to infinity.
        return static_cast<std::uint16_t>((bits >> 16U) | 0x0040U);
    }
    // Round-to-nearest, ties-to-even before discarding the low 16 bits.
    const std::uint32_t rounding_bias = 0x7fffU + ((bits >> 16U) & 1U);
    bits += rounding_bias;
    return static_cast<std::uint16_t>(bits >> 16U);
}

float bf16_to_float(const std::uint16_t value) noexcept {
    return std::bit_cast<float>(static_cast<std::uint32_t>(value) << 16U);
}

}  // namespace

struct Tensor::Storage final {
    Storage(const std::size_t byte_count,
            const DataType data_type,
            std::shared_ptr<memory::MemoryManager> memory_manager)
        : bytes(byte_count), type(data_type), memory(std::move(memory_manager)) {
        if (memory && !memory->try_reserve(bytes)) {
            throw std::bad_alloc();
        }
        try {
            if (bytes != 0) {
                data = ::operator new(bytes, std::align_val_t{kTensorAlignment});
                std::memset(data, 0, bytes);
            }
        } catch (...) {
            if (memory) {
                memory->record_allocation_failure();
                memory->release(bytes);
            }
            throw;
        }
    }

    ~Storage() {
        if (data != nullptr) {
            ::operator delete(data, std::align_val_t{kTensorAlignment});
        }
        if (memory) {
            memory->release(bytes);
        }
    }

    Storage(const Storage&) = delete;
    Storage& operator=(const Storage&) = delete;

    std::size_t bytes{0};
    DataType type{DataType::F32};
    void* data{nullptr};
    std::shared_ptr<memory::MemoryManager> memory;
};

std::size_t data_type_size(const DataType type) {
    switch (type) {
        case DataType::F32:
            return sizeof(float);
        case DataType::BF16:
            return sizeof(std::uint16_t);
    }
    throw std::invalid_argument("unsupported tensor data type");
}

const char* data_type_name(const DataType type) noexcept {
    switch (type) {
        case DataType::F32:
            return "f32";
        case DataType::BF16:
            return "bf16";
    }
    return "unknown";
}

Tensor::Tensor(std::shared_ptr<Storage> storage,
               std::vector<std::size_t> shape,
               std::vector<std::size_t> strides,
               const std::size_t offset_elements,
               const std::size_t element_count) noexcept
    : storage_(std::move(storage)),
      shape_(std::move(shape)),
      strides_(std::move(strides)),
      offset_elements_(offset_elements),
      element_count_(element_count) {}

Tensor Tensor::allocate(std::vector<std::size_t> shape,
                        const DataType type,
                        std::shared_ptr<memory::MemoryManager> memory) {
    const std::size_t count = checked_element_count(shape);
    const std::size_t item_size = data_type_size(type);
    if (count > std::numeric_limits<std::size_t>::max() / item_size) {
        throw std::overflow_error("tensor byte size overflows size_t");
    }
    const std::size_t bytes = count * item_size;
    auto storage = std::make_shared<Storage>(bytes, type, std::move(memory));
    auto strides = make_contiguous_strides(shape);
    return Tensor(std::move(storage), std::move(shape), std::move(strides), 0, count);
}

Tensor Tensor::from_f32(std::vector<std::size_t> shape,
                        const std::span<const float> values,
                        std::shared_ptr<memory::MemoryManager> memory) {
    const std::size_t count = checked_element_count(shape);
    if (values.size() != count) {
        throw std::invalid_argument("value count does not match tensor shape");
    }
    Tensor result = allocate(std::move(shape), DataType::F32, std::move(memory));
    if (count != 0) {
        std::memcpy(result.data(), values.data(), count * sizeof(float));
    }
    return result;
}

Tensor Tensor::from_little_endian_bytes(
    std::vector<std::size_t> shape,
    const DataType type,
    const std::span<const std::byte> values,
    std::shared_ptr<memory::MemoryManager> memory) {
    const std::size_t count = checked_element_count(shape);
    const std::size_t item_size = data_type_size(type);
    if (count > std::numeric_limits<std::size_t>::max() / item_size) {
        throw std::overflow_error("tensor byte size overflows size_t");
    }
    const std::size_t byte_count = count * item_size;
    if (values.size() != byte_count) {
        throw std::invalid_argument("byte count does not match tensor shape and data type");
    }

    Tensor result = allocate(std::move(shape), type, std::move(memory));
    if (byte_count == 0) {
        return result;
    }
    if constexpr (std::endian::native == std::endian::little) {
        std::memcpy(result.data(), values.data(), byte_count);
    } else if constexpr (std::endian::native == std::endian::big) {
        auto* destination = static_cast<std::byte*>(result.data());
        for (std::size_t element = 0; element < count; ++element) {
            for (std::size_t byte = 0; byte < item_size; ++byte) {
                destination[element * item_size + byte] =
                    values[element * item_size + item_size - byte - 1];
            }
        }
    } else {
        throw std::runtime_error("unsupported mixed-endian tensor host");
    }
    return result;
}

bool Tensor::valid() const noexcept {
    return static_cast<bool>(storage_);
}

DataType Tensor::type() const {
    if (!storage_) {
        throw std::logic_error("tensor is not initialized");
    }
    return storage_->type;
}

const std::vector<std::size_t>& Tensor::shape() const noexcept {
    return shape_;
}

const std::vector<std::size_t>& Tensor::strides() const noexcept {
    return strides_;
}

std::size_t Tensor::rank() const noexcept {
    return shape_.size();
}

std::size_t Tensor::element_count() const noexcept {
    return element_count_;
}

std::size_t Tensor::storage_bytes() const noexcept {
    return storage_ ? storage_->bytes : 0;
}

std::size_t Tensor::offset_elements() const noexcept {
    return offset_elements_;
}

bool Tensor::is_contiguous() const noexcept {
    if (!storage_) {
        return false;
    }
    std::size_t expected_stride = 1;
    for (std::size_t axis = shape_.size(); axis > 0; --axis) {
        const std::size_t index = axis - 1;
        const std::size_t dimension = shape_[index];
        if (dimension == 0) {
            return true;
        }
        if (dimension > 1 && strides_[index] != expected_stride) {
            return false;
        }
        if (expected_stride > std::numeric_limits<std::size_t>::max() / dimension) {
            return false;
        }
        expected_stride *= dimension;
    }
    return true;
}

std::shared_ptr<memory::MemoryManager> Tensor::memory_manager() const noexcept {
    return storage_ ? storage_->memory : nullptr;
}

void* Tensor::data() {
    if (!storage_) {
        throw std::logic_error("tensor is not initialized");
    }
    if (storage_->data == nullptr) {
        return nullptr;
    }
    auto* bytes = static_cast<std::byte*>(storage_->data);
    return bytes + offset_elements_ * data_type_size(storage_->type);
}

const void* Tensor::data() const {
    if (!storage_) {
        throw std::logic_error("tensor is not initialized");
    }
    if (storage_->data == nullptr) {
        return nullptr;
    }
    const auto* bytes = static_cast<const std::byte*>(storage_->data);
    return bytes + offset_elements_ * data_type_size(storage_->type);
}

std::size_t Tensor::physical_offset(const std::size_t logical_index) const {
    if (!storage_) {
        throw std::logic_error("tensor is not initialized");
    }
    if (logical_index >= element_count_) {
        throw std::out_of_range("tensor logical index is out of range");
    }

    std::size_t remaining = logical_index;
    std::size_t physical = offset_elements_;
    for (std::size_t axis = shape_.size(); axis > 0; --axis) {
        const std::size_t index = axis - 1;
        const std::size_t coordinate = remaining % shape_[index];
        remaining /= shape_[index];
        physical += coordinate * strides_[index];
    }
    return physical;
}

float Tensor::get(const std::size_t logical_index) const {
    const std::size_t physical = physical_offset(logical_index);
    const auto* base = static_cast<const std::byte*>(storage_->data);
    if (storage_->type == DataType::F32) {
        float value = 0.0F;
        std::memcpy(&value, base + physical * sizeof(float), sizeof(float));
        return value;
    }
    std::uint16_t value = 0;
    std::memcpy(&value, base + physical * sizeof(std::uint16_t), sizeof(value));
    return bf16_to_float(value);
}

void Tensor::set(const std::size_t logical_index, const float value) {
    const std::size_t physical = physical_offset(logical_index);
    auto* base = static_cast<std::byte*>(storage_->data);
    if (storage_->type == DataType::F32) {
        std::memcpy(base + physical * sizeof(float), &value, sizeof(value));
        return;
    }
    const std::uint16_t converted = float_to_bf16(value);
    std::memcpy(base + physical * sizeof(converted), &converted, sizeof(converted));
}

Tensor Tensor::view(std::vector<std::size_t> shape,
                    std::vector<std::size_t> strides,
                    const std::size_t relative_offset) const {
    if (!storage_) {
        throw std::logic_error("cannot create a view of an uninitialized tensor");
    }
    if (shape.size() != strides.size()) {
        throw std::invalid_argument("view shape and strides have different ranks");
    }
    const std::size_t count = checked_element_count(shape);
    if (relative_offset > std::numeric_limits<std::size_t>::max() - offset_elements_) {
        throw std::overflow_error("tensor view start offset overflows size_t");
    }
    const std::size_t child_offset = offset_elements_ + relative_offset;
    const std::size_t parent_max = maximum_reachable_offset(
        shape_, strides_, offset_elements_, element_count_);

    if (element_count_ == 0) {
        if (count != 0 || relative_offset != 0) {
            throw std::out_of_range("empty tensor can only create an empty view at its origin");
        }
    } else if (count == 0) {
        if (child_offset > parent_max && child_offset - parent_max > 1) {
            throw std::out_of_range("empty tensor view starts outside the parent view");
        }
    } else {
        const std::size_t child_max = maximum_reachable_offset(
            shape, strides, child_offset, count);
        if (child_offset < offset_elements_ || child_max > parent_max) {
            throw std::out_of_range("tensor view exceeds parent storage bounds");
        }
    }

    const std::size_t storage_elements = storage_->bytes / data_type_size(storage_->type);
    if ((count != 0 && maximum_reachable_offset(shape, strides, child_offset, count) >=
                            storage_elements) ||
        (count == 0 && child_offset > storage_elements)) {
        throw std::out_of_range("tensor view exceeds allocated storage");
    }
    return Tensor(storage_, std::move(shape), std::move(strides), child_offset, count);
}

Tensor Tensor::reshape(std::vector<std::size_t> new_shape) const {
    if (!storage_) {
        throw std::logic_error("cannot reshape an uninitialized tensor");
    }
    if (!is_contiguous()) {
        throw std::invalid_argument("reshape requires a contiguous tensor");
    }
    const std::size_t new_count = checked_element_count(new_shape);
    if (new_count != element_count_) {
        throw std::invalid_argument("reshape changes the number of elements");
    }
    auto new_strides = make_contiguous_strides(new_shape);
    return Tensor(storage_, std::move(new_shape), std::move(new_strides),
                  offset_elements_, new_count);
}

Tensor Tensor::transpose(const std::size_t axis_a, const std::size_t axis_b) const {
    if (!storage_) {
        throw std::logic_error("cannot transpose an uninitialized tensor");
    }
    if (axis_a >= rank() || axis_b >= rank()) {
        throw std::out_of_range("transpose axis is out of range");
    }
    auto new_shape = shape_;
    auto new_strides = strides_;
    std::swap(new_shape[axis_a], new_shape[axis_b]);
    std::swap(new_strides[axis_a], new_strides[axis_b]);
    return view(std::move(new_shape), std::move(new_strides));
}

}  // namespace jarvis::tensor
