#pragma once

#include "jarvis/api/export.h"
#include "jarvis/tensor/tensor.h"

#include <cstddef>
#include <filesystem>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace jarvis::model {

namespace detail {
class MappedFile;
}

class JARVIS_NATIVE_API SafetensorsError final : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

struct SafetensorsOptions final {
    // Header JSON is decoded into a bounded DOM; limits protect against
    // pathological files while allowing ordinary model checkpoint headers.
    std::size_t max_header_bytes{16U * 1024U * 1024U};
    std::size_t max_tensor_count{100'000U};
};

struct SafetensorsTensorInfo final {
    std::string name;
    tensor::DataType dtype{tensor::DataType::F32};
    std::vector<std::size_t> shape;
    // Offsets are relative to the Safetensors data section, not the file start.
    std::size_t data_begin{0};
    std::size_t data_end{0};

    [[nodiscard]] std::size_t byte_size() const noexcept {
        return data_end - data_begin;
    }
};

// A lifetime-safe zero-copy view into a read-only mapped Safetensors file.
// Callers should use memcpy or dtype-aware loads; a tensor's byte offset is not
// guaranteed to satisfy the alignment required for arbitrary C++ scalar casts.
class JARVIS_NATIVE_API SafetensorsTensor final {
public:
    [[nodiscard]] const SafetensorsTensorInfo& info() const noexcept;
    [[nodiscard]] std::span<const std::byte> bytes() const noexcept;
    // Copies the little-endian payload into independent, aligned tensor storage.
    [[nodiscard]] tensor::Tensor to_tensor(
        std::shared_ptr<memory::MemoryManager> memory = {}) const;

private:
    friend class SafetensorsFile;
    SafetensorsTensor(std::shared_ptr<const detail::MappedFile> owner,
                      SafetensorsTensorInfo info,
                      std::size_t absolute_file_offset) noexcept;

    std::shared_ptr<const detail::MappedFile> owner_;
    SafetensorsTensorInfo info_;
    std::size_t absolute_file_offset_{0};
};

// Reads and validates a single Safetensors file. The mapped file is shared by
// returned tensor views, so a view remains valid after the reader is destroyed.
class JARVIS_NATIVE_API SafetensorsFile final {
public:
    [[nodiscard]] static SafetensorsFile open(
        const std::filesystem::path& path,
        SafetensorsOptions options = {});

    [[nodiscard]] const std::filesystem::path& path() const noexcept;
    [[nodiscard]] const std::vector<SafetensorsTensorInfo>& tensors() const noexcept;
    [[nodiscard]] const std::unordered_map<std::string, std::string>& metadata() const noexcept;
    [[nodiscard]] bool contains(std::string_view name) const;
    [[nodiscard]] SafetensorsTensor tensor(std::string_view name) const;
    [[nodiscard]] std::size_t file_size_bytes() const noexcept;
    [[nodiscard]] std::size_t data_section_size_bytes() const noexcept;

private:
    SafetensorsFile(std::filesystem::path path,
                    std::shared_ptr<const detail::MappedFile> mapping,
                    std::size_t data_section_offset,
                    std::vector<SafetensorsTensorInfo> tensors,
                    std::unordered_map<std::string, std::string> metadata,
                    std::unordered_map<std::string, std::size_t> tensor_index) noexcept;

    std::filesystem::path path_;
    std::shared_ptr<const detail::MappedFile> mapping_;
    std::size_t data_section_offset_{0};
    std::vector<SafetensorsTensorInfo> tensors_;
    std::unordered_map<std::string, std::string> metadata_;
    std::unordered_map<std::string, std::size_t> tensor_index_;
};

}  // namespace jarvis::model
