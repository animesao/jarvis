#include "jarvis/model/safetensors.h"

#include "json_parser.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <system_error>
#include <utility>

#if defined(_WIN32)
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  include <windows.h>
#else
#  include <cerrno>
#  include <fcntl.h>
#  include <sys/mman.h>
#  include <sys/stat.h>
#  include <unistd.h>
#endif

namespace jarvis::model {
#if defined(_WIN32)
static std::string system_error_message(const char* operation, const unsigned long error_code) {
    return std::string(operation) + " failed (OS error " +
           std::to_string(error_code) + ")";
}
#else
static std::string system_error_message(const char* operation, const int error_code) {
    return std::string(operation) + " failed: " + std::strerror(error_code);
}
#endif
}  // namespace jarvis::model

namespace jarvis::model::detail {

class MappedFile final {
public:
    static std::shared_ptr<MappedFile> open(const std::filesystem::path& path) {
        auto file = std::shared_ptr<MappedFile>(new MappedFile());
#if defined(_WIN32)
        file->file_handle_ = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ,
                                         nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (file->file_handle_ == INVALID_HANDLE_VALUE) {
            file->file_handle_ = nullptr;
            throw SafetensorsError(system_error_message("CreateFileW", GetLastError()));
        }

        LARGE_INTEGER file_size{};
        if (!GetFileSizeEx(file->file_handle_, &file_size)) {
            throw SafetensorsError(system_error_message("GetFileSizeEx", GetLastError()));
        }
        if (file_size.QuadPart <= 0) {
            throw SafetensorsError("file is empty");
        }
        const auto unsigned_size = static_cast<std::uint64_t>(file_size.QuadPart);
        if (unsigned_size > static_cast<std::uint64_t>(
                                std::numeric_limits<std::size_t>::max())) {
            throw SafetensorsError("file is too large for this process address space");
        }
        file->size_ = static_cast<std::size_t>(unsigned_size);
        file->mapping_handle_ = CreateFileMappingW(file->file_handle_, nullptr,
                                                   PAGE_READONLY, 0, 0, nullptr);
        if (file->mapping_handle_ == nullptr) {
            throw SafetensorsError(system_error_message("CreateFileMappingW", GetLastError()));
        }
        file->view_ = MapViewOfFile(file->mapping_handle_, FILE_MAP_READ, 0, 0, 0);
        if (file->view_ == nullptr) {
            throw SafetensorsError(system_error_message("MapViewOfFile", GetLastError()));
        }
#else
        int flags = O_RDONLY;
#  ifdef O_CLOEXEC
        flags |= O_CLOEXEC;
#  endif
        file->file_descriptor_ = ::open(path.c_str(), flags);
        if (file->file_descriptor_ < 0) {
            throw SafetensorsError(system_error_message("open", errno));
        }

        struct stat file_stat {};
        if (::fstat(file->file_descriptor_, &file_stat) != 0) {
            throw SafetensorsError(system_error_message("fstat", errno));
        }
        if (file_stat.st_size <= 0) {
            throw SafetensorsError("file is empty");
        }
        const auto unsigned_size = static_cast<std::uintmax_t>(file_stat.st_size);
        if (unsigned_size > static_cast<std::uintmax_t>(
                                std::numeric_limits<std::size_t>::max())) {
            throw SafetensorsError("file is too large for this process address space");
        }
        file->size_ = static_cast<std::size_t>(unsigned_size);
        file->view_ = ::mmap(nullptr, file->size_, PROT_READ, MAP_PRIVATE,
                             file->file_descriptor_, 0);
        if (file->view_ == MAP_FAILED) {
            file->view_ = nullptr;
            throw SafetensorsError(system_error_message("mmap", errno));
        }
#endif
        return file;
    }

    ~MappedFile() {
#if defined(_WIN32)
        if (view_ != nullptr) {
            UnmapViewOfFile(view_);
        }
        if (mapping_handle_ != nullptr) {
            CloseHandle(mapping_handle_);
        }
        if (file_handle_ != nullptr) {
            CloseHandle(file_handle_);
        }
#else
        if (view_ != nullptr) {
            ::munmap(view_, size_);
        }
        if (file_descriptor_ >= 0) {
            ::close(file_descriptor_);
        }
#endif
    }

    MappedFile(const MappedFile&) = delete;
    MappedFile& operator=(const MappedFile&) = delete;

    [[nodiscard]] const std::byte* data() const noexcept {
        return static_cast<const std::byte*>(view_);
    }

    [[nodiscard]] std::size_t size() const noexcept {
        return size_;
    }

private:
    MappedFile() = default;

#if defined(_WIN32)
    HANDLE file_handle_{nullptr};
    HANDLE mapping_handle_{nullptr};
#else
    int file_descriptor_{-1};
#endif
    void* view_{nullptr};
    std::size_t size_{0};
};

}  // namespace jarvis::model::detail

namespace jarvis::model {
namespace {

using detail::JsonParser;
using detail::JsonValue;
using detail::as_array;
using detail::as_object;
using detail::as_string;
using detail::as_u64;

std::size_t to_size(const std::uint64_t value, const char* context) {
    if (value > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())) {
        throw SafetensorsError(std::string(context) + " does not fit in size_t");
    }
    return static_cast<std::size_t>(value);
}

std::size_t checked_element_count(const std::vector<std::size_t>& shape,
                                  const std::string& tensor_name) {
    std::size_t count = 1;
    for (const std::size_t dimension : shape) {
        if (dimension == 0) {
            return 0;
        }
        if (count > std::numeric_limits<std::size_t>::max() / dimension) {
            throw SafetensorsError("tensor '" + tensor_name + "' shape overflows size_t");
        }
        count *= dimension;
    }
    return count;
}

tensor::DataType parse_dtype(const std::string& name, const std::string& tensor_name) {
    if (name == "F32") {
        return tensor::DataType::F32;
    }
    if (name == "BF16") {
        return tensor::DataType::BF16;
    }
    throw SafetensorsError("tensor '" + tensor_name + "' uses unsupported dtype '" +
                           name + "' (native reader currently supports F32 and BF16)");
}

std::uint64_t read_u64_le(const std::byte* bytes) noexcept {
    std::uint64_t result = 0;
    for (std::size_t index = 0; index < 8; ++index) {
        result |= static_cast<std::uint64_t>(std::to_integer<unsigned char>(bytes[index]))
                  << (index * 8U);
    }
    return result;
}

}  // namespace

SafetensorsTensor::SafetensorsTensor(
    std::shared_ptr<const detail::MappedFile> owner,
    SafetensorsTensorInfo info,
    const std::size_t absolute_file_offset) noexcept
    : owner_(std::move(owner)),
      info_(std::move(info)),
      absolute_file_offset_(absolute_file_offset) {}

const SafetensorsTensorInfo& SafetensorsTensor::info() const noexcept {
    return info_;
}

std::span<const std::byte> SafetensorsTensor::bytes() const noexcept {
    if (!owner_) {
        return {};
    }
    return {owner_->data() + absolute_file_offset_, info_.byte_size()};
}

tensor::Tensor SafetensorsTensor::to_tensor(
    std::shared_ptr<memory::MemoryManager> memory) const {
    if (!owner_) {
        throw SafetensorsError("cannot materialize an empty Safetensors tensor handle");
    }
    return tensor::Tensor::from_little_endian_bytes(
        info_.shape, info_.dtype, bytes(), std::move(memory));
}

SafetensorsFile::SafetensorsFile(
    std::filesystem::path path,
    std::shared_ptr<const detail::MappedFile> mapping,
    const std::size_t data_section_offset,
    std::vector<SafetensorsTensorInfo> tensors,
    std::unordered_map<std::string, std::string> metadata,
    std::unordered_map<std::string, std::size_t> tensor_index) noexcept
    : path_(std::move(path)),
      mapping_(std::move(mapping)),
      data_section_offset_(data_section_offset),
      tensors_(std::move(tensors)),
      metadata_(std::move(metadata)),
      tensor_index_(std::move(tensor_index)) {}

SafetensorsFile SafetensorsFile::open(const std::filesystem::path& path,
                                      const SafetensorsOptions options) {
    const std::string display_path = path.string();
    try {
        const auto mapping = detail::MappedFile::open(path);
        if (mapping->size() < 8) {
            throw SafetensorsError("file is shorter than the 8-byte header length prefix");
        }
        const std::uint64_t header_bytes_u64 = read_u64_le(mapping->data());
        if (header_bytes_u64 == 0) {
            throw SafetensorsError("JSON header is empty");
        }
        if (header_bytes_u64 > static_cast<std::uint64_t>(options.max_header_bytes)) {
            throw SafetensorsError("JSON header exceeds the configured size limit");
        }
        if (header_bytes_u64 > static_cast<std::uint64_t>(mapping->size() - 8)) {
            throw SafetensorsError("JSON header extends beyond the file");
        }
        const std::size_t header_bytes = to_size(header_bytes_u64, "header length");
        const std::size_t data_section_offset = 8 + header_bytes;
        const std::size_t data_section_size = mapping->size() - data_section_offset;
        const std::string_view header(
            reinterpret_cast<const char*>(mapping->data() + 8), header_bytes);
        const JsonValue root = JsonParser(header).parse();
        const auto& root_object = as_object(root, "Safetensors root");

        const auto metadata_entry = root_object.find("__metadata__");
        const bool has_metadata = metadata_entry != root_object.end();
        std::unordered_map<std::string, std::string> metadata;
        if (has_metadata) {
            const auto& metadata_object = as_object(metadata_entry->second, "__metadata__");
            metadata.reserve(metadata_object.size());
            for (const auto& [key, value] : metadata_object) {
                metadata.emplace(key, as_string(value, "metadata value"));
            }
        }

        const std::size_t tensor_count = root_object.size() - (has_metadata ? 1U : 0U);
        if (tensor_count > options.max_tensor_count) {
            throw SafetensorsError("tensor count exceeds the configured limit");
        }
        std::vector<SafetensorsTensorInfo> tensors;
        tensors.reserve(tensor_count);
        std::unordered_map<std::string, std::size_t> tensor_index;
        tensor_index.reserve(tensor_count);

        for (const auto& [name, value] : root_object) {
            if (name == "__metadata__") {
                continue;
            }
            if (name.empty()) {
                throw SafetensorsError("tensor name is empty");
            }
            const auto& descriptor = as_object(value, "tensor descriptor");
            const auto dtype_entry = descriptor.find("dtype");
            const auto shape_entry = descriptor.find("shape");
            const auto offsets_entry = descriptor.find("data_offsets");
            if (dtype_entry == descriptor.end() || shape_entry == descriptor.end() ||
                offsets_entry == descriptor.end()) {
                throw SafetensorsError("tensor '" + name +
                                       "' is missing dtype, shape, or data_offsets");
            }
            if (descriptor.size() != 3) {
                throw SafetensorsError("tensor '" + name +
                                       "' has unexpected descriptor fields");
            }

            SafetensorsTensorInfo info;
            info.name = name;
            info.dtype = parse_dtype(as_string(dtype_entry->second, "tensor dtype"), name);

            const auto& shape = as_array(shape_entry->second, "tensor shape");
            info.shape.reserve(shape.size());
            for (const JsonValue& dimension_value : shape) {
                info.shape.push_back(to_size(as_u64(dimension_value, "shape dimension"),
                                             "shape dimension"));
            }
            const std::size_t element_count = checked_element_count(info.shape, name);
            const std::size_t element_size = tensor::data_type_size(info.dtype);
            if (element_count > std::numeric_limits<std::size_t>::max() / element_size) {
                throw SafetensorsError("tensor '" + name + "' byte size overflows size_t");
            }
            const std::size_t expected_bytes = element_count * element_size;

            const auto& offsets = as_array(offsets_entry->second, "tensor data_offsets");
            if (offsets.size() != 2) {
                throw SafetensorsError("tensor '" + name +
                                       "' data_offsets must contain exactly two values");
            }
            info.data_begin = to_size(as_u64(offsets[0], "tensor data offset"),
                                      "tensor data offset");
            info.data_end = to_size(as_u64(offsets[1], "tensor data offset"),
                                    "tensor data offset");
            if (info.data_end < info.data_begin) {
                throw SafetensorsError("tensor '" + name + "' has reversed data offsets");
            }
            if (info.data_end > data_section_size) {
                throw SafetensorsError("tensor '" + name + "' data range exceeds the file");
            }
            if (info.byte_size() != expected_bytes) {
                throw SafetensorsError("tensor '" + name + "' range is " +
                                       std::to_string(info.byte_size()) +
                                       " bytes; shape/dtype require " +
                                       std::to_string(expected_bytes));
            }
            const std::size_t index = tensors.size();
            tensor_index.emplace(info.name, index);
            tensors.push_back(std::move(info));
        }

        // The format stores tensor payloads as a packed data section. Reject
        // overlaps, gaps, and unreferenced trailing bytes before exposing views.
        std::vector<const SafetensorsTensorInfo*> ranges;
        ranges.reserve(tensors.size());
        for (const auto& info : tensors) {
            if (info.data_begin != info.data_end) {
                ranges.push_back(&info);
            }
        }
        std::sort(ranges.begin(), ranges.end(), [](const auto* lhs, const auto* rhs) {
            if (lhs->data_begin != rhs->data_begin) {
                return lhs->data_begin < rhs->data_begin;
            }
            return lhs->data_end < rhs->data_end;
        });
        std::size_t cursor = 0;
        for (const auto* range : ranges) {
            if (range->data_begin != cursor) {
                const char* reason = range->data_begin < cursor ? "overlapping" : "gapped";
                throw SafetensorsError(std::string(reason) +
                                       " tensor data ranges near '" + range->name + "'");
            }
            cursor = range->data_end;
        }
        if (cursor != data_section_size) {
            throw SafetensorsError("data section contains unreferenced trailing bytes");
        }

        return SafetensorsFile(path, mapping, data_section_offset,
                               std::move(tensors), std::move(metadata),
                               std::move(tensor_index));
    } catch (const SafetensorsError& error) {
        throw SafetensorsError(display_path + ": " + error.what());
    } catch (const detail::JsonParseError& error) {
        throw SafetensorsError(display_path + ": " + error.what());
    }
}

const std::filesystem::path& SafetensorsFile::path() const noexcept {
    return path_;
}

const std::vector<SafetensorsTensorInfo>& SafetensorsFile::tensors() const noexcept {
    return tensors_;
}

const std::unordered_map<std::string, std::string>&
SafetensorsFile::metadata() const noexcept {
    return metadata_;
}

bool SafetensorsFile::contains(const std::string_view name) const {
    return tensor_index_.find(std::string(name)) != tensor_index_.end();
}

SafetensorsTensor SafetensorsFile::tensor(const std::string_view name) const {
    const auto found = tensor_index_.find(std::string(name));
    if (found == tensor_index_.end()) {
        throw SafetensorsError("tensor '" + std::string(name) + "' was not found in '" +
                               path_.string() + "'");
    }
    const auto& info = tensors_[found->second];
    return SafetensorsTensor(mapping_, info, data_section_offset_ + info.data_begin);
}

std::size_t SafetensorsFile::file_size_bytes() const noexcept {
    return mapping_ ? mapping_->size() : 0;
}

std::size_t SafetensorsFile::data_section_size_bytes() const noexcept {
    return mapping_ ? mapping_->size() - data_section_offset_ : 0;
}

}  // namespace jarvis::model
