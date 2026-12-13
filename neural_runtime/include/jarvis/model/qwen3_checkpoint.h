#pragma once

#include "jarvis/api/export.h"
#include "jarvis/model/qwen3_config.h"
#include "jarvis/model/safetensors.h"

#include <cstddef>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace jarvis::model {

class JARVIS_NATIVE_API Qwen3CheckpointError final : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

struct Qwen3CheckpointOptions final {
    SafetensorsOptions safetensors{};
    std::size_t max_index_bytes{16U * 1024U * 1024U};
    std::size_t max_shards{4096U};
    std::size_t max_tensor_count{100'000U};
};

// Opens config.json and either a single model.safetensors file or the standard
// model.safetensors.index.json + shard set. All shard bytes remain read-only
// mapped; this validates metadata but does not materialize runtime Tensors.
class JARVIS_NATIVE_API Qwen3Checkpoint final {
public:
    [[nodiscard]] static Qwen3Checkpoint open(
        const std::filesystem::path& model_directory,
        Qwen3CheckpointOptions options = {});

    [[nodiscard]] const Qwen3Config& config() const noexcept;
    [[nodiscard]] const std::filesystem::path& model_directory() const noexcept;
    [[nodiscard]] const std::vector<std::filesystem::path>& shard_paths() const noexcept;
    [[nodiscard]] const std::vector<SafetensorsTensorInfo>& tensors() const noexcept;
    [[nodiscard]] bool contains(std::string_view name) const;
    [[nodiscard]] SafetensorsTensor tensor(std::string_view name) const;
    [[nodiscard]] std::size_t total_size_bytes() const noexcept;

private:
    struct TensorLocation final {
        std::size_t shard_index{0};
    };

    Qwen3Checkpoint() = default;

    Qwen3Config config_;
    std::filesystem::path model_directory_;
    std::vector<std::filesystem::path> shard_paths_;
    std::vector<SafetensorsFile> shards_;
    std::vector<SafetensorsTensorInfo> tensors_;
    std::unordered_map<std::string, TensorLocation> tensor_locations_;
    std::size_t total_size_bytes_{0};
};

}  // namespace jarvis::model
