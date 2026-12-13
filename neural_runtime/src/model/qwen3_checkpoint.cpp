#include "jarvis/model/qwen3_checkpoint.h"

#include "json_parser.h"

#include <algorithm>
#include <cstdint>
#include <fstream>
#include <limits>
#include <optional>
#include <set>
#include <string>
#include <system_error>
#include <unordered_set>
#include <utility>

namespace jarvis::model {
namespace {

constexpr std::size_t kLayerTensorCount = 11;
constexpr std::size_t kGlobalTensorCount = 2;  // token embedding and final norm

struct WeightIndex final {
    std::unordered_map<std::string, std::string> weight_map;
    std::vector<std::string> shard_names;
    bool has_total_size{false};
    std::uint64_t total_size{0};
};

void validate_shard_filename(const std::string& name);

std::string read_bounded_file(const std::filesystem::path& path,
                              const std::size_t max_bytes,
                              const char* description) {
    std::error_code error_code;
    const std::uintmax_t file_size = std::filesystem::file_size(path, error_code);
    if (error_code) {
        throw Qwen3CheckpointError("cannot stat " + std::string(description) + " '" +
                                   path.string() + "': " + error_code.message());
    }
    if (file_size == 0) {
        throw Qwen3CheckpointError(std::string(description) + " '" + path.string() +
                                   "' is empty");
    }
    if (file_size > static_cast<std::uintmax_t>(max_bytes)) {
        throw Qwen3CheckpointError(std::string(description) + " '" + path.string() +
                                   "' exceeds the configured size limit");
    }
    if (file_size > static_cast<std::uintmax_t>(
                         std::numeric_limits<std::streamsize>::max())) {
        throw Qwen3CheckpointError(std::string(description) + " is too large for stream I/O");
    }

    std::ifstream input(path, std::ios::binary);
    if (!input) {
        throw Qwen3CheckpointError("cannot open " + std::string(description) + " '" +
                                   path.string() + "'");
    }
    std::string contents(static_cast<std::size_t>(file_size), '\0');
    input.read(contents.data(), static_cast<std::streamsize>(contents.size()));
    if (!input || input.gcount() != static_cast<std::streamsize>(contents.size())) {
        throw Qwen3CheckpointError("short read while loading " + std::string(description) +
                                   " '" + path.string() + "'");
    }
    return contents;
}

WeightIndex parse_weight_index(const std::filesystem::path& path,
                               const Qwen3CheckpointOptions& options) {
    try {
        const std::string contents = read_bounded_file(
            path, options.max_index_bytes, "Safetensors index");
        const detail::JsonValue root = detail::JsonParser(contents).parse();
        const auto& root_object = detail::as_object(root, "Safetensors index root");
        const auto weight_map_entry = root_object.find("weight_map");
        if (weight_map_entry == root_object.end()) {
            throw Qwen3CheckpointError("Safetensors index is missing required 'weight_map'");
        }

        WeightIndex result;
        const auto& weight_map = detail::as_object(weight_map_entry->second, "weight_map");
        if (weight_map.empty()) {
            throw Qwen3CheckpointError("Safetensors index 'weight_map' is empty");
        }
        if (weight_map.size() > options.max_tensor_count) {
            throw Qwen3CheckpointError("Safetensors index tensor count exceeds the configured limit");
        }
        result.weight_map.reserve(weight_map.size());
        std::set<std::string> shard_names;
        for (const auto& [tensor_name, shard_value] : weight_map) {
            if (tensor_name.empty()) {
                throw Qwen3CheckpointError("Safetensors index contains an empty tensor name");
            }
            const std::string& shard_name = detail::as_string(shard_value, "weight_map shard name");
            validate_shard_filename(shard_name);
            result.weight_map.emplace(tensor_name, shard_name);
            shard_names.insert(shard_name);
        }
        if (shard_names.size() > options.max_shards) {
            throw Qwen3CheckpointError("Safetensors index shard count exceeds the configured limit");
        }
        result.shard_names.assign(shard_names.begin(), shard_names.end());

        const auto metadata_entry = root_object.find("metadata");
        if (metadata_entry != root_object.end()) {
            const auto& metadata = detail::as_object(metadata_entry->second, "index metadata");
            const auto total_size_entry = metadata.find("total_size");
            if (total_size_entry != metadata.end()) {
                result.total_size = detail::as_u64(total_size_entry->second, "metadata.total_size");
                result.has_total_size = true;
            }
        }
        return result;
    } catch (const Qwen3CheckpointError&) {
        throw;
    } catch (const detail::JsonParseError& error) {
        throw Qwen3CheckpointError(path.string() + ": " + error.what());
    }
}

void validate_shard_filename(const std::string& name) {
    if (name.empty() || name == "." || name == "..") {
        throw Qwen3CheckpointError("Safetensors shard filename is empty or reserved");
    }
    if (name.find_first_of("/\\:") != std::string::npos) {
        throw Qwen3CheckpointError("Safetensors shard path must be a filename, not a path: '" +
                                   name + "'");
    }
    for (const unsigned char character : name) {
        if (character == 0 || character < 0x20U || character == 0x7fU) {
            throw Qwen3CheckpointError("Safetensors shard filename contains a control character");
        }
    }
    constexpr std::string_view suffix = ".safetensors";
    if (name.size() <= suffix.size() ||
        std::string_view(name).substr(name.size() - suffix.size()) != suffix) {
        throw Qwen3CheckpointError("Safetensors shard filename must end in '.safetensors': '" +
                                   name + "'");
    }
}

std::filesystem::path resolve_shard_path(const std::filesystem::path& directory,
                                         const std::filesystem::path& canonical_directory,
                                         const std::string& shard_name) {
    validate_shard_filename(shard_name);
    const std::filesystem::path path = directory / std::filesystem::u8path(shard_name);
    std::error_code error_code;
    const std::filesystem::path canonical_path = std::filesystem::canonical(path, error_code);
    if (error_code) {
        throw Qwen3CheckpointError("cannot resolve Safetensors shard '" + path.string() +
                                   "': " + error_code.message());
    }
    if (!std::filesystem::is_regular_file(canonical_path, error_code) || error_code) {
        throw Qwen3CheckpointError("Safetensors shard is not a regular file: '" +
                                   path.string() + "'");
    }
    const std::filesystem::path relative = canonical_path.lexically_relative(canonical_directory);
    if (relative.empty() || relative.is_absolute() || relative.has_parent_path() ||
        relative.has_root_name()) {
        throw Qwen3CheckpointError("Safetensors shard resolves outside the model directory: '" +
                                   path.string() + "'");
    }
    return canonical_path;
}

std::string format_shape(const std::vector<std::size_t>& shape) {
    std::string result = "[";
    for (std::size_t index = 0; index < shape.size(); ++index) {
        if (index != 0) {
            result += ", ";
        }
        result += std::to_string(shape[index]);
    }
    result += "]";
    return result;
}

void require_shape(const std::unordered_map<std::string, const SafetensorsTensorInfo*>& tensors,
                   const std::string& name,
                   std::vector<std::size_t> expected_shape) {
    const auto found = tensors.find(name);
    if (found == tensors.end()) {
        throw Qwen3CheckpointError("required Qwen3 tensor '" + name + "' is missing");
    }
    if (found->second->shape != expected_shape) {
        throw Qwen3CheckpointError("Qwen3 tensor '" + name + "' has shape " +
                                   format_shape(found->second->shape) + "; expected " +
                                   format_shape(expected_shape));
    }
}

std::size_t expected_tensor_count(const Qwen3Config& config, const bool has_lm_head) {
    if (config.num_hidden_layers >
        (std::numeric_limits<std::size_t>::max() - kGlobalTensorCount -
         (has_lm_head ? 1U : 0U)) / kLayerTensorCount) {
        throw Qwen3CheckpointError("Qwen3 expected tensor count overflows size_t");
    }
    return config.num_hidden_layers * kLayerTensorCount + kGlobalTensorCount +
           (has_lm_head ? 1U : 0U);
}

void validate_qwen3_tensors(const Qwen3Config& config,
                            const std::vector<SafetensorsTensorInfo>& tensors,
                            const Qwen3Checkpoint& checkpoint) {
    std::unordered_map<std::string, const SafetensorsTensorInfo*> by_name;
    by_name.reserve(tensors.size());
    for (const auto& tensor : tensors) {
        by_name.emplace(tensor.name, &tensor);
    }

    const std::size_t minimum_count = expected_tensor_count(config, config.tie_word_embeddings
                                                                      ? false
                                                                      : true);
    const std::size_t maximum_count = config.tie_word_embeddings
        ? expected_tensor_count(config, true)
        : minimum_count;
    if (tensors.size() < minimum_count) {
        throw Qwen3CheckpointError("checkpoint contains " + std::to_string(tensors.size()) +
                                   " tensors; Qwen3 config requires at least " +
                                   std::to_string(minimum_count));
    }
    if (tensors.size() > maximum_count) {
        throw Qwen3CheckpointError("checkpoint contains " + std::to_string(tensors.size()) +
                                   " tensors; supported Qwen3 structure allows at most " +
                                   std::to_string(maximum_count));
    }

    require_shape(by_name, "model.embed_tokens.weight",
                  {config.vocab_size, config.hidden_size});
    require_shape(by_name, "model.norm.weight", {config.hidden_size});

    for (std::size_t layer = 0; layer < config.num_hidden_layers; ++layer) {
        const std::string prefix = "model.layers." + std::to_string(layer) + ".";
        const std::string attention = prefix + "self_attn.";
        const std::string mlp = prefix + "mlp.";
        require_shape(by_name, prefix + "input_layernorm.weight", {config.hidden_size});
        require_shape(by_name, prefix + "post_attention_layernorm.weight", {config.hidden_size});
        require_shape(by_name, attention + "q_proj.weight",
                      {config.q_projection_size(), config.hidden_size});
        require_shape(by_name, attention + "k_proj.weight",
                      {config.kv_projection_size(), config.hidden_size});
        require_shape(by_name, attention + "v_proj.weight",
                      {config.kv_projection_size(), config.hidden_size});
        require_shape(by_name, attention + "o_proj.weight",
                      {config.hidden_size, config.q_projection_size()});
        require_shape(by_name, attention + "q_norm.weight", {config.head_dim});
        require_shape(by_name, attention + "k_norm.weight", {config.head_dim});
        require_shape(by_name, mlp + "gate_proj.weight",
                      {config.intermediate_size, config.hidden_size});
        require_shape(by_name, mlp + "up_proj.weight",
                      {config.intermediate_size, config.hidden_size});
        require_shape(by_name, mlp + "down_proj.weight",
                      {config.hidden_size, config.intermediate_size});
    }

    const auto output_head = by_name.find("lm_head.weight");
    if (!config.tie_word_embeddings || output_head != by_name.end()) {
        require_shape(by_name, "lm_head.weight", {config.vocab_size, config.hidden_size});
    } else if (tensors.size() != minimum_count) {
        throw Qwen3CheckpointError(
            "checkpoint contains an unexpected tensor while tied lm_head.weight is omitted");
    }
    if (config.tie_word_embeddings && output_head != by_name.end()) {
        const SafetensorsTensor embedding = checkpoint.tensor("model.embed_tokens.weight");
        const SafetensorsTensor head = checkpoint.tensor("lm_head.weight");
        if (embedding.info().dtype != head.info().dtype ||
            embedding.bytes().size() != head.bytes().size() ||
            !std::equal(embedding.bytes().begin(), embedding.bytes().end(), head.bytes().begin())) {
            throw Qwen3CheckpointError(
                "config ties word embeddings, but lm_head.weight does not exactly match "
                "model.embed_tokens.weight");
        }
    }
}

}  // namespace

Qwen3Checkpoint Qwen3Checkpoint::open(const std::filesystem::path& model_directory,
                                      const Qwen3CheckpointOptions options) {
    std::error_code error_code;
    if (!std::filesystem::is_directory(model_directory, error_code) || error_code) {
        throw Qwen3CheckpointError("model path is not a readable directory: '" +
                                   model_directory.string() + "'");
    }
    const std::filesystem::path canonical_directory =
        std::filesystem::canonical(model_directory, error_code);
    if (error_code) {
        throw Qwen3CheckpointError("cannot resolve model directory '" +
                                   model_directory.string() + "': " + error_code.message());
    }

    Qwen3Checkpoint checkpoint;
    checkpoint.model_directory_ = canonical_directory;
    try {
        checkpoint.config_ = Qwen3Config::from_file(canonical_directory / "config.json");
    } catch (const Qwen3ConfigError& error) {
        throw Qwen3CheckpointError(error.what());
    }

    const std::filesystem::path index_path = canonical_directory / "model.safetensors.index.json";
    const bool has_index = std::filesystem::exists(index_path, error_code);
    if (error_code) {
        throw Qwen3CheckpointError("cannot inspect Safetensors index '" + index_path.string() +
                                   "': " + error_code.message());
    }

    std::optional<WeightIndex> index;
    std::vector<std::string> shard_names;
    if (has_index) {
        if (!std::filesystem::is_regular_file(index_path, error_code) || error_code) {
            throw Qwen3CheckpointError("Safetensors index is not a regular file: '" +
                                       index_path.string() + "'");
        }
        index = parse_weight_index(index_path, options);
        shard_names = index->shard_names;
    } else {
        const std::filesystem::path single_file = canonical_directory / "model.safetensors";
        if (!std::filesystem::is_regular_file(single_file, error_code) || error_code) {
            throw Qwen3CheckpointError(
                "model directory must contain model.safetensors or "
                "model.safetensors.index.json");
        }
        shard_names.emplace_back("model.safetensors");
    }
    if (shard_names.empty()) {
        throw Qwen3CheckpointError("checkpoint contains no Safetensors shards");
    }
    if (shard_names.size() > options.max_shards) {
        throw Qwen3CheckpointError("checkpoint shard count exceeds the configured limit");
    }

    std::unordered_set<std::string> loaded_names;
    if (index) {
        loaded_names.reserve(index->weight_map.size());
    }
    for (const std::string& shard_name : shard_names) {
        const std::filesystem::path shard_path = resolve_shard_path(
            canonical_directory, canonical_directory, shard_name);
        SafetensorsFile shard = [&] {
            try {
                return SafetensorsFile::open(shard_path, options.safetensors);
            } catch (const SafetensorsError& error) {
                throw Qwen3CheckpointError(error.what());
            }
        }();

        if (shard.tensors().size() > options.max_tensor_count - checkpoint.tensors_.size()) {
            throw Qwen3CheckpointError("checkpoint tensor count exceeds the configured limit");
        }
        if (shard.data_section_size_bytes() >
            std::numeric_limits<std::size_t>::max() - checkpoint.total_size_bytes_) {
            throw Qwen3CheckpointError("checkpoint total weight size overflows size_t");
        }
        const std::size_t shard_index = checkpoint.shards_.size();
        for (const SafetensorsTensorInfo& tensor : shard.tensors()) {
            if (index) {
                const auto map_entry = index->weight_map.find(tensor.name);
                if (map_entry == index->weight_map.end()) {
                    throw Qwen3CheckpointError("tensor '" + tensor.name + "' in shard '" +
                                               shard_name + "' is absent from weight_map");
                }
                if (map_entry->second != shard_name) {
                    throw Qwen3CheckpointError("tensor '" + tensor.name + "' is stored in '" +
                                               shard_name + "' but weight_map names '" +
                                               map_entry->second + "'");
                }
                loaded_names.insert(tensor.name);
            }
            if (!checkpoint.tensor_locations_.emplace(
                    tensor.name, TensorLocation{shard_index}).second) {
                throw Qwen3CheckpointError("tensor '" + tensor.name +
                                           "' appears in more than one shard");
            }
            checkpoint.tensors_.push_back(tensor);
        }
        checkpoint.total_size_bytes_ += shard.data_section_size_bytes();
        checkpoint.shard_paths_.push_back(shard_path);
        checkpoint.shards_.push_back(std::move(shard));
    }

    if (index) {
        if (loaded_names.size() != index->weight_map.size()) {
            for (const auto& [tensor_name, shard_name] : index->weight_map) {
                (void)shard_name;
                if (!loaded_names.contains(tensor_name)) {
                    throw Qwen3CheckpointError("weight_map tensor '" + tensor_name +
                                               "' is missing from its shard");
                }
            }
        }
        if (index->has_total_size) {
            if (index->total_size > static_cast<std::uint64_t>(
                                        std::numeric_limits<std::size_t>::max()) ||
                static_cast<std::size_t>(index->total_size) != checkpoint.total_size_bytes_) {
                throw Qwen3CheckpointError("index metadata.total_size does not match mapped "
                                           "Safetensors payload size");
            }
        }
    }

    validate_qwen3_tensors(checkpoint.config_, checkpoint.tensors_, checkpoint);
    return checkpoint;
}

const Qwen3Config& Qwen3Checkpoint::config() const noexcept {
    return config_;
}

const std::filesystem::path& Qwen3Checkpoint::model_directory() const noexcept {
    return model_directory_;
}

const std::vector<std::filesystem::path>& Qwen3Checkpoint::shard_paths() const noexcept {
    return shard_paths_;
}

const std::vector<SafetensorsTensorInfo>& Qwen3Checkpoint::tensors() const noexcept {
    return tensors_;
}

bool Qwen3Checkpoint::contains(const std::string_view name) const {
    return tensor_locations_.find(std::string(name)) != tensor_locations_.end();
}

SafetensorsTensor Qwen3Checkpoint::tensor(const std::string_view name) const {
    const auto found = tensor_locations_.find(std::string(name));
    if (found == tensor_locations_.end()) {
        throw Qwen3CheckpointError("checkpoint does not contain tensor '" +
                                   std::string(name) + "'");
    }
    return shards_.at(found->second.shard_index).tensor(name);
}

std::size_t Qwen3Checkpoint::total_size_bytes() const noexcept {
    return total_size_bytes_;
}

}  // namespace jarvis::model
