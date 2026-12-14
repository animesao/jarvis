#include "jarvis/memory/memory_manager.h"
#include "jarvis/model/qwen3_checkpoint.h"
#include "jarvis/model/qwen3_weights.h"

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

int failures = 0;
std::atomic<unsigned long long> directory_counter{0};

#define CHECK(condition)                                                            \
    do {                                                                            \
        if (!(condition)) {                                                         \
            std::cerr << __FILE__ << ':' << __LINE__ << ": CHECK failed: "         \
                      << #condition << '\n';                                       \
            ++failures;                                                             \
        }                                                                           \
    } while (false)

struct FixtureTensor final {
    std::string name;
    std::vector<std::size_t> shape;
    std::vector<std::byte> bytes;
};

class TemporaryModelDirectory final {
public:
    TemporaryModelDirectory() {
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        const auto id = directory_counter.fetch_add(1, std::memory_order_relaxed);
        path_ = std::filesystem::temp_directory_path() /
            ("jarvis_qwen3_checkpoint_" + std::to_string(stamp) + "_" +
             std::to_string(id));
        std::filesystem::create_directories(path_);
        if (!std::filesystem::is_directory(path_)) {
            throw std::runtime_error("could not create checkpoint test directory");
        }
    }
    TemporaryModelDirectory(const TemporaryModelDirectory&) = delete;
    TemporaryModelDirectory& operator=(const TemporaryModelDirectory&) = delete;
    ~TemporaryModelDirectory() {
        if (!path_.empty()) {
            std::error_code ignored;
            std::filesystem::remove_all(path_, ignored);
        }
    }
    [[nodiscard]] const std::filesystem::path& path() const noexcept { return path_; }

private:
    std::filesystem::path path_;
};

void write_text_file(const std::filesystem::path& path, const std::string& contents) {
    std::ofstream output(path, std::ios::binary | std::ios::trunc);
    if (!output) {
        throw std::runtime_error("could not create model fixture file");
    }
    output.write(contents.data(), static_cast<std::streamsize>(contents.size()));
    output.close();
    if (!output) {
        throw std::runtime_error("could not write model fixture file");
    }
}

void write_config(const std::filesystem::path& directory, const bool tie_embeddings) {
    const std::string config = std::string(R"json({
  "model_type":"qwen3",
  "architectures":["Qwen3ForCausalLM"],
  "hidden_size":4,
  "intermediate_size":6,
  "num_hidden_layers":2,
  "num_attention_heads":2,
  "num_key_value_heads":1,
  "head_dim":2,
  "vocab_size":5,
  "rms_norm_eps":1e-6,
  "rope_theta":1000000.0,
  "max_position_embeddings":64,
  "hidden_act":"silu",
  "tie_word_embeddings":)json") + (tie_embeddings ? "true" : "false") + R"json(,
  "attention_bias":false
})json";
    write_text_file(directory / "config.json", config);
}

std::vector<FixtureTensor> make_model_tensors(const bool tie_embeddings,
                                               const bool include_lm_head,
                                               const bool matching_tied_head = true) {
    std::vector<FixtureTensor> tensors;
    const auto append = [&tensors, tie_embeddings, matching_tied_head](
                            std::string name, std::vector<std::size_t> shape) {
        std::size_t elements = 1;
        for (const std::size_t dimension : shape) {
            elements *= dimension;
        }
        std::byte fill{0x00};
        if (name == "model.embed_tokens.weight") {
            fill = std::byte{0x5a};
        } else if (name == "lm_head.weight") {
            fill = tie_embeddings && matching_tied_head ? std::byte{0x5a} : std::byte{0x33};
        }
        tensors.push_back(FixtureTensor{
            std::move(name), std::move(shape), std::vector<std::byte>(elements * 4U, fill)});
    };

    append("model.embed_tokens.weight", {5, 4});
    append("model.norm.weight", {4});
    for (std::size_t layer = 0; layer < 2; ++layer) {
        const std::string prefix = "model.layers." + std::to_string(layer) + ".";
        const std::string attention = prefix + "self_attn.";
        const std::string mlp = prefix + "mlp.";
        append(prefix + "input_layernorm.weight", {4});
        append(prefix + "post_attention_layernorm.weight", {4});
        append(attention + "q_proj.weight", {4, 4});
        append(attention + "k_proj.weight", {2, 4});
        append(attention + "v_proj.weight", {2, 4});
        append(attention + "o_proj.weight", {4, 4});
        append(attention + "q_norm.weight", {2});
        append(attention + "k_norm.weight", {2});
        append(mlp + "gate_proj.weight", {6, 4});
        append(mlp + "up_proj.weight", {6, 4});
        append(mlp + "down_proj.weight", {4, 6});
    }
    if (!tie_embeddings || include_lm_head) {
        append("lm_head.weight", {5, 4});
    }
    return tensors;
}

std::size_t write_safetensors(const std::filesystem::path& path,
                              const std::vector<FixtureTensor>& tensors) {
    std::string header = "{";
    std::size_t offset = 0;
    std::vector<std::byte> data;
    for (std::size_t index = 0; index < tensors.size(); ++index) {
        const FixtureTensor& tensor = tensors[index];
        if (index != 0) {
            header += ',';
        }
        header += '"' + tensor.name + "\":{\"dtype\":\"F32\",\"shape\":[";
        for (std::size_t dimension = 0; dimension < tensor.shape.size(); ++dimension) {
            if (dimension != 0) {
                header += ',';
            }
            header += std::to_string(tensor.shape[dimension]);
        }
        header += "],\"data_offsets\":[" + std::to_string(offset) + ',';
        offset += tensor.bytes.size();
        header += std::to_string(offset) + "]}";
        data.insert(data.end(), tensor.bytes.begin(), tensor.bytes.end());
    }
    header += '}';

    std::ofstream output(path, std::ios::binary | std::ios::trunc);
    if (!output) {
        throw std::runtime_error("could not create Safetensors fixture");
    }
    const auto header_size = static_cast<std::uint64_t>(header.size());
    for (unsigned int byte = 0; byte < 8; ++byte) {
        output.put(static_cast<char>((header_size >> (byte * 8U)) & 0xffU));
    }
    output.write(header.data(), static_cast<std::streamsize>(header.size()));
    if (!data.empty()) {
        output.write(reinterpret_cast<const char*>(data.data()),
                     static_cast<std::streamsize>(data.size()));
    }
    output.close();
    if (!output) {
        throw std::runtime_error("could not write Safetensors fixture");
    }
    return data.size();
}

void write_index(const std::filesystem::path& directory,
                 const std::vector<std::pair<std::string, std::string>>& weight_map,
                 const std::size_t total_size,
                 const bool include_total_size = true) {
    std::ostringstream index;
    index << '{';
    if (include_total_size) {
        index << "\"metadata\":{\"total_size\":" << total_size << "},";
    }
    index << "\"weight_map\":{";
    for (std::size_t item = 0; item < weight_map.size(); ++item) {
        if (item != 0) {
            index << ',';
        }
        index << '"' << weight_map[item].first << "\":\""
              << weight_map[item].second << '"';
    }
    index << "}}";
    write_text_file(directory / "model.safetensors.index.json", index.str());
}

std::size_t write_sharded_model(const std::filesystem::path& directory,
                                const std::vector<FixtureTensor>& tensors,
                                const std::vector<std::string>& shard_names,
                                std::vector<std::pair<std::string, std::string>>& weight_map) {
    std::vector<std::vector<FixtureTensor>> shards(shard_names.size());
    for (std::size_t index = 0; index < tensors.size(); ++index) {
        const std::size_t shard = index % shard_names.size();
        shards[shard].push_back(tensors[index]);
        weight_map.emplace_back(tensors[index].name, shard_names[shard]);
    }
    std::size_t total_size = 0;
    for (std::size_t shard = 0; shard < shard_names.size(); ++shard) {
        total_size += write_safetensors(directory / shard_names[shard], shards[shard]);
    }
    return total_size;
}

void expect_checkpoint_error(const std::filesystem::path& directory,
                             const std::string& expected_message) {
    try {
        (void)jarvis::model::Qwen3Checkpoint::open(directory);
        std::cerr << "Expected Qwen3 checkpoint error: " << expected_message << '\n';
        ++failures;
    } catch (const jarvis::model::Qwen3CheckpointError& error) {
        CHECK(std::string(error.what()).find(expected_message) != std::string::npos);
    } catch (const std::exception& error) {
        std::cerr << "Wrong checkpoint exception: " << error.what() << '\n';
        ++failures;
    }
}

void test_single_file_checkpoint() {
    TemporaryModelDirectory directory;
    write_config(directory.path(), false);
    const auto tensors = make_model_tensors(false, true);
    const std::size_t total_size = write_safetensors(
        directory.path() / "model.safetensors", tensors);

    const auto checkpoint = jarvis::model::Qwen3Checkpoint::open(directory.path());
    CHECK(checkpoint.config().hidden_size == 4);
    CHECK(!checkpoint.config().tie_word_embeddings);
    CHECK(checkpoint.shard_paths().size() == 1);
    CHECK(checkpoint.tensors().size() == 25);
    CHECK(checkpoint.total_size_bytes() == total_size);
    CHECK(checkpoint.contains("model.embed_tokens.weight"));
    CHECK(checkpoint.contains("lm_head.weight"));
    CHECK(!checkpoint.contains("model.layers.0.self_attn.o_proj.bias"));

    const auto q_proj = checkpoint.tensor("model.layers.0.self_attn.q_proj.weight");
    CHECK(q_proj.info().shape == std::vector<std::size_t>({4, 4}));
    CHECK(q_proj.bytes().size() == 4U * 4U * sizeof(float));

    try {
        (void)checkpoint.tensor("missing.weight");
        CHECK(false);
    } catch (const jarvis::model::Qwen3CheckpointError& error) {
        CHECK(std::string(error.what()).find("does not contain tensor") != std::string::npos);
    }
}

void test_sharded_checkpoint_and_index_validation() {
    TemporaryModelDirectory directory;
    write_config(directory.path(), false);
    const auto tensors = make_model_tensors(false, true);
    const std::vector<std::string> shard_names{
        "model-00001-of-00003.safetensors",
        "model-00002-of-00003.safetensors",
        "model-00003-of-00003.safetensors"};
    std::vector<std::pair<std::string, std::string>> weight_map;
    const std::size_t total_size = write_sharded_model(
        directory.path(), tensors, shard_names, weight_map);
    write_index(directory.path(), weight_map, total_size);

    const auto checkpoint = jarvis::model::Qwen3Checkpoint::open(directory.path());
    CHECK(checkpoint.shard_paths().size() == 3);
    CHECK(checkpoint.tensors().size() == tensors.size());
    CHECK(checkpoint.total_size_bytes() == total_size);
    CHECK(checkpoint.tensor("model.layers.1.mlp.down_proj.weight").info().shape ==
          std::vector<std::size_t>({4, 6}));

    auto memory = std::make_shared<jarvis::memory::MemoryManager>(total_size);
    {
        const auto weights = jarvis::model::Qwen3Weights::load(checkpoint, memory);
        CHECK(weights.tensor_count() == tensors.size());
        CHECK(weights.materialized_bytes() == total_size);
        CHECK(memory->used_bytes() == total_size);
        CHECK(weights.get("model.layers.1.mlp.down_proj.weight").shape() ==
              std::vector<std::size_t>({4, 6}));
    }
    CHECK(memory->used_bytes() == 0);
}

void test_tied_embeddings() {
    {
        TemporaryModelDirectory directory;
        write_config(directory.path(), true);
        const auto tensors = make_model_tensors(true, false);
        (void)write_safetensors(directory.path() / "model.safetensors", tensors);
        const auto checkpoint = jarvis::model::Qwen3Checkpoint::open(directory.path());
        CHECK(checkpoint.config().tie_word_embeddings);
        CHECK(!checkpoint.contains("lm_head.weight"));
        CHECK(checkpoint.tensors().size() == 24);
    }
    {
        TemporaryModelDirectory directory;
        write_config(directory.path(), true);
        const auto tensors = make_model_tensors(true, true, true);
        (void)write_safetensors(directory.path() / "model.safetensors", tensors);
        const auto checkpoint = jarvis::model::Qwen3Checkpoint::open(directory.path());
        CHECK(checkpoint.contains("lm_head.weight"));
    }
    {
        TemporaryModelDirectory directory;
        write_config(directory.path(), true);
        const auto tensors = make_model_tensors(true, true, false);
        (void)write_safetensors(directory.path() / "model.safetensors", tensors);
        expect_checkpoint_error(directory.path(), "does not exactly match");
    }
}

void test_materialized_weights_use_budgeted_owned_storage() {
    TemporaryModelDirectory directory;
    write_config(directory.path(), false);
    const auto tensors = make_model_tensors(false, true);
    const std::size_t expected_bytes = write_safetensors(
        directory.path() / "model.safetensors", tensors);
    const auto checkpoint = jarvis::model::Qwen3Checkpoint::open(directory.path());
    auto memory = std::make_shared<jarvis::memory::MemoryManager>(expected_bytes);

    {
        const auto weights = jarvis::model::Qwen3Weights::load(checkpoint, memory);
        CHECK(weights.config().hidden_size == 4);
        CHECK(weights.tensor_count() == tensors.size());
        CHECK(weights.materialized_bytes() == expected_bytes);
        CHECK(memory->used_bytes() == expected_bytes);
        CHECK(weights.contains("model.embed_tokens.weight"));
        CHECK(weights.contains("lm_head.weight"));
        CHECK(weights.get("model.layers.0.self_attn.q_proj.weight").shape() ==
              std::vector<std::size_t>({4, 4}));
        CHECK(weights.get("model.layers.0.self_attn.q_proj.weight").type() ==
              jarvis::tensor::DataType::F32);
        CHECK(reinterpret_cast<std::uintptr_t>(
                  weights.get("model.embed_tokens.weight").data()) %
                  jarvis::tensor::kTensorAlignment == 0);
        try {
            (void)weights.get("missing.weight");
            CHECK(false);
        } catch (const jarvis::model::Qwen3WeightsError& error) {
            CHECK(std::string(error.what()).find("do not contain tensor") !=
                  std::string::npos);
        }
    }
    CHECK(memory->used_bytes() == 0);

    auto constrained_memory = std::make_shared<jarvis::memory::MemoryManager>(
        expected_bytes - 1);
    try {
        (void)jarvis::model::Qwen3Weights::load(checkpoint, constrained_memory);
        CHECK(false);
    } catch (const jarvis::model::Qwen3WeightsError& error) {
        CHECK(std::string(error.what()).find("memory budget") != std::string::npos);
        CHECK(constrained_memory->used_bytes() == 0);
    }
}

void test_tied_weight_materialization_aliases_embedding() {
    TemporaryModelDirectory directory;
    write_config(directory.path(), true);
    const auto tensors = make_model_tensors(true, true, true);
    const std::size_t checkpoint_bytes = write_safetensors(
        directory.path() / "model.safetensors", tensors);
    const auto checkpoint = jarvis::model::Qwen3Checkpoint::open(directory.path());
    constexpr std::size_t tied_matrix_bytes = 5U * 4U * sizeof(float);
    const std::size_t unique_bytes = checkpoint_bytes - tied_matrix_bytes;
    auto memory = std::make_shared<jarvis::memory::MemoryManager>(unique_bytes);

    {
        const auto weights = jarvis::model::Qwen3Weights::load(checkpoint, memory);
        const auto& embedding = weights.get("model.embed_tokens.weight");
        const auto& head = weights.get("lm_head.weight");
        CHECK(weights.tensor_count() == tensors.size());
        CHECK(weights.materialized_bytes() == unique_bytes);
        CHECK(memory->used_bytes() == unique_bytes);
        CHECK(embedding.data() == head.data());
    }
    CHECK(memory->used_bytes() == 0);

    TemporaryModelDirectory no_stored_head_directory;
    write_config(no_stored_head_directory.path(), true);
    const auto tensors_without_head = make_model_tensors(true, false);
    const std::size_t bytes_without_head = write_safetensors(
        no_stored_head_directory.path() / "model.safetensors", tensors_without_head);
    const auto checkpoint_without_head = jarvis::model::Qwen3Checkpoint::open(
        no_stored_head_directory.path());
    auto no_head_memory = std::make_shared<jarvis::memory::MemoryManager>(
        bytes_without_head);
    {
        const auto weights = jarvis::model::Qwen3Weights::load(
            checkpoint_without_head, no_head_memory);
        CHECK(weights.tensor_count() == tensors_without_head.size() + 1);
        CHECK(weights.materialized_bytes() == bytes_without_head);
        CHECK(weights.get("model.embed_tokens.weight").data() ==
              weights.get("lm_head.weight").data());
    }
    CHECK(no_head_memory->used_bytes() == 0);
}

void test_required_names_and_shapes() {
    {
        TemporaryModelDirectory directory;
        write_config(directory.path(), false);
        auto tensors = make_model_tensors(false, true);
        for (auto& tensor : tensors) {
            if (tensor.name == "model.layers.0.self_attn.k_norm.weight") {
                tensor.name = "unexpected.extra.weight";
                break;
            }
        }
        (void)write_safetensors(directory.path() / "model.safetensors", tensors);
        expect_checkpoint_error(directory.path(),
                                "required Qwen3 tensor 'model.layers.0.self_attn.k_norm.weight' is missing");
    }
    {
        TemporaryModelDirectory directory;
        write_config(directory.path(), false);
        auto tensors = make_model_tensors(false, true);
        for (auto& tensor : tensors) {
            if (tensor.name == "model.layers.0.self_attn.q_proj.weight") {
                tensor.shape = {3, 4};
                tensor.bytes.resize(3U * 4U * sizeof(float));
                break;
            }
        }
        (void)write_safetensors(directory.path() / "model.safetensors", tensors);
        expect_checkpoint_error(directory.path(),
                                "shape [3, 4]; expected [4, 4]");
    }
    {
        TemporaryModelDirectory directory;
        write_config(directory.path(), false);
        auto tensors = make_model_tensors(false, true);
        tensors.push_back(FixtureTensor{
            "unexpected.extra.weight", {1U}, std::vector<std::byte>(4U, std::byte{0})});
        (void)write_safetensors(directory.path() / "model.safetensors", tensors);
        expect_checkpoint_error(directory.path(),
                                "supported Qwen3 structure allows at most 25");
    }
}

void test_index_failures_and_path_safety() {
    {
        TemporaryModelDirectory directory;
        write_config(directory.path(), false);
        const auto tensors = make_model_tensors(false, true);
        std::vector<std::pair<std::string, std::string>> weight_map;
        const std::size_t total_size = write_sharded_model(
            directory.path(), tensors, {"weights.safetensors"}, weight_map);
        weight_map.front().second = "../weights.safetensors";
        write_index(directory.path(), weight_map, total_size);
        expect_checkpoint_error(directory.path(), "must be a filename, not a path");
    }
    {
        TemporaryModelDirectory directory;
        write_config(directory.path(), false);
        const auto tensors = make_model_tensors(false, true);
        const std::vector<std::string> shard_names{
            "weights-a.safetensors", "weights-b.safetensors"};
        std::vector<std::pair<std::string, std::string>> weight_map;
        const std::size_t total_size = write_sharded_model(
            directory.path(), tensors, shard_names, weight_map);
        weight_map.front().second = shard_names[1];
        write_index(directory.path(), weight_map, total_size);
        expect_checkpoint_error(directory.path(), "but weight_map names 'weights-b.safetensors'");
    }
    {
        TemporaryModelDirectory directory;
        write_config(directory.path(), false);
        const auto tensors = make_model_tensors(false, true);
        std::vector<std::pair<std::string, std::string>> weight_map;
        const std::size_t total_size = write_sharded_model(
            directory.path(), tensors, {"weights.safetensors"}, weight_map);
        write_index(directory.path(), weight_map, total_size + 1);
        expect_checkpoint_error(directory.path(), "metadata.total_size does not match");
    }
    {
        TemporaryModelDirectory directory;
        write_config(directory.path(), false);
        const auto tensors = make_model_tensors(false, true);
        std::vector<std::pair<std::string, std::string>> weight_map;
        const std::size_t total_size = write_sharded_model(
            directory.path(), tensors, {"weights.safetensors"}, weight_map);
        weight_map.pop_back();
        write_index(directory.path(), weight_map, total_size);
        expect_checkpoint_error(directory.path(), "is absent from weight_map");
    }
    {
        TemporaryModelDirectory directory;
        write_config(directory.path(), false);
        const auto tensors = make_model_tensors(false, true);
        std::vector<std::pair<std::string, std::string>> weight_map;
        const std::size_t total_size = write_sharded_model(
            directory.path(), tensors, {"weights.safetensors"}, weight_map);
        weight_map.emplace_back("missing.tensor", "weights.safetensors");
        write_index(directory.path(), weight_map, total_size);
        expect_checkpoint_error(directory.path(), "is missing from its shard");
    }
    {
        TemporaryModelDirectory directory;
        write_config(directory.path(), false);
        const auto tensors = make_model_tensors(false, true);
        const std::vector<std::pair<std::string, std::string>> weight_map{
            {tensors.front().name, "missing.safetensors"}};
        write_index(directory.path(), weight_map, 0);
        expect_checkpoint_error(directory.path(), "cannot resolve Safetensors shard");
    }
}

void test_index_size_limit() {
    TemporaryModelDirectory directory;
    write_config(directory.path(), false);
    const auto tensors = make_model_tensors(false, true);
    std::vector<std::pair<std::string, std::string>> weight_map;
    const std::size_t total_size = write_sharded_model(
        directory.path(), tensors, {"weights.safetensors"}, weight_map);
    write_index(directory.path(), weight_map, total_size);
    jarvis::model::Qwen3CheckpointOptions options;
    options.max_index_bytes = 1;
    try {
        (void)jarvis::model::Qwen3Checkpoint::open(directory.path(), options);
        CHECK(false);
    } catch (const jarvis::model::Qwen3CheckpointError& error) {
        CHECK(std::string(error.what()).find("exceeds the configured size limit") !=
              std::string::npos);
    }
}

}  // namespace

int main() {
    test_single_file_checkpoint();
    test_sharded_checkpoint_and_index_validation();
    test_tied_embeddings();
    test_materialized_weights_use_budgeted_owned_storage();
    test_tied_weight_materialization_aliases_embedding();
    test_required_names_and_shapes();
    test_index_failures_and_path_safety();
    test_index_size_limit();
    if (failures != 0) {
        std::cerr << failures << " Qwen3 checkpoint test(s) failed\n";
        return 1;
    }
    std::cout << "All Qwen3 checkpoint tests passed.\n";
    return 0;
}
