#include "jarvis/model/qwen3_checkpoint.h"

#include <filesystem>
#include <iostream>
#include <set>
#include <stdexcept>
#include <string>
#include <system_error>

namespace {

void validate_official_snapshot_layout(const std::filesystem::path& directory) {
    std::error_code error_code;
    if (!std::filesystem::is_directory(directory, error_code) || error_code) {
        throw std::runtime_error("checkpoint path is not a readable directory");
    }

    const std::set<std::string> expected{"config.json", "model.safetensors"};
    std::set<std::string> actual;
    for (std::filesystem::directory_iterator iterator(directory, error_code), end;
         !error_code && iterator != end; iterator.increment(error_code)) {
        const std::filesystem::directory_entry& entry = *iterator;
        const std::string name = entry.path().filename().string();
        const std::filesystem::file_status status = entry.symlink_status(error_code);
        if (error_code) {
            break;
        }
        if (!std::filesystem::is_regular_file(status)) {
            throw std::runtime_error("checkpoint entries must be regular files (no symlinks): '" +
                                     name + "'");
        }
        actual.insert(name);
    }
    if (error_code) {
        throw std::runtime_error("cannot enumerate checkpoint directory: " +
                                 error_code.message());
    }
    if (actual != expected) {
        throw std::runtime_error(
            "expected exactly config.json and model.safetensors; indexes, shards, and extra "
            "files are not part of the pinned single-file intake layout");
    }
}

}  // namespace

int main(const int argc, char** argv) {
    if (argc != 2) {
        std::cerr << "Usage: jarvis_qwen3_checkpoint_validate <checkpoint-directory>\n";
        return 2;
    }

    try {
        const std::filesystem::path directory = std::filesystem::u8path(argv[1]);
        validate_official_snapshot_layout(directory);
        const jarvis::model::Qwen3Checkpoint checkpoint =
            jarvis::model::Qwen3Checkpoint::open(directory);
        if (checkpoint.shard_paths().size() != 1U ||
            checkpoint.shard_paths().front().filename().string() != "model.safetensors") {
            throw std::runtime_error(
                "native loader did not resolve the expected single model.safetensors file");
        }

        const jarvis::model::Qwen3Config& config = checkpoint.config();
        std::cout << "native_loader_compatibility_validated=true\n"
                  << "model_type=" << config.model_type << '\n'
                  << "hidden_size=" << config.hidden_size << '\n'
                  << "intermediate_size=" << config.intermediate_size << '\n'
                  << "num_hidden_layers=" << config.num_hidden_layers << '\n'
                  << "num_attention_heads=" << config.num_attention_heads << '\n'
                  << "num_key_value_heads=" << config.num_key_value_heads << '\n'
                  << "head_dim=" << config.head_dim << '\n'
                  << "vocab_size=" << config.vocab_size << '\n'
                  << "safetensors_files=" << checkpoint.shard_paths().size() << '\n'
                  << "tensor_count=" << checkpoint.tensors().size() << '\n'
                  << "weight_payload_bytes=" << checkpoint.total_size_bytes() << '\n'
                  << "official_qwen3_0_6b_checkpoint_validated=false\n"
                  << "inference_performed=false\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Qwen3 native checkpoint validation failed: " << error.what() << '\n';
        return 1;
    }
}
