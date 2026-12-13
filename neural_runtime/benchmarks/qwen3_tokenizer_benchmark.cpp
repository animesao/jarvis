#include "jarvis/tokenizer/qwen3_tokenizer.h"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#ifndef JARVIS_QWEN3_TOKENIZER_ASSET_DIR
#error "JARVIS_QWEN3_TOKENIZER_ASSET_DIR must point to the pinned tokenizer assets"
#endif
#ifndef JARVIS_BENCHMARK_BUILD_TYPE
#define JARVIS_BENCHMARK_BUILD_TYPE "unspecified"
#endif

namespace {

using Clock = std::chrono::steady_clock;

struct Arguments final {
    std::filesystem::path asset_directory{JARVIS_QWEN3_TOKENIZER_ASSET_DIR};
    std::size_t warmup{25U};
    std::size_t iterations{100U};
    std::size_t rounds{7U};
};

std::size_t parse_count(const std::string_view text, const char* option) {
    std::size_t value = 0;
    const auto result = std::from_chars(text.data(), text.data() + text.size(), value);
    if (result.ec != std::errc{} || result.ptr != text.data() + text.size() || value == 0U) {
        throw std::invalid_argument(std::string(option) + " requires a positive integer");
    }
    return value;
}

Arguments parse_arguments(const int argc, char** argv) {
    Arguments result;
    for (int index = 1; index < argc; ++index) {
        const std::string_view option(argv[index]);
        if (option == "--asset-dir" || option == "--warmup" ||
            option == "--iterations" || option == "--rounds") {
            if (index + 1 >= argc) {
                throw std::invalid_argument(std::string(option) + " requires a value");
            }
            const std::string_view value(argv[++index]);
            if (option == "--asset-dir") {
                result.asset_directory = std::filesystem::path(value);
            } else if (option == "--warmup") {
                result.warmup = parse_count(value, "--warmup");
            } else if (option == "--iterations") {
                result.iterations = parse_count(value, "--iterations");
            } else {
                result.rounds = parse_count(value, "--rounds");
            }
        } else if (option == "--help" || option == "-h") {
            std::cout << "Usage: jarvis_qwen3_tokenizer_benchmark [--asset-dir PATH] "
                         "[--warmup N] [--iterations N] [--rounds N]\n";
            std::exit(0);
        } else {
            throw std::invalid_argument("unknown option " + std::string(option));
        }
    }
    return result;
}

const std::vector<std::string>& corpus() {
    static const std::vector<std::string> values{
        "Please summarize the following report in three concise bullet points.",
        "Привет! Составь краткий план поездки по Челябинску на выходные.",
        "The café was quiet; the weather changed from 12°C to 18°C overnight.",
        "你好，世界。 مرحبا بالعالم! Καλημέρα — 🧪🛰️",
        "  tabs\tspaces   and line breaks\r\nremain part of the input.  ",
        "<|im_start|>assistant\n<think>Check the source.</think>\n\n"
        "<tool_call>{\"name\": \"lookup\", \"arguments\": {}}<|im_end|>",
    };
    return values;
}

template <typename Function>
double median_milliseconds(const std::size_t rounds, Function&& function) {
    std::vector<double> samples;
    samples.reserve(rounds);
    for (std::size_t round = 0; round < rounds; ++round) {
        const auto begin = Clock::now();
        function();
        const auto end = Clock::now();
        samples.push_back(std::chrono::duration<double, std::milli>(end - begin).count());
    }
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2U];
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const Arguments arguments = parse_arguments(argc, argv);
        const auto load_begin = Clock::now();
        const jarvis::tokenizer::Qwen3Tokenizer tokenizer =
            jarvis::tokenizer::Qwen3Tokenizer::load(arguments.asset_directory);
        const double load_ms = std::chrono::duration<double, std::milli>(
            Clock::now() - load_begin).count();

        std::size_t bytes_per_pass = 0;
        for (const std::string& item : corpus()) {
            bytes_per_pass += item.size();
        }
        std::vector<std::vector<std::uint32_t>> encoded_corpus;
        encoded_corpus.reserve(corpus().size());
        for (const std::string& item : corpus()) {
            encoded_corpus.push_back(tokenizer.encode(item));
        }
        const std::size_t tokens_per_pass = std::accumulate(
            encoded_corpus.begin(), encoded_corpus.end(), std::size_t{0},
            [](const std::size_t total, const auto& ids) { return total + ids.size(); });

        std::uint64_t sink = 0;
        const auto encode_pass = [&]() {
            for (const std::string& item : corpus()) {
                const auto ids = tokenizer.encode(item);
                sink += ids.size();
                if (!ids.empty()) {
                    sink += ids.back();
                }
            }
        };
        const auto decode_pass = [&]() {
            for (const auto& ids : encoded_corpus) {
                const std::string text = tokenizer.decode(ids);
                sink += text.size();
            }
        };
        for (std::size_t iteration = 0; iteration < arguments.warmup; ++iteration) {
            encode_pass();
            decode_pass();
        }

        const double encode_ms = median_milliseconds(arguments.rounds, [&]() {
            for (std::size_t iteration = 0; iteration < arguments.iterations; ++iteration) {
                encode_pass();
            }
        });
        const double decode_ms = median_milliseconds(arguments.rounds, [&]() {
            for (std::size_t iteration = 0; iteration < arguments.iterations; ++iteration) {
                decode_pass();
            }
        });
        const double measured_input_bytes = static_cast<double>(bytes_per_pass) *
                                            static_cast<double>(arguments.iterations);
        const double measured_tokens = static_cast<double>(tokens_per_pass) *
                                       static_cast<double>(arguments.iterations);
        const double encode_seconds = encode_ms / 1000.0;
        const double decode_seconds = decode_ms / 1000.0;

        std::cout << "Qwen3 tokenizer benchmark (native C++20; no inference)\n"
                  << "revision: " << tokenizer.pinned_revision() << '\n'
                  << "build type: " << JARVIS_BENCHMARK_BUILD_TYPE << '\n'
                  << "assets: " << arguments.asset_directory << '\n'
                  << "load/validate/BPE-build: " << load_ms << " ms\n"
                  << "corpus: " << corpus().size() << " fixed UTF-8 samples, "
                  << bytes_per_pass << " input bytes and " << tokens_per_pass
                  << " output tokens per pass\n"
                  << "warmup: " << arguments.warmup << " passes; measured: "
                  << arguments.iterations << " passes x " << arguments.rounds
                  << " rounds; statistic: median\n"
                  << "encode: " << encode_ms << " ms median, "
                  << (measured_input_bytes / encode_seconds / (1024.0 * 1024.0))
                  << " MiB/s, " << (measured_tokens / encode_seconds) << " tokens/s\n"
                  << "decode: " << decode_ms << " ms median\n"
                  << "anti-optimization sink: " << sink << '\n'
                  << "No cross-implementation speed advantage is inferred from this run.\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Tokenizer benchmark failed: " << error.what() << '\n';
        return 1;
    }
}
