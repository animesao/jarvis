#include "jarvis/model/safetensors.h"
#include "jarvis/memory/memory_manager.h"

#include <atomic>
#include <bit>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace {

int failures = 0;
std::atomic<unsigned long long> fixture_counter{0};

#define CHECK(condition)                                                            \
    do {                                                                            \
        if (!(condition)) {                                                         \
            std::cerr << __FILE__ << ':' << __LINE__ << ": CHECK failed: "         \
                      << #condition << '\n';                                       \
            ++failures;                                                             \
        }                                                                           \
    } while (false)

class TemporaryFile final {
public:
    explicit TemporaryFile(std::filesystem::path path) : path_(std::move(path)) {}
    TemporaryFile(const TemporaryFile&) = delete;
    TemporaryFile& operator=(const TemporaryFile&) = delete;
    TemporaryFile(TemporaryFile&& other) noexcept : path_(std::move(other.path_)) {
        other.path_.clear();
    }
    TemporaryFile& operator=(TemporaryFile&&) = delete;
    ~TemporaryFile() {
        if (!path_.empty()) {
            std::error_code ignored;
            std::filesystem::remove(path_, ignored);
        }
    }
    [[nodiscard]] const std::filesystem::path& path() const noexcept { return path_; }

private:
    std::filesystem::path path_;
};

TemporaryFile write_fixture(const std::string& header,
                            const std::vector<std::byte>& data,
                            const std::uint64_t reported_header_size =
                                std::numeric_limits<std::uint64_t>::max()) {
    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    const auto id = fixture_counter.fetch_add(1, std::memory_order_relaxed);
    const auto path = std::filesystem::temp_directory_path() /
        ("jarvis_safetensors_" + std::to_string(stamp) + "_" +
         std::to_string(id) + ".safetensors");
    std::ofstream output(path, std::ios::binary | std::ios::trunc);
    if (!output) {
        throw std::runtime_error("could not create Safetensors test fixture");
    }
    const std::uint64_t prefix = reported_header_size ==
            std::numeric_limits<std::uint64_t>::max()
        ? static_cast<std::uint64_t>(header.size())
        : reported_header_size;
    for (unsigned int byte = 0; byte < 8; ++byte) {
        output.put(static_cast<char>((prefix >> (byte * 8U)) & 0xffU));
    }
    output.write(header.data(), static_cast<std::streamsize>(header.size()));
    if (!data.empty()) {
        output.write(reinterpret_cast<const char*>(data.data()),
                     static_cast<std::streamsize>(data.size()));
    }
    output.close();
    if (!output) {
        throw std::runtime_error("could not write Safetensors test fixture");
    }
    return TemporaryFile(path);
}

TemporaryFile write_truncated_prefix() {
    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    const auto id = fixture_counter.fetch_add(1, std::memory_order_relaxed);
    const auto path = std::filesystem::temp_directory_path() /
        ("jarvis_safetensors_truncated_" + std::to_string(stamp) + "_" +
         std::to_string(id) + ".safetensors");
    std::ofstream output(path, std::ios::binary | std::ios::trunc);
    const char bytes[] = {1, 2, 3, 4, 5};
    output.write(bytes, static_cast<std::streamsize>(sizeof(bytes)));
    output.close();
    return TemporaryFile(path);
}

void append_u32_le(std::vector<std::byte>& output, const std::uint32_t value) {
    for (unsigned int byte = 0; byte < 4; ++byte) {
        output.push_back(static_cast<std::byte>((value >> (byte * 8U)) & 0xffU));
    }
}

void append_f32_le(std::vector<std::byte>& output, const float value) {
    append_u32_le(output, std::bit_cast<std::uint32_t>(value));
}

void expect_invalid(const std::string& header,
                    const std::vector<std::byte>& data,
                    const std::string& expected_message) {
    TemporaryFile fixture = write_fixture(header, data);
    try {
        (void)jarvis::model::SafetensorsFile::open(fixture.path());
        std::cerr << "Expected invalid Safetensors file to be rejected: "
                  << expected_message << '\n';
        ++failures;
    } catch (const jarvis::model::SafetensorsError& error) {
        CHECK(std::string(error.what()).find(expected_message) != std::string::npos);
    } catch (const std::exception& error) {
        std::cerr << "Wrong exception from Safetensors reader: " << error.what() << '\n';
        ++failures;
    }
}

void test_valid_mapping_and_metadata() {
    std::vector<std::byte> data;
    append_f32_le(data, 1.0F);
    append_f32_le(data, -2.5F);
    append_f32_le(data, 3.25F);
    append_f32_le(data, 4.0F);
    data.push_back(static_cast<std::byte>(0xc0U)); // BF16 1.5
    data.push_back(static_cast<std::byte>(0x3fU));
    data.push_back(static_cast<std::byte>(0x20U)); // BF16 2.5
    data.push_back(static_cast<std::byte>(0x40U));

    const std::string header =
        R"({"layer.weight":{"dtype":"F32","shape":[2,2],"data_offsets":[0,16]},)"
        R"("norm.weight":{"dtype":"BF16","shape":[2],"data_offsets":[16,20]},)"
        R"("__metadata__":{"format":"jarvis-test","note":"ru: \u0414"}})";
    TemporaryFile fixture = write_fixture(header, data);

    jarvis::model::SafetensorsTensor retained = [&] {
        const auto file = jarvis::model::SafetensorsFile::open(fixture.path());
        CHECK(file.file_size_bytes() == 8 + header.size() + data.size());
        CHECK(file.data_section_size_bytes() == data.size());
        CHECK(file.contains("layer.weight"));
        CHECK(file.contains("norm.weight"));
        CHECK(!file.contains("missing.weight"));
        CHECK(file.tensors().size() == 2);
        CHECK(file.metadata().at("format") == "jarvis-test");
        CHECK(file.metadata().at("note") == "ru: \xD0\x94");

        const auto matrix = file.tensor("layer.weight");
        CHECK(matrix.info().dtype == jarvis::tensor::DataType::F32);
        CHECK(matrix.info().shape == std::vector<std::size_t>({2, 2}));
        CHECK(matrix.info().byte_size() == 16);
        CHECK(matrix.bytes().size() == 16);
        const std::uint32_t first_bits = 0x3f800000U;
        std::uint32_t actual_bits = 0;
        std::memcpy(&actual_bits, matrix.bytes().data(), sizeof(actual_bits));
        CHECK(actual_bits == first_bits);
        return file.tensor("norm.weight");
    }();

    // The returned tensor keeps the mapping alive independently of the reader.
    CHECK(retained.info().name == "norm.weight");
    CHECK(retained.info().dtype == jarvis::tensor::DataType::BF16);
    CHECK(retained.bytes().size() == 4);
    CHECK(std::to_integer<unsigned int>(retained.bytes()[0]) == 0xc0U);
    CHECK(std::to_integer<unsigned int>(retained.bytes()[1]) == 0x3fU);
}

void test_materialization_from_little_endian_payload() {
    std::vector<std::byte> data;
    append_f32_le(data, 1.0F);
    append_f32_le(data, -2.5F);
    data.push_back(static_cast<std::byte>(0xc0U)); // BF16 1.5
    data.push_back(static_cast<std::byte>(0x3fU));
    data.push_back(static_cast<std::byte>(0x20U)); // BF16 2.5
    data.push_back(static_cast<std::byte>(0x40U));
    const std::string header =
        R"({"matrix":{"dtype":"F32","shape":[2],"data_offsets":[0,8]},)"
        R"("scale":{"dtype":"BF16","shape":[2],"data_offsets":[8,12]}})";
    TemporaryFile fixture = write_fixture(header, data);
    auto memory = std::make_shared<jarvis::memory::MemoryManager>(20);

    {
        const auto load_tensor = [&](const std::string& name) {
            const auto file = jarvis::model::SafetensorsFile::open(fixture.path());
            return file.tensor(name).to_tensor(memory);
        };
        const auto matrix = load_tensor("matrix");
        const auto scale = load_tensor("scale");
        CHECK(matrix.type() == jarvis::tensor::DataType::F32);
        CHECK(matrix.shape() == std::vector<std::size_t>({2}));
        CHECK(matrix.is_contiguous());
        CHECK(reinterpret_cast<std::uintptr_t>(matrix.data()) %
                  jarvis::tensor::kTensorAlignment == 0);
        CHECK(matrix.get(0) == 1.0F);
        CHECK(matrix.get(1) == -2.5F);
        CHECK(scale.type() == jarvis::tensor::DataType::BF16);
        CHECK(scale.get(0) == 1.5F);
        CHECK(scale.get(1) == 2.5F);
        CHECK(memory->used_bytes() == 12);
    }
    CHECK(memory->used_bytes() == 0);

    auto limited_memory = std::make_shared<jarvis::memory::MemoryManager>(7);
    try {
        const auto file = jarvis::model::SafetensorsFile::open(fixture.path());
        (void)file.tensor("matrix").to_tensor(limited_memory);
        CHECK(false);
    } catch (const std::bad_alloc&) {
        CHECK(limited_memory->used_bytes() == 0);
    }
}

void test_zero_sized_tensor() {
    const std::string header =
        R"({"empty":{"dtype":"F32","shape":[0,4],"data_offsets":[0,0]}})";
    TemporaryFile fixture = write_fixture(header, {});
    const auto file = jarvis::model::SafetensorsFile::open(fixture.path());
    const auto empty = file.tensor("empty");
    CHECK(empty.info().shape == std::vector<std::size_t>({0, 4}));
    CHECK(empty.info().byte_size() == 0);
    CHECK(empty.bytes().empty());
}

void test_configured_limits() {
    const std::string header =
        R"({"w":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}})";
    TemporaryFile fixture = write_fixture(
        header, {std::byte{0}, std::byte{0}, std::byte{0}, std::byte{0}});

    jarvis::model::SafetensorsOptions header_limit;
    header_limit.max_header_bytes = 4;
    try {
        (void)jarvis::model::SafetensorsFile::open(fixture.path(), header_limit);
        CHECK(false);
    } catch (const jarvis::model::SafetensorsError& error) {
        CHECK(std::string(error.what()).find("configured size limit") != std::string::npos);
    }

    jarvis::model::SafetensorsOptions tensor_limit;
    tensor_limit.max_tensor_count = 0;
    try {
        (void)jarvis::model::SafetensorsFile::open(fixture.path(), tensor_limit);
        CHECK(false);
    } catch (const jarvis::model::SafetensorsError& error) {
        CHECK(std::string(error.what()).find("tensor count") != std::string::npos);
    }
}

void test_malformed_files() {
    {
        TemporaryFile fixture = write_truncated_prefix();
        try {
            (void)jarvis::model::SafetensorsFile::open(fixture.path());
            CHECK(false);
        } catch (const jarvis::model::SafetensorsError& error) {
            CHECK(std::string(error.what()).find("8-byte") != std::string::npos);
        }
    }

    {
        TemporaryFile fixture = write_fixture("{}", {}, 99);
        try {
            (void)jarvis::model::SafetensorsFile::open(fixture.path());
            CHECK(false);
        } catch (const jarvis::model::SafetensorsError& error) {
            CHECK(std::string(error.what()).find("extends beyond the file") != std::string::npos);
        }
    }

    expect_invalid("{", {}, "expected object key");
    expect_invalid(
        R"({"w":{"dtype":"F16","shape":[1],"data_offsets":[0,2]}})",
        {std::byte{0}, std::byte{0}}, "unsupported dtype");
    expect_invalid(
        R"({"w":{"dtype":"F32","shape":[2],"data_offsets":[0,4]}})",
        {std::byte{0}, std::byte{0}, std::byte{0}, std::byte{0}},
        "shape/dtype require 8");
    expect_invalid(
        R"({"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},)"
        R"("b":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}})",
        {std::byte{0}, std::byte{0}, std::byte{0}, std::byte{0}}, "overlapping");
    expect_invalid(
        R"({"a":{"dtype":"F32","shape":[1],"data_offsets":[1,5]}})",
        {std::byte{0}, std::byte{0}, std::byte{0}, std::byte{0}, std::byte{0}}, "gapped");
    expect_invalid(
        R"({"x":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},)"
        R"("x":{"dtype":"F32","shape":[1],"data_offsets":[4,8]}})",
        {std::byte{0}, std::byte{0}, std::byte{0}, std::byte{0},
         std::byte{0}, std::byte{0}, std::byte{0}, std::byte{0}},
        "duplicate JSON object key");
    expect_invalid(
        R"({"x":{"dtype":"F32","shape":[18446744073709551615,2],"data_offsets":[0,0]}})",
        {}, "shape overflows");
    expect_invalid(
        R"({"w":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}})",
        {std::byte{0}, std::byte{0}}, "data range exceeds the file");
    expect_invalid(
        R"({"w":{"dtype":"F32","shape":[1],"data_offsets":[0,18446744073709551615]}})",
        {}, "data range exceeds the file");
    expect_invalid(
        R"({"w":{"dtype":"F32","shape":[1],"data_offsets":[4,0]}})",
        {std::byte{0}, std::byte{0}, std::byte{0}, std::byte{0}},
        "reversed data offsets");
    expect_invalid(
        R"({"w":{"dtype":"F32","shape":[1],"data_offsets":[0]}})",
        {std::byte{0}, std::byte{0}, std::byte{0}, std::byte{0}},
        "data_offsets must contain exactly two values");
    expect_invalid(
        R"({"w":{"shape":[1],"data_offsets":[0,4]}})",
        {std::byte{0}, std::byte{0}, std::byte{0}, std::byte{0}},
        "missing dtype, shape, or data_offsets");
    expect_invalid(
        R"({"w":{"dtype":"F32","shape":[1],"data_offsets":[0,4],"name":"extra"}})",
        {std::byte{0}, std::byte{0}, std::byte{0}, std::byte{0}},
        "unexpected descriptor fields");
    expect_invalid(
        R"({"w":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}})",
        {std::byte{0}, std::byte{0}, std::byte{0}, std::byte{0},
         std::byte{0}, std::byte{0}, std::byte{0}, std::byte{0}},
        "unreferenced trailing bytes");
}

}  // namespace

int main() {
    test_valid_mapping_and_metadata();
    test_materialization_from_little_endian_payload();
    test_zero_sized_tensor();
    test_configured_limits();
    test_malformed_files();
    if (failures != 0) {
        std::cerr << failures << " Safetensors test(s) failed\n";
        return 1;
    }
    std::cout << "All Safetensors reader tests passed.\n";
    return 0;
}
