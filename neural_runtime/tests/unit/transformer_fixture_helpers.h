#pragma once

#include "jarvis/tensor/tensor.h"

#include "model/json_parser.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

namespace jarvis_test {

using JsonValue = jarvis::model::detail::JsonValue;
using JsonObject = JsonValue::Object;
using JsonArray = JsonValue::Array;

inline std::string read_bounded_text(const std::filesystem::path& path,
                                     const std::size_t maximum_bytes = 2U * 1024U * 1024U) {
    std::error_code error;
    const std::uintmax_t size = std::filesystem::file_size(path, error);
    if (error || size == 0U || size > maximum_bytes ||
        size > static_cast<std::uintmax_t>(std::numeric_limits<std::streamsize>::max())) {
        throw std::runtime_error("fixture is missing, empty, or exceeds its size bound");
    }
    std::ifstream input(path, std::ios::binary);
    if (!input) {
        throw std::runtime_error("could not open fixture file");
    }
    std::string text(static_cast<std::size_t>(size), '\0');
    input.read(text.data(), static_cast<std::streamsize>(text.size()));
    if (!input || input.gcount() != static_cast<std::streamsize>(text.size())) {
        throw std::runtime_error("short read from fixture file");
    }
    return text;
}

inline const JsonObject& object(const JsonValue& value, const char* context) {
    return jarvis::model::detail::as_object(value, context);
}

inline const JsonArray& array(const JsonValue& value, const char* context) {
    return jarvis::model::detail::as_array(value, context);
}

inline const JsonValue& member(const JsonObject& value, const char* name) {
    const auto found = value.find(name);
    if (found == value.end()) {
        throw std::runtime_error(std::string("golden fixture misses field '") + name + "'");
    }
    return found->second;
}

inline double number(const JsonValue& value, const char* context) {
    return jarvis::model::detail::as_number(value, context);
}

inline std::vector<std::size_t> sizes(const JsonValue& value, const char* context) {
    const JsonArray& values = array(value, context);
    std::vector<std::size_t> result;
    result.reserve(values.size());
    for (const JsonValue& item : values) {
        const std::uint64_t raw = jarvis::model::detail::as_u64(item, context);
        if (raw > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())) {
            throw std::runtime_error(std::string(context) + " value does not fit size_t");
        }
        result.push_back(static_cast<std::size_t>(raw));
    }
    return result;
}

inline std::vector<std::uint8_t> bytes(const JsonValue& value, const char* context) {
    const std::vector<std::size_t> raw = sizes(value, context);
    std::vector<std::uint8_t> result;
    result.reserve(raw.size());
    for (const std::size_t item : raw) {
        if (item > 255U) {
            throw std::runtime_error(std::string(context) + " value exceeds uint8");
        }
        result.push_back(static_cast<std::uint8_t>(item));
    }
    return result;
}

inline std::vector<float> floats(const JsonValue& value, const char* context) {
    const JsonArray& values = array(value, context);
    std::vector<float> result;
    result.reserve(values.size());
    for (const JsonValue& item : values) {
        const double raw = number(item, context);
        if (!std::isfinite(raw) || raw > static_cast<double>(std::numeric_limits<float>::max()) ||
            raw < -static_cast<double>(std::numeric_limits<float>::max())) {
            throw std::runtime_error(std::string(context) + " contains an invalid float32 value");
        }
        result.push_back(static_cast<float>(raw));
    }
    return result;
}

inline jarvis::tensor::Tensor tensor(
    const JsonValue& value,
    const jarvis::tensor::DataType type = jarvis::tensor::DataType::F32,
    std::shared_ptr<jarvis::memory::MemoryManager> memory = {}) {
    const JsonObject& spec = object(value, "golden tensor");
    const std::vector<std::size_t> shape = sizes(member(spec, "shape"), "tensor shape");
    const std::vector<float> values = floats(member(spec, "values"), "tensor values");
    jarvis::tensor::Tensor result = jarvis::tensor::Tensor::allocate(
        shape, type, std::move(memory));
    if (result.element_count() != values.size()) {
        throw std::runtime_error("golden tensor shape does not match its value count");
    }
    for (std::size_t index = 0; index < values.size(); ++index) {
        result.set(index, values[index]);
    }
    return result;
}

inline void check_close(const float actual,
                        const float expected,
                        const double absolute_tolerance = 2e-5,
                        const double relative_tolerance = 2e-5) {
    if (!std::isfinite(actual) || !std::isfinite(expected) ||
        std::abs(static_cast<double>(actual) - static_cast<double>(expected)) >
            absolute_tolerance + relative_tolerance * std::abs(static_cast<double>(expected))) {
        throw std::runtime_error("float32 values exceed the documented numerical tolerance");
    }
}

inline void check_tensor(const jarvis::tensor::Tensor& actual,
                         const JsonValue& expected_spec,
                         const double absolute_tolerance = 2e-5,
                         const double relative_tolerance = 2e-5) {
    const jarvis::tensor::Tensor expected = tensor(expected_spec);
    if (actual.shape() != expected.shape() || actual.type() != jarvis::tensor::DataType::F32) {
        throw std::runtime_error("tensor shape/dtype differs from the golden fixture");
    }
    for (std::size_t index = 0; index < actual.element_count(); ++index) {
        check_close(actual.get(index), expected.get(index),
                    absolute_tolerance, relative_tolerance);
    }
}

inline JsonValue parse_fixture(const std::filesystem::path& path,
                               std::string& storage) {
    storage = read_bounded_text(path);
    return jarvis::model::detail::JsonParser(storage).parse();
}

}  // namespace jarvis_test
