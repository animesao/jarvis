cmake_minimum_required(VERSION 3.20)
project(JarvisNativeRuntime VERSION 0.1.0 LANGUAGES C CXX)

option(JARVIS_BUILD_TESTS "Build native runtime unit and ABI smoke tests" ON)
option(JARVIS_BUILD_BENCHMARKS "Build optional native and synthetic runtime benchmark tools" OFF)
option(JARVIS_REQUIRE_QWEN3_TOKENIZER_ASSETS
    "Fail CMake configuration unless pinned Qwen3 tokenizer integration assets are present" OFF)
set(JARVIS_QWEN3_TOKENIZER_ASSET_DIR
    "${CMAKE_CURRENT_SOURCE_DIR}/../models/qwen3/tokenizer" CACHE PATH
    "Directory containing the pinned Qwen3 tokenizer assets")

if(JARVIS_REQUIRE_QWEN3_TOKENIZER_ASSETS AND NOT JARVIS_BUILD_TESTS)
    message(FATAL_ERROR "JARVIS_REQUIRE_QWEN3_TOKENIZER_ASSETS requires JARVIS_BUILD_TESTS=ON")
endif()
if(JARVIS_REQUIRE_QWEN3_TOKENIZER_ASSETS)
    foreach(asset tokenizer.json tokenizer_config.json vocab.json merges.txt)
        if(NOT EXISTS "${JARVIS_QWEN3_TOKENIZER_ASSET_DIR}/${asset}")
            message(FATAL_ERROR
                "Required pinned Qwen3 tokenizer asset is missing: ${JARVIS_QWEN3_TOKENIZER_ASSET_DIR}/${asset}")
        endif()
    endforeach()
endif()

add_library(jarvis_native SHARED
    src/api/c_api.cpp
    src/backend/cpu/avx2_kernels.cpp
    src/backend/cpu/cpu_features.cpp
    src/memory/memory_manager.cpp
    src/model/json_parser.cpp
    src/model/qwen3_checkpoint.cpp
    src/model/qwen3_config.cpp
    src/model/qwen3_model.cpp
    src/model/qwen3_weights.cpp
    src/model/qwen3_transformer.cpp
    src/model/safetensors.cpp
    src/runtime/runtime.cpp
    src/tensor/ops.cpp
    src/tensor/tensor.cpp
    src/tokenizer/bpe.cpp
    src/tokenizer/byte_encoder.cpp
    src/tokenizer/chat_template.cpp
    src/tokenizer/incremental_decoder.cpp
    src/tokenizer/pre_tokenizer.cpp
    src/tokenizer/qwen3_tokenizer.cpp
    src/tokenizer/sha256.cpp
    src/tokenizer/special_tokens.cpp
    src/tokenizer/tokenizer_config.cpp
    src/tokenizer/unicode.cpp
)

add_library(Jarvis::Native ALIAS jarvis_native)

target_compile_features(jarvis_native PUBLIC cxx_std_20)
target_include_directories(jarvis_native
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
)
target_compile_definitions(jarvis_native PRIVATE JARVIS_NATIVE_BUILD)
string(TOLOWER "${CMAKE_SYSTEM_PROCESSOR}" JARVIS_SYSTEM_PROCESSOR_LOWER)
if(JARVIS_SYSTEM_PROCESSOR_LOWER MATCHES "^(x86_64|amd64|x64|x86|i[3-6]86)$")
    target_compile_definitions(jarvis_native PRIVATE JARVIS_HAVE_AVX2_FMA_KERNELS=1)
    if(MSVC)
        set_source_files_properties(src/backend/cpu/avx2_kernels.cpp PROPERTIES
            COMPILE_DEFINITIONS JARVIS_AVX2_FMA_COMPILED=1
            COMPILE_OPTIONS /arch:AVX2
        )
    else()
        set_source_files_properties(src/backend/cpu/avx2_kernels.cpp PROPERTIES
            COMPILE_DEFINITIONS JARVIS_AVX2_FMA_COMPILED=1
            COMPILE_OPTIONS "-mavx2;-mfma"
        )
    endif()
endif()
set_target_properties(jarvis_native PROPERTIES
    CXX_EXTENSIONS OFF
    CXX_VISIBILITY_PRESET default
    VISIBILITY_INLINES_HIDDEN OFF
    VERSION ${PROJECT_VERSION}
    SOVERSION 0
)

# Keep the Windows DLL name consistent across MSVC and MinGW.
if(WIN32)
    set_target_properties(jarvis_native PROPERTIES PREFIX "")
endif()

if(MINGW AND CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    # Keep the DLL loadable by Python without adding the compiler bin folder
    # to the DLL search path (libstdc++, libgcc and, where used, winpthreads).
    target_link_options(jarvis_native PRIVATE -static -static-libgcc -static-libstdc++)
endif()

# Optional offline intake tool: opens config.json and validates the exact
# single-file snapshot with the native structural checkpoint loader. It never
# authenticates provenance, materializes weights, or runs inference.
add_executable(jarvis_qwen3_checkpoint_validate EXCLUDE_FROM_ALL
    tools/qwen3_checkpoint_validate.cpp)
target_link_libraries(jarvis_qwen3_checkpoint_validate PRIVATE Jarvis::Native)
target_compile_features(jarvis_qwen3_checkpoint_validate PRIVATE cxx_std_20)
set_target_properties(jarvis_qwen3_checkpoint_validate PROPERTIES CXX_EXTENSIONS OFF)

if(MSVC)
    target_compile_options(jarvis_native PRIVATE /W4 /permissive- /EHsc)
else()
    target_compile_options(jarvis_native PRIVATE -Wall -Wextra -Wpedantic)
endif()

if(JARVIS_BUILD_TESTS)
    include(CTest)
    enable_testing()
    find_package(Threads REQUIRED)

    add_executable(jarvis_runtime_tests tests/unit/runtime_tests.cpp)
    target_link_libraries(jarvis_runtime_tests PRIVATE Jarvis::Native)
    target_compile_features(jarvis_runtime_tests PRIVATE cxx_std_20)
    set_target_properties(jarvis_runtime_tests PROPERTIES CXX_EXTENSIONS OFF)
    add_test(NAME jarvis_runtime_tests COMMAND jarvis_runtime_tests)

    add_executable(jarvis_safetensors_tests tests/unit/safetensors_tests.cpp)
    target_link_libraries(jarvis_safetensors_tests PRIVATE Jarvis::Native)
    target_compile_features(jarvis_safetensors_tests PRIVATE cxx_std_20)
    set_target_properties(jarvis_safetensors_tests PROPERTIES CXX_EXTENSIONS OFF)
    add_test(NAME jarvis_safetensors_tests COMMAND jarvis_safetensors_tests)

    add_executable(jarvis_qwen3_config_tests tests/unit/qwen3_config_tests.cpp)
    target_link_libraries(jarvis_qwen3_config_tests PRIVATE Jarvis::Native)
    target_compile_features(jarvis_qwen3_config_tests PRIVATE cxx_std_20)
    set_target_properties(jarvis_qwen3_config_tests PROPERTIES CXX_EXTENSIONS OFF)
    add_test(NAME jarvis_qwen3_config_tests COMMAND jarvis_qwen3_config_tests)

    add_executable(jarvis_qwen3_checkpoint_tests tests/unit/qwen3_checkpoint_tests.cpp)
    target_link_libraries(jarvis_qwen3_checkpoint_tests PRIVATE Jarvis::Native)
    target_compile_features(jarvis_qwen3_checkpoint_tests PRIVATE cxx_std_20)
    set_target_properties(jarvis_qwen3_checkpoint_tests PROPERTIES CXX_EXTENSIONS OFF)
    add_test(NAME jarvis_qwen3_checkpoint_tests COMMAND jarvis_qwen3_checkpoint_tests)

    add_executable(jarvis_c_api_smoke tests/unit/c_api_smoke.c)
    target_link_libraries(jarvis_c_api_smoke PRIVATE Jarvis::Native)
    add_test(NAME jarvis_c_api_smoke COMMAND jarvis_c_api_smoke)

    add_executable(jarvis_stop_sequence_filter_tests
        tests/unit/stop_sequence_filter_tests.cpp)
    target_include_directories(jarvis_stop_sequence_filter_tests PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/src")
    target_compile_features(jarvis_stop_sequence_filter_tests PRIVATE cxx_std_20)
    set_target_properties(jarvis_stop_sequence_filter_tests PROPERTIES CXX_EXTENSIONS OFF)
    add_test(NAME jarvis_stop_sequence_filter_tests
        COMMAND jarvis_stop_sequence_filter_tests)

    add_executable(jarvis_c_api_model_tests tests/unit/c_api_model_tests.cpp)
    target_link_libraries(jarvis_c_api_model_tests PRIVATE Jarvis::Native Threads::Threads)
    target_compile_definitions(jarvis_c_api_model_tests PRIVATE
        JARVIS_QWEN3_TOKENIZER_ASSET_DIR="${JARVIS_QWEN3_TOKENIZER_ASSET_DIR}")
    target_compile_features(jarvis_c_api_model_tests PRIVATE cxx_std_20)
    set_target_properties(jarvis_c_api_model_tests PROPERTIES CXX_EXTENSIONS OFF)
    add_test(NAME jarvis_c_api_model_tests COMMAND jarvis_c_api_model_tests)

    find_package(Python3 COMPONENTS Interpreter QUIET)
    if(Python3_Interpreter_FOUND)
        add_test(NAME jarvis_python_bridge_tests
            COMMAND ${CMAKE_COMMAND} -E env
                "JARVIS_NATIVE_LIBRARY=$<TARGET_FILE:jarvis_native>"
                "JARVIS_QWEN3_TOKENIZER_ASSET_DIR=${JARVIS_QWEN3_TOKENIZER_ASSET_DIR}"
                "PYTHONPATH=${CMAKE_CURRENT_SOURCE_DIR}/.."
                ${Python3_EXECUTABLE} -m unittest discover
                -s ${CMAKE_CURRENT_SOURCE_DIR}/tests/python -p test_*.py)
        add_test(NAME jarvis_qwen3_checkpoint_intake_tests
            COMMAND ${CMAKE_COMMAND} -E env
                "PYTHONPATH=${CMAKE_CURRENT_SOURCE_DIR}/.."
                ${Python3_EXECUTABLE} -m unittest discover
                -s ${CMAKE_CURRENT_SOURCE_DIR}/../tests
                -p test_qwen3_checkpoint_intake.py)
    endif()

    add_executable(jarvis_tokenizer_tests tests/unit/tokenizer_tests.cpp)
    target_link_libraries(jarvis_tokenizer_tests PRIVATE Jarvis::Native)
    target_compile_features(jarvis_tokenizer_tests PRIVATE cxx_std_20)
    set_target_properties(jarvis_tokenizer_tests PROPERTIES CXX_EXTENSIONS OFF)
    add_test(NAME jarvis_tokenizer_tests COMMAND jarvis_tokenizer_tests)

    add_executable(jarvis_transformer_ops_tests
        tests/unit/qwen3_transformer_ops_tests.cpp)
    target_link_libraries(jarvis_transformer_ops_tests PRIVATE Jarvis::Native)
    target_compile_features(jarvis_transformer_ops_tests PRIVATE cxx_std_20)
    set_target_properties(jarvis_transformer_ops_tests PROPERTIES CXX_EXTENSIONS OFF)
    add_test(NAME jarvis_transformer_ops_tests COMMAND jarvis_transformer_ops_tests)

    # These fixture tests call the private JSON parser directly. Link its
    # implementation into each test instead of relying on shared-library
    # symbol visibility (the C++ internals are not exported from Windows DLLs).
    add_executable(jarvis_qwen3_transformer_reference_tests
        tests/unit/qwen3_transformer_reference_tests.cpp
        src/model/json_parser.cpp)
    target_link_libraries(jarvis_qwen3_transformer_reference_tests PRIVATE Jarvis::Native)
    target_include_directories(jarvis_qwen3_transformer_reference_tests PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/src")
    target_compile_features(jarvis_qwen3_transformer_reference_tests PRIVATE cxx_std_20)
    target_compile_definitions(jarvis_qwen3_transformer_reference_tests PRIVATE
        JARVIS_QWEN3_TRANSFORMER_GOLDEN_FILE="${CMAKE_CURRENT_SOURCE_DIR}/tests/golden/qwen3_transformer_reference.json")
    set_target_properties(jarvis_qwen3_transformer_reference_tests PROPERTIES
        CXX_EXTENSIONS OFF)
    add_test(NAME jarvis_qwen3_transformer_reference_tests
        COMMAND jarvis_qwen3_transformer_reference_tests)

    add_executable(jarvis_qwen3_transformer_api_tests
        tests/unit/qwen3_transformer_api_tests.cpp)
    target_link_libraries(jarvis_qwen3_transformer_api_tests PRIVATE Jarvis::Native)
    target_compile_features(jarvis_qwen3_transformer_api_tests PRIVATE cxx_std_20)
    set_target_properties(jarvis_qwen3_transformer_api_tests PROPERTIES CXX_EXTENSIONS OFF)
    add_test(NAME jarvis_qwen3_transformer_api_tests
        COMMAND jarvis_qwen3_transformer_api_tests)

    add_executable(jarvis_qwen3_decoder_layer_tests
        tests/unit/qwen3_decoder_layer_tests.cpp
        src/model/json_parser.cpp)
    target_link_libraries(jarvis_qwen3_decoder_layer_tests PRIVATE Jarvis::Native)
    target_include_directories(jarvis_qwen3_decoder_layer_tests PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/src")
    target_compile_features(jarvis_qwen3_decoder_layer_tests PRIVATE cxx_std_20)
    target_compile_definitions(jarvis_qwen3_decoder_layer_tests PRIVATE
        JARVIS_QWEN3_TRANSFORMER_GOLDEN_FILE="${CMAKE_CURRENT_SOURCE_DIR}/tests/golden/qwen3_transformer_reference.json")
    set_target_properties(jarvis_qwen3_decoder_layer_tests PROPERTIES
        CXX_EXTENSIONS OFF)
    add_test(NAME jarvis_qwen3_decoder_layer_tests
        COMMAND jarvis_qwen3_decoder_layer_tests)

    # The NumPy golden reader uses private parser symbols not exported by the shared library.
    add_executable(jarvis_qwen3_model_tests
        tests/unit/qwen3_model_tests.cpp
        src/model/json_parser.cpp)
    target_link_libraries(jarvis_qwen3_model_tests PRIVATE Jarvis::Native)
    target_include_directories(jarvis_qwen3_model_tests PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/src")
    target_compile_features(jarvis_qwen3_model_tests PRIVATE cxx_std_20)
    target_compile_definitions(jarvis_qwen3_model_tests PRIVATE
        JARVIS_QWEN3_MODEL_NUMPY_GOLDEN_FILE="${CMAKE_CURRENT_SOURCE_DIR}/tests/golden/qwen3_full_model_numpy_reference.json")
    set_target_properties(jarvis_qwen3_model_tests PROPERTIES CXX_EXTENSIONS OFF)
    add_test(NAME jarvis_qwen3_model_tests COMMAND jarvis_qwen3_model_tests)

    add_executable(jarvis_qwen3_tokenizer_integration_tests
        tests/integration/qwen3_tokenizer_integration_tests.cpp
        src/model/json_parser.cpp)
    target_link_libraries(jarvis_qwen3_tokenizer_integration_tests PRIVATE Jarvis::Native)
    target_include_directories(jarvis_qwen3_tokenizer_integration_tests PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/src")
    target_compile_features(jarvis_qwen3_tokenizer_integration_tests PRIVATE cxx_std_20)
    target_compile_definitions(jarvis_qwen3_tokenizer_integration_tests PRIVATE
        JARVIS_QWEN3_TOKENIZER_ASSET_DIR="${JARVIS_QWEN3_TOKENIZER_ASSET_DIR}"
        JARVIS_QWEN3_TOKENIZER_GOLDEN_FILE="${CMAKE_CURRENT_SOURCE_DIR}/tests/golden/qwen3_0.6b_reference.json")
    set_target_properties(jarvis_qwen3_tokenizer_integration_tests PROPERTIES
        CXX_EXTENSIONS OFF)
    add_test(NAME jarvis_qwen3_tokenizer_integration_tests
        COMMAND jarvis_qwen3_tokenizer_integration_tests)
    set_tests_properties(jarvis_qwen3_tokenizer_integration_tests PROPERTIES
        SKIP_RETURN_CODE 77)
endif()

if(JARVIS_BUILD_BENCHMARKS)
    find_package(Python3 COMPONENTS Interpreter QUIET)
    if(Python3_Interpreter_FOUND)
        add_custom_target(jarvis_qwen3_runtime_benchmark
            COMMAND ${Python3_EXECUTABLE}
                "${CMAKE_CURRENT_SOURCE_DIR}/benchmarks/qwen3_runtime_benchmark.py"
                --library "$<TARGET_FILE:jarvis_native>"
            DEPENDS jarvis_native
            WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/.."
            USES_TERMINAL
            VERBATIM
        )
    endif()

    add_executable(jarvis_matrix_benchmark benchmarks/matrix_benchmark.cpp)
    target_link_libraries(jarvis_matrix_benchmark PRIVATE Jarvis::Native)
    target_compile_features(jarvis_matrix_benchmark PRIVATE cxx_std_20)
    set_target_properties(jarvis_matrix_benchmark PROPERTIES CXX_EXTENSIONS OFF)

    add_executable(jarvis_qwen3_tokenizer_benchmark
        benchmarks/qwen3_tokenizer_benchmark.cpp)
    target_link_libraries(jarvis_qwen3_tokenizer_benchmark PRIVATE Jarvis::Native)
    target_compile_features(jarvis_qwen3_tokenizer_benchmark PRIVATE cxx_std_20)
    target_compile_definitions(jarvis_qwen3_tokenizer_benchmark PRIVATE
        JARVIS_QWEN3_TOKENIZER_ASSET_DIR="${JARVIS_QWEN3_TOKENIZER_ASSET_DIR}"
        JARVIS_BENCHMARK_BUILD_TYPE="$<CONFIG>")
    set_target_properties(jarvis_qwen3_tokenizer_benchmark PROPERTIES CXX_EXTENSIONS OFF)

    add_executable(jarvis_qwen3_memory_benchmark
        benchmarks/qwen3_memory_benchmark.cpp)
    target_link_libraries(jarvis_qwen3_memory_benchmark PRIVATE Jarvis::Native)
    target_include_directories(jarvis_qwen3_memory_benchmark PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/src/model")
    target_compile_features(jarvis_qwen3_memory_benchmark PRIVATE cxx_std_20)
    target_compile_definitions(jarvis_qwen3_memory_benchmark PRIVATE
        JARVIS_BENCHMARK_BUILD_TYPE="$<CONFIG>"
        JARVIS_BENCHMARK_COMPILER_ID="${CMAKE_CXX_COMPILER_ID}"
        JARVIS_BENCHMARK_COMPILER_VERSION="${CMAKE_CXX_COMPILER_VERSION}")
    set_target_properties(jarvis_qwen3_memory_benchmark PROPERTIES CXX_EXTENSIONS OFF)
endif()
