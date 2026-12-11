cmake_minimum_required(VERSION 3.20)
project(JarvisNativeRuntime VERSION 0.1.0 LANGUAGES C CXX)

option(JARVIS_BUILD_TESTS "Build native runtime unit and ABI smoke tests" ON)

add_library(jarvis_native SHARED
    src/api/c_api.cpp
    src/backend/cpu/cpu_features.cpp
    src/memory/memory_manager.cpp
    src/model/json_parser.cpp
    src/model/qwen3_checkpoint.cpp
    src/model/qwen3_config.cpp
    src/model/safetensors.cpp
    src/runtime/runtime.cpp
    src/tensor/ops.cpp
    src/tensor/tensor.cpp
)

add_library(Jarvis::Native ALIAS jarvis_native)

target_compile_features(jarvis_native PUBLIC cxx_std_20)
target_include_directories(jarvis_native
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
)
target_compile_definitions(jarvis_native PRIVATE JARVIS_NATIVE_BUILD)
set_target_properties(jarvis_native PROPERTIES
    CXX_EXTENSIONS OFF
    CXX_VISIBILITY_PRESET default
    VISIBILITY_INLINES_HIDDEN OFF
    VERSION ${PROJECT_VERSION}
    SOVERSION 0
)

if(MSVC)
    target_compile_options(jarvis_native PRIVATE /W4 /permissive- /EHsc)
else()
    target_compile_options(jarvis_native PRIVATE -Wall -Wextra -Wpedantic)
endif()

if(JARVIS_BUILD_TESTS)
    include(CTest)
    enable_testing()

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
endif()
