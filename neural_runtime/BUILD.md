# Build and Test

## Requirements

- CMake 3.20 or newer.
- C++20 compiler (GCC, Clang, or MSVC) and a C compiler for the ABI smoke test.
- No external dependency is fetched or linked by this project.

## CMake build

From the repository root:

```sh
cmake -S neural_runtime -B neural_runtime/build -DCMAKE_BUILD_TYPE=Release
cmake --build neural_runtime/build --parallel
ctest --test-dir neural_runtime/build --output-on-failure
```

On Windows, generate with the desired Visual Studio 2022 x64 generator and build `Release`; the shared target produces `jarvis_native.dll`. On Linux the shared target produces `libjarvis_native.so`. Current kernels are scalar-only, so no AVX2 compiler switch is required or enabled.

## Verified in this sandbox

The sandbox has GCC/G++ 12.2 and Python 3.11. The system image did not include CMake, so CMake 4.5.1 was installed in a temporary validation environment (not added to the repository). The current source built in both CMake Release and Debug configurations; CTest reports **5/5 tests passed in each configuration**:

1. `jarvis_runtime_tests` — scalar tensor/runtime unit tests.
2. `jarvis_safetensors_tests` — synthetic Safetensors format and mapping tests.
3. `jarvis_qwen3_config_tests` — synthetic Qwen3 config parsing/validation.
4. `jarvis_qwen3_checkpoint_tests` — synthetic single/sharded checkpoint validation, tensor names/shapes, and corruption cases.
5. `jarvis_c_api_smoke` — C-only ABI lifecycle/status test.

The shared library and all five test programs also built with GCC/G++ AddressSanitizer and UndefinedBehaviorSanitizer and passed with `ASAN_OPTIONS=detect_leaks=1`. No Windows build, official model/tokenizer file, real-checkpoint integration, inference, or performance benchmark has been tested. The native suites use synthetic fixtures; they do not establish compatibility with an official Qwen3 revision.
