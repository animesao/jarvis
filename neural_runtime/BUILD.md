# Build and Test

## Requirements

- CMake 3.20 or newer.
- C++20 compiler (GCC, Clang, or MSVC) and C compiler for the C ABI smoke test.
- No third-party library is fetched or linked by the C++ runtime/build. The tokenizer asset downloader and optional golden generator are Python development tools, not runtime dependencies.

## Download the pinned tokenizer assets

The official Qwen3 tokenizer files are not committed. They are stored in the ignored directory `models/qwen3/tokenizer/` and pinned to `Qwen/Qwen3-0.6B@c1899de289a04d12100db370d81485cdf75e47ca`.

```sh
python3 tools/download_qwen3_tokenizer.py
python3 tools/download_qwen3_tokenizer.py --verify-only
```

The script downloads only the fixed revision, checks each exact byte size and SHA-256, writes temporary `.part` files, then atomically installs verified assets. `--verify-only` is offline. A different revision is refused.

## CMake build and tests

From the repository root:

```sh
cmake -S neural_runtime -B neural_runtime/build \
  -DCMAKE_BUILD_TYPE=Release \
  -DJARVIS_REQUIRE_QWEN3_TOKENIZER_ASSETS=ON
cmake --build neural_runtime/build --parallel
ctest --test-dir neural_runtime/build --output-on-failure
```

`JARVIS_QWEN3_TOKENIZER_ASSET_DIR` defaults to `models/qwen3/tokenizer` and can be set to another verified local directory. `JARVIS_REQUIRE_QWEN3_TOKENIZER_ASSETS=ON` makes CMake configuration fail if any of the four files is absent (and requires tests to be enabled). With the option off, the official-asset integration test returns CTest *Skipped* when files are unavailable; tokenizer unit tests and all five original suites still run. The checked-in golden fixture is used directly by C++ tests; Python reference packages are not needed to build or run them.

On Windows, use the desired Visual Studio 2022 x64 generator and build `Release`; the shared target produces `jarvis_native.dll`. On Linux the shared target produces `libjarvis_native.so`. CMake applies AVX2/FMA flags only to `src/backend/cpu/avx2_kernels.cpp` on x86; other translation units remain baseline-compatible, and runtime dispatch checks CPU plus OS YMM support.

## Native test suites

The five original CTest suite names are preserved. Stage F adds two suites and Stage G adds four more, for **11 total CTest suites**:

1. `jarvis_runtime_tests` — tensor/runtime tests and AVX2/FMA dispatch parity.
2. `jarvis_safetensors_tests` — synthetic Safetensors parsing, F32/BF16 materialization, alignment, and memory-budget tests.
3. `jarvis_qwen3_config_tests` — synthetic Qwen3 config parsing/validation.
4. `jarvis_qwen3_checkpoint_tests` — synthetic single/sharded checkpoint validation, weight materialization, tied-weight aliasing, shapes, and corruption cases.
5. `jarvis_c_api_smoke` — C-only ABI lifecycle/status test.
6. `jarvis_tokenizer_tests` — Unicode/NFC, byte mapping, Qwen3 Split pre-tokenizer, ranked BPE, added-token metadata/flags, and typed config failures.
7. `jarvis_qwen3_tokenizer_integration_tests` — exact-pinned asset hashes/structure, ID and decode vectors, malformed-byte replacement, special-token handling, and full chat prompt bytes against independent reference fixtures.
8. `jarvis_transformer_ops_tests` — embedding lookup, rank-N linear, residuals, and contiguous copies, including strided views and scalar/dispatch parity.
9. `jarvis_qwen3_transformer_reference_tests` — operation-by-operation comparison against the checked-in pinned Transformers numerical fixture.
10. `jarvis_qwen3_transformer_api_tests` — RoPE/GQA F32/BF16 paths, non-contiguous views, positions/padding, stable-softmax edge behavior, and malformed-input rejection.
11. `jarvis_qwen3_decoder_layer_tests` — synthetic actual-name Safetensors checkpoint, complete F32/BF16-weight one-layer output, tied aliasing, shared-manager accounting, and exhausted-budget failure.

All Transformer numerical tests use the checked-in JSON fixture; they do not require Python/PyTorch/Transformers at test time. The fixture provenance, source hashes, and tolerances are documented in [`NUMERICAL_VALIDATION.md`](NUMERICAL_VALIDATION.md).

## Optional benchmarks

Both benchmarks are disabled by default. `jarvis_matrix_benchmark` uses synthetic tensor shapes only. `jarvis_qwen3_tokenizer_benchmark` loads the real pinned tokenizer assets and measures a fixed UTF-8 sample corpus; it is not a model-inference benchmark and this project makes no cross-implementation tokenizer speedup claim.

```sh
cmake -S neural_runtime -B neural_runtime/build/bench \
  -DCMAKE_BUILD_TYPE=Release \
  -DJARVIS_BUILD_BENCHMARKS=ON \
  -DJARVIS_REQUIRE_QWEN3_TOKENIZER_ASSETS=ON
cmake --build neural_runtime/build/bench --parallel
neural_runtime/build/bench/jarvis_matrix_benchmark
neural_runtime/build/bench/jarvis_qwen3_tokenizer_benchmark \
  --warmup 25 --iterations 100 --rounds 7
```

See [`BENCHMARKS.md`](BENCHMARKS.md) for measured scope and the observed one-run tokenizer baseline.

## Verified in this sandbox

- GCC/G++ 12.2; CMake 4.5.1 from the temporary validation environment; Linux sandbox.
- Debug build and CTest: **11/11 passed**, with `JARVIS_REQUIRE_QWEN3_TOKENIZER_ASSETS=ON` and the four pinned tokenizer assets present.
- Release build and CTest: **11/11 passed**, with the same pinned tokenizer integration enabled.
- ASan/UBSan Debug build and CTest: **11/11 passed** with `ASAN_OPTIONS=detect_leaks=1`, `-fsanitize=address,undefined`, and the pinned assets required. No sanitizer findings were reported.
- The C++ Transformer numerical tests run offline from the checked-in fixture; Python/PyTorch/Transformers are not native build or test dependencies. The development-only fixture generator was run against the pinned Transformers/PyTorch source environment and checked its source hashes.
- Earlier Stage F Python downloader tests passed **6/6**; the Stage G native validation did not rerun that separate Python suite. Download verification used local assets; the network download path was not exercised.
- The optional native tokenizer benchmark was run in an earlier Stage F validation against the actual four pinned assets. It reports only local load/encode/decode timings; no comparison or end-to-end performance claim is made.
- No official model weight checkpoint, 28-layer Transformer, generation, C ABI inference, Python/app integration, Windows build, or Stage G decoder/model benchmark has been tested. The Stage G reference tests use a synthetic one-layer checkpoint and do not establish official-checkpoint compatibility.
