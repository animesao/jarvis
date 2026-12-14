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

## Official checkpoint intake (offline verification tools)

The root app config points to `qwen3_checkpoint_artifacts.json`, a separate checkpoint-specific lock for `Qwen/Qwen3-0.6B@c1899de289a04d12100db370d81485cdf75e47ca`. It requires exactly `config.json` and one `model.safetensors` (1,503,300,328 bytes; expected SHA-256 `f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b`). The digest is a supplied expected value, not independently confirmed upstream metadata; the lock's tree/digest/official-validation evidence stays false.

After acquisition from the canonical repository on a trusted host, run the local byte-integrity preflight and then the C++ structural loader check:

```sh
python3 tools/verify_qwen3_checkpoint.py --checkpoint-dir models/qwen3/checkpoint
cmake --build neural_runtime/build --target jarvis_qwen3_checkpoint_validate --parallel
neural_runtime/build/jarvis_qwen3_checkpoint_validate models/qwen3/checkpoint
```

The Python tool is offline/read-only and compares the directory/file set, config identity fields, exact weight size, and SHA-256 with the lock. The C++ tool calls `Qwen3Checkpoint::open` to check config/tensor metadata and native structural compatibility without materializing weights. Both tools always leave `official_qwen3_0_6b_checkpoint_validated=false`; neither proves canonical provenance or successful inference. The exact acquisition command and remaining evidence requirements are in [`QWEN3_MODEL.md`](QWEN3_MODEL.md). No acquisition is attempted during builds or tests.

## CMake build and tests

From the repository root:

```sh
cmake -S neural_runtime -B neural_runtime/build \
  -DCMAKE_BUILD_TYPE=Release \
  -DJARVIS_REQUIRE_QWEN3_TOKENIZER_ASSETS=ON
cmake --build neural_runtime/build --parallel
ctest --test-dir neural_runtime/build --output-on-failure
```

`JARVIS_QWEN3_TOKENIZER_ASSET_DIR` defaults to `models/qwen3/tokenizer` and can be set to another verified local directory. `JARVIS_REQUIRE_QWEN3_TOKENIZER_ASSETS=ON` makes CMake configuration fail if any of the four files is absent (and requires tests to be enabled). With the option off, the asset-backed integration test returns CTest *Skipped* when files are unavailable. The C++ library/build has no Python package dependency; if CMake finds Python 3, CTest also runs the standard-library bridge test against the just-built shared library. PyTorch and Transformers are not required by these tests.

On Windows, use the desired Visual Studio 2022 x64 generator and build `Release`; the shared target produces `jarvis_native.dll`. On Linux the shared target produces `libjarvis_native.so`. CMake applies AVX2/FMA flags only to `src/backend/cpu/avx2_kernels.cpp` on x86; other translation units remain baseline-compatible, and runtime dispatch checks CPU plus OS YMM support.

## Native test suites

The five original CTest suite names are preserved. There are **13 native C++/C suites**, plus the Python bridge and checkpoint-intake suites when CMake finds Python 3 (15 total in that case):

1. `jarvis_runtime_tests` — tensor/runtime tests and AVX2/FMA dispatch parity.
2. `jarvis_safetensors_tests` — synthetic Safetensors parsing, F32/BF16 materialization, alignment, and memory-budget tests.
3. `jarvis_qwen3_config_tests` — synthetic Qwen3 config parsing/validation.
4. `jarvis_qwen3_checkpoint_tests` — synthetic single/sharded checkpoint validation, weight materialization, tied-weight aliasing, shapes, and corruption cases.
5. `jarvis_c_api_smoke` — C-only ABI version, status, capabilities, and caller-buffer test.
6. `jarvis_c_api_model_tests` — temporary tiny synthetic checkpoints through the public C ABI; load/status/config, independent caches, reset, logits, buffer/error handling, greedy IDs, expired children, plus asset-gated tokenizer/template calls and incremental UTF-8 text-generation coverage (including a synthetic euro sign split across three generated token IDs).
7. `jarvis_python_bridge_tests` — standard-library `ctypes` integration against a separate tiny synthetic checkpoint; tokenizer/template and text-stream portions additionally require the local pinned tokenizer assets and never download them. Omitted only when Python is absent at CMake configuration.
8. `jarvis_qwen3_checkpoint_intake_tests` — Python-only offline lock/layout/digest tests, including proof that synthetic fixture success and manifest edits cannot set the official checkpoint trust flag. Omitted only when Python is absent at CMake configuration.
9. `jarvis_tokenizer_tests` — Unicode/NFC, byte mapping, Qwen3 Split pre-tokenizer, ranked BPE, added-token metadata/flags, and typed config failures.
10. `jarvis_qwen3_tokenizer_integration_tests` — exact-pinned manifest hashes/structure, ID and decode vectors, malformed-byte replacement, special-token handling, incremental chunk-by-chunk UTF-8 validity/assembled output, and full chat prompt bytes against independent reference fixtures.
11. `jarvis_transformer_ops_tests` — embedding lookup, rank-N linear, residuals, and contiguous copies, including strided views and scalar/dispatch parity.
12. `jarvis_qwen3_transformer_reference_tests` — operation-by-operation comparison against the checked-in pinned Transformers numerical fixture.
13. `jarvis_qwen3_transformer_api_tests` — RoPE/GQA F32/BF16 paths, non-contiguous views, positions/padding, stable-softmax edge behavior, and malformed-input rejection.
14. `jarvis_qwen3_decoder_layer_tests` — synthetic actual-name Safetensors checkpoint, complete F32/BF16-weight one-layer output, tied aliasing, shared-manager accounting, and exhausted-budget failure.
15. `jarvis_qwen3_model_tests` — two-layer synthetic full-model scalar-reference, cache transactionality, reset, and greedy-generation validation.

All native Transformer numerical suites use the checked-in JSON fixture and do not require PyTorch or Transformers. The Python C ABI test uses only the Python standard library. Fixture provenance, source hashes, and tolerances are documented in [`NUMERICAL_VALIDATION.md`](NUMERICAL_VALIDATION.md).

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

## H2 recorded validation baseline (before Stage H3)

- GCC/G++ 12.2; CMake 4.5.1 from the temporary validation environment; Linux sandbox.
- Debug and Release builds succeeded with `JARVIS_REQUIRE_QWEN3_TOKENIZER_ASSETS=OFF`. Each CTest run reported **13 passed, 1 skipped (14 total)**. The asset-backed tokenizer integration test was skipped because the four pinned assets were unavailable in this validation environment; the Python bridge test did run.
- ASan/UBSan Debug build succeeded with `ASAN_OPTIONS=detect_leaks=1` and `-fsanitize=address,undefined`. CTest reported **12 passed, 1 skipped** among the 13 selected native suites; the Python bridge test was excluded from this sanitizer run, and the tokenizer integration test was skipped as above. No sanitizer findings were reported.
- The repository Python suite (`python3 -m unittest discover -s tests -p 'test_*.py' -v`) passed **106/106** tests. The Python bridge's C ABI integration test is also registered in normal CTest when Python is found.
- The C ABI model tests and experimental Python bridge test exercise token-ID forward and greedy generation with tiny synthetic checkpoints. They do **not** validate official weights or real-model output. The C++ Transformer numerical tests run offline from the checked-in fixture; Python/PyTorch/Transformers are not native build or test dependencies. The development-only fixture generator was run against the pinned Transformers/PyTorch source environment and checked its source hashes.
- `clang-format --dry-run --Werror` passed on the C ABI/runtime/model sources and tests. GCC `-fanalyzer` completed without warnings for the C API, Qwen3 model, and C smoke-test sources, but reported possible-uninitialized warnings at `Runtime::memory_manager()` and `Runtime::status_json()`. The affected shared pointer is initialized by `make_shared` in the constructor, the atomic has an in-class initializer, and the local stream is constructed before use; inspection indicates GCC 12 analyzer false positives in its standard-library modeling.
- Earlier Stage F Python downloader tests passed **6/6**; download verification used local assets and the network download path was not exercised. The optional tokenizer benchmark was run in an earlier Stage F validation against the actual four pinned assets; it reports only local load/encode/decode timings, not an end-to-end performance claim.
- No official model weight checkpoint, actual 28-layer model run, official tokenizer-to-model integration, production RAM/throughput measurement, Windows build, or application backend integration/packaging had been validated at the H2 baseline. H1 greedy generation and H2 C ABI inference/generation had been tested only with synthetic checkpoints. The Stage G reference tests use a synthetic one-layer checkpoint and do not establish official-checkpoint compatibility; no model-level benchmark had been run.

## H3 follow-up validation — 2026-12-11

- The four already-present tokenizer files were verified offline against the pinned size/SHA-256 manifest with `tools/download_qwen3_tokenizer.py --verify-only`; no tokenizer files were downloaded during H3. Debug and Release were built with CMake 4.5.1/GCC 12.2, the strict tokenizer-assets option enabled, and each CTest run passed **14/14** (including the Python bridge and pinned asset-backed tokenizer integration; no skips).
- ASan/UBSan Debug CTest passed **13/13 selected native suites** with `ASAN_OPTIONS=detect_leaks=1`; the Python bridge CTest was deliberately excluded from sanitizer instrumentation. No sanitizer findings were reported.
- The repository Python suite passed **128/128** tests. H3 Desktop/Web/backend targeted integration tests passed **22/22**; `compileall` passed. Native H3 status, adapter, and C ABI integration tests still use only temporary synthetic checkpoints and do not validate official model weights.
- Targeted GCC 12 `-fanalyzer` compilation completed for the C API, Qwen3 model, runtime/memory-manager sources, and C smoke test. The C API/model/smoke sources emitted no warnings; the same possible-uninitialized diagnostics remained at `Runtime::memory_manager()` and `Runtime::status_json()` and are recorded above as likely standard-library-modeling false positives. A full CMake analyzer build was attempted but GCC `cc1plus` was killed while analyzing `qwen3_checkpoint.cpp`; it is not claimed as a full-project pass.
- Ruff's selected correctness checks (`E4,E7,E9,F`) passed on H3 Python sources/tests; Ruff formatting passed on the new backend/orchestration modules and tests. A full-tree `clang-format` dry run was not clean: this repository has no `.clang-format`, and its existing native files use inconsistent styles (including benchmarks, tokenizer sources, and test helpers). H3 changed no native C++ source and did not reformat those unrelated files.
- Local Markdown links and `git diff --check` passed. No official weight checkpoint, native text/tokenizer bridge, production-model run, Windows build, native-library bundling, or model-level performance benchmark was validated.

## H5 follow-up validation — 2026-12-11

- Rebuilt the complete Debug Ninja target in `/tmp/jarvis-h5-debug` after the latest C API/test edits. Local assets were configured at `/tmp/arena-coding-uploads`; `JARVIS_REQUIRE_QWEN3_TOKENIZER_ASSETS=OFF`, but the asset-backed test ran because all four files were present. Debug CTest passed **14/14**, including tokenizer structure/reference goldens, incremental decoded chunk validation, and the isolated synthetic C ABI Unicode stream (a euro sign split across three token IDs).
- The full repository Python suite passed **130/130** after the H5 bridge/adapter and readiness-gate changes. `python3 -m compileall` passed; Ruff `E4,E7,E9,F` checks passed and Ruff formatting was checked on all four touched Python implementation/test files. No H5 Release build or sanitizer run was performed.
- Local tokenizer sizes and hashes passed the offline verifier, and native tests matched the checked-in independent slow-Transformers/Jinja reference goldens. This is not independent immutable-revision provenance verification for every supplied file; `tokenizer.json` remains unresolved. No official model weights were downloaded or validated, and Native application text readiness remains disabled.

## H5.1 validation closure — 2026-12-11

### Reproduction

The strict-asset builds below used the four already-present local files in `/tmp/arena-coding-uploads`; no network access or model-weight acquisition occurred. Substitute another local tokenizer directory only after separately reviewing its provenance status. In this environment, the offline check was:

```sh
python3 tools/download_qwen3_tokenizer.py \
  --verify-only --output-dir /tmp/arena-coding-uploads

CMAKE=/tmp/jarvis-h5-tools/cmake/data/bin/cmake
CTEST=/tmp/jarvis-h5-tools/cmake/data/bin/ctest
NINJA=/tmp/jarvis-h5-tools/bin/ninja

"$CMAKE" -S neural_runtime -B /tmp/jarvis-h5.1-debug -G Ninja \
  -DCMAKE_MAKE_PROGRAM="$NINJA" \
  -DCMAKE_BUILD_TYPE=Debug \
  -DJARVIS_BUILD_TESTS=ON \
  -DJARVIS_REQUIRE_QWEN3_TOKENIZER_ASSETS=ON \
  -DJARVIS_QWEN3_TOKENIZER_ASSET_DIR=/tmp/arena-coding-uploads
"$CMAKE" --build /tmp/jarvis-h5.1-debug --parallel 2
"$CTEST" --test-dir /tmp/jarvis-h5.1-debug --output-on-failure

"$CMAKE" -S neural_runtime -B /tmp/jarvis-h5.1-release -G Ninja \
  -DCMAKE_MAKE_PROGRAM="$NINJA" \
  -DCMAKE_BUILD_TYPE=Release \
  -DJARVIS_BUILD_TESTS=ON \
  -DJARVIS_REQUIRE_QWEN3_TOKENIZER_ASSETS=ON \
  -DJARVIS_QWEN3_TOKENIZER_ASSET_DIR=/tmp/arena-coding-uploads
"$CMAKE" --build /tmp/jarvis-h5.1-release --parallel 2
"$CTEST" --test-dir /tmp/jarvis-h5.1-release --output-on-failure

"$CMAKE" -S neural_runtime -B /tmp/jarvis-h5.1-asan -G Ninja \
  -DCMAKE_MAKE_PROGRAM="$NINJA" \
  -DCMAKE_BUILD_TYPE=Debug \
  -DJARVIS_BUILD_TESTS=ON \
  -DJARVIS_REQUIRE_QWEN3_TOKENIZER_ASSETS=ON \
  -DJARVIS_QWEN3_TOKENIZER_ASSET_DIR=/tmp/arena-coding-uploads \
  "-DCMAKE_C_FLAGS=-fsanitize=address,undefined -fno-omit-frame-pointer" \
  "-DCMAKE_CXX_FLAGS=-fsanitize=address,undefined -fno-omit-frame-pointer" \
  "-DCMAKE_EXE_LINKER_FLAGS=-fsanitize=address,undefined" \
  "-DCMAKE_SHARED_LINKER_FLAGS=-fsanitize=address,undefined"
"$CMAKE" --build /tmp/jarvis-h5.1-asan --parallel 2
ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 \
UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1 \
"$CTEST" --test-dir /tmp/jarvis-h5.1-asan --output-on-failure \
  -E jarvis_python_bridge_tests

python3 -m unittest discover -s tests -p 'test_*.py' -v
```
### Results and coverage

- Environment: Linux `x86_64`, GCC/G++ 12.2.0, CMake 4.5.1, Ninja `1.13.2.git.kitware.jobserver-pipe-1`, Python 3.11.2.
- Debug and strict-asset Release builds succeeded. Each full CTest run registered 14 tests and passed **14/14**: 13 native C/C++ suites plus `jarvis_python_bridge_tests`; **0 skipped, 0 failed**. The Release bridge CTest ran its **13/13** Python unittest cases, with no skips. The tokenizer reference-golden integration and asset-gated C ABI/bridge text-stream paths ran with the supplied local files.
- The strict-asset ASan/UBSan Debug build succeeded. CTest ran **13/13 selected native suites**, **0 skipped, 0 failed**, with leak detection and halt-on-error enabled. `jarvis_python_bridge_tests` was explicitly excluded (`-E`) and is **not** claimed as sanitizer-covered. The selected C ABI model suite exercises native error handling, cancellation, concurrent sessions/generation polls, cancellation races, and expired-handle lifecycle; tokenizer/reference-golden and synthetic Unicode streaming tests also ran.
- The repository Python suite passed **131/131** after adding explicit independent trust-gate and fresh-runtime assertions. The targeted backend-orchestration module passed **13/13**. The C ABI smoke test and bridge tests assert both trust flags stay false; the bridge checks them before/after synthetic model load and with a newly created runtime. These are invariant tests only, not provenance evidence.
- The tokenizer verifier passed offline for all four assets (exact sizes and manifest SHA-256 values). The C++/Python golden tests independently validate reference token IDs, decoding, prompt bytes, Unicode streaming, and structural compatibility with the pinned tokenizer profile. Four distinct trust properties and the remaining provenance evidence are documented in [`TOKENIZER_IMPLEMENTATION.md`](TOKENIZER_IMPLEMENTATION.md).
- No exact H4 sanitizer/CTest baseline could be located in the tracked validation records or current Git history. The recorded H3 13/13 sanitizer result is not substituted as an H4 comparison; H5.1 results above are reported on their own, without a before/after claim.
- At the H5.1 baseline, the application config named `Qwen/Qwen3-0.6B` but had no checkpoint lock; H5.2 adds the checkpoint-specific revision and expected one-file size/SHA lock referenced from root `config.json`. `native_model_path` remains empty. The expected weight digest is not independently confirmed against upstream evidence, no checkpoint files are present, and canonical file provenance/native real-weight validation remain blocked. See [`QWEN3_MODEL.md`](QWEN3_MODEL.md).
- `tokenizer_assets_provenance_verified=false` and `official_qwen3_0_6b_checkpoint_validated=false` remain hard false in the native capability/status surfaces; application Native text readiness remains disabled. Local hash checks, structural checks, synthetic tests, and golden tests do not change either trust flag.

## H5.2 artifact-provenance and intake follow-up — 2026-12-11

- The root app config now points to `qwen3_checkpoint_artifacts.json`, an explicit checkpoint-specific pin for `Qwen/Qwen3-0.6B@c1899de289a04d12100db370d81485cdf75e47ca`. The declared snapshot has exactly `config.json` and one `model.safetensors`, with the supplied expected weight size/SHA-256. Evidence booleans in the lock remain false. The model path/backend defaults and routing are unchanged.
- Added `tools/verify_qwen3_checkpoint.py` for read-only local layout/config-identity/size/SHA checks and the optional CMake target `jarvis_qwen3_checkpoint_validate`, which opens the actual files through `Qwen3Checkpoint::open`. Both tools explicitly keep official validation false. No checkpoint directory was present, so the real artifact checks and real-weight loader check could not run; the Python CLI and C++ validator both fail closed on the missing directory.
- Strict-asset Debug and Release CTest passed **15/15** each (zero skips/failures), including the six checkpoint-intake Python tests and the existing Python bridge tests. The separate ASan/UBSan run passed **13/13 selected native suites** (zero skips/failures); both Python CTest entries were excluded from sanitizer coverage. The full repository Python suite passed **137/137**; the Native bridge suite passed **13/13** with the built Release library. The checkpoint validator executable compiled in Debug, Release, and ASan/UBSan configurations.
- The six new intake tests cover lock identity/false evidence, synthetic-only local integrity, non-mutating digest failure, rejection of shards/indexes/extras, missing/unsupported config rejection, and refusal to promote manifest evidence. Existing native/Python lifecycle tests again passed for failed loads, resource cleanup, fresh runtimes, and hard-false trust fields. These tests do not make any provenance claim.
- The offline tokenizer verifier still passes for all four local files. H5.2 computed and recorded their Git blob object IDs and confirmed the Git object-hash procedure, but canonical Hugging Face commit-tree comparison was unavailable under the network allowlist. Local tokenizer provenance remains unresolved for every file; the expected checkpoint digest is also not independently confirmed against upstream metadata. No official checkpoint load, real inference, production app text, BF16 hardware-execution claim, or Native readiness is reported.
