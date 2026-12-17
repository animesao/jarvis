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
15. `jarvis_qwen3_model_tests` — two-layer synthetic full-model scalar-reference, checked-in independent NumPy full-logit golden for F32/tied weights, cache transactionality, reset, and greedy-generation validation.

All native Transformer numerical suites use the checked-in JSON fixture and do not require PyTorch or Transformers. The Python C ABI test uses only the Python standard library. Fixture provenance, source hashes, and tolerances are documented in [`NUMERICAL_VALIDATION.md`](NUMERICAL_VALIDATION.md).

## Optional benchmarks

Optional benchmark targets are disabled by default. `jarvis_matrix_benchmark` uses synthetic tensor shapes only. `jarvis_qwen3_tokenizer_benchmark` loads local pinned tokenizer assets and measures a fixed UTF-8 sample corpus; it is not a model-inference benchmark and makes no cross-implementation tokenizer speedup claim. `jarvis_qwen3_memory_benchmark` uses deterministic synthetic attention/KV inputs, needs no model or tokenizer files, and is an operation-level microbenchmark rather than a full-model inference benchmark.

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

The synthetic attention/KV microbenchmark does not need tokenizer assets; configure it separately with tests disabled and the strict-asset option off:

```sh
cmake -S neural_runtime -B neural_runtime/build/h5-memory-bench \
  -DCMAKE_BUILD_TYPE=Release \
  -DJARVIS_BUILD_TESTS=OFF \
  -DJARVIS_BUILD_BENCHMARKS=ON \
  -DJARVIS_REQUIRE_QWEN3_TOKENIZER_ASSETS=OFF
cmake --build neural_runtime/build/h5-memory-bench --target \
  jarvis_qwen3_memory_benchmark --parallel
neural_runtime/build/h5-memory-bench/jarvis_qwen3_memory_benchmark \
  --warmups 1 --samples 3
```

See [`BENCHMARKS.md`](BENCHMARKS.md) for measured scope and the observed synthetic memory-benchmark and tokenizer baselines.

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

## H5.3.4 offline numerical and runtime-readiness follow-up — 2026-12-11

Validation used Linux 6.1.158+ x86_64, GCC/G++ 12.2.0, CMake/CTest 4.5.1, and Python 3.11.2. The model and tokenizer asset directories were absent. No Hugging Face request, checkpoint/tokenizer acquisition, weight substitution, or real-model load was performed.

- Offline Debug and Release CMake builds succeeded with `JARVIS_BUILD_TESTS=ON` and `JARVIS_REQUIRE_QWEN3_TOKENIZER_ASSETS=OFF`. Each full CTest run registered 15 tests and reported **14 passed, 1 skipped, 0 failed**; only `jarvis_qwen3_tokenizer_integration_tests` skipped because local pinned assets were absent. `jarvis_qwen3_model_tests`, including the new full-model NumPy comparison, passed in both.
- The Debug ASan/UBSan build succeeded. The selected 13 native/C suites reported **12 passed, 1 skipped, 0 failed**, with `ASAN_OPTIONS=detect_leaks=1:halt_on_error=1` and `UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1`. Both Python CTest entries were explicitly excluded; the tokenizer integration test skipped for the same missing-assets reason.
- The repository Python suite passed **137/137**. The Native bridge suite against the newly built Release library passed **12 tests with 1 asset-dependent skip**. Python `compileall` passed. Ruff `E4,E7,E9,F` and formatter checks passed for the new generator.
- Targeted GCC `-fanalyzer` compilation passed for 11 native parser/checkpoint/config/weights/model/transformer/tensor/memory/C-ABI translation units. The generator was rerun with NumPy **2.2.6** to a temporary path and byte-compared equal to the checked-in fixture (SHA-256 `9fa129557efef4a742f91902dcf87f0f0349aa54c192107e99eafb1995e0e5b4`).
- The Python and native checkpoint intake validators were built/exercised and both failed closed on the expected absent `models/qwen3/checkpoint` directory; this is a missing-input check, not checkpoint validation. A fresh built-runtime query reported `backend: scalar`, `model_loaded: false`, and both native trust fields false. A separate fresh `NativeBackendAdapter` status reported `model_state: unconfigured`, `text_generation_ready: false`, and both normalized trust capabilities false.
- The independent oracle is synthetic-only and validates one two-layer F32/tied model path. See [`NUMERICAL_VALIDATION.md`](NUMERICAL_VALIDATION.md). Code-level compatibility limits and unverified official evidence are recorded in [`QWEN3_MODEL.md`](QWEN3_MODEL.md); conditional, explicitly unmeasured memory arithmetic is in [`MEMORY.md`](MEMORY.md). No process-RSS, official-weight compatibility, real-model throughput, production text-readiness, or Windows result is claimed.

## H5.3.4.1 independent final review — 2026-12-11

The final review used fresh `/tmp/jarvis-h5.3.4.1-{debug,release,asan-ubsan}` builds on Linux x86_64 with GCC/G++ 12.2.0 and CMake/CTest 4.5.1. It did not download or inspect official model/tokenizer files.

- A new isolated Python 3.11 virtual environment containing NumPy **2.2.6** regenerated the oracle to a temporary path and through the default checked-in path. Both outputs were byte-identical (`cmp`) with SHA-256 `9fa129557efef4a742f91902dcf87f0f0349aa54c192107e99eafb1995e0e5b4`. The generator also rejected a simulated NumPy 1.26.4 version, odd `head_dim`, out-of-range IDs, F32-underflow/overflow numeric fields, and a synthetic output path under repository `models/`; rejected calls wrote no fixture/model files.
- Fresh full Debug and Release CTest runs each registered **15 tests: 14 passed, 1 skipped, 0 failed**. The only skip was `jarvis_qwen3_tokenizer_integration_tests` because pinned tokenizer assets are absent. The selected Debug ASan/UBSan run excluded both Python CTest entries and registered **13 native tests: 12 passed, 1 skipped, 0 failed**; the same tokenizer integration test skipped. Leak detection and ASan/UBSan halt-on-error options were enabled.
- The repository Python suite passed **137/137**. The direct bridge suite against the fresh Release library ran **13 tests: 12 passed, 1 skipped** for absent tokenizer assets. `compileall`, Ruff `E4,E7,E9,F`, Ruff formatting, 40 local Markdown-link targets across six changed documents, and `git diff --check` passed. GCC `-fanalyzer` compiled 11 selected native translation units with no diagnostics.
- Debug and Release comparison of all 28 synthetic logits reported maximum absolute difference `7.45058e-09` at flat index 21, with error/tolerance-bound ratio `0.000333123`. This is only the two-layer synthetic F32/tied-weight path.
- The memory review checked tensor lifetimes, not just formulas: score and probability share one in-place buffer; attention output overlaps it; sequential decoder layers release that score buffer before the next layer; final full-sequence logits coexist with final hidden states; extending a nonempty KV cache temporarily retains old and replacement caches. `MEMORY.md` records these overlaps and the conditional 17.4998 GiB old-plus-new KV payload example at a 40,959-token one-token append, without treating it as measured RSS.
- Python and native intake validators returned the expected failure on absent `models/qwen3/checkpoint`; this is not validation of a checkpoint. A fresh runtime remained `backend=scalar`, `model_loaded=false`, with both trust capabilities and text-generation capability false. A fresh adapter remained `model_state=unconfigured`, `text_generation_ready=false`, with both normalized trust capabilities false. Root config remains `backend=auto`, `native_model_path` empty; tokenizer provenance and official-checkpoint evidence remain false. No production-readiness, official-model, RSS, or throughput claim is made.

## Stage H5.3.5 online-attention and segmented-cache validation — 2026-12-11

Validation ran on Linux `x86_64` (kernel `6.1.158+`), GCC/G++ **12.2.0**, CMake/CTest **4.5.1**, and Python **3.11.2**. Model and tokenizer assets were absent. No network acquisition, real-checkpoint load, or real-model measurement was performed. From the repository root, the final native checks used:

```sh
CMAKE=/tmp/jarvis-hf-client-venv/bin/cmake
CTEST=/tmp/jarvis-hf-client-venv/bin/ctest

"$CMAKE" -S neural_runtime -B /tmp/jarvis-h5.3.5-debug \
  -DCMAKE_BUILD_TYPE=Debug -DJARVIS_BUILD_TESTS=ON \
  -DJARVIS_REQUIRE_QWEN3_TOKENIZER_ASSETS=OFF
"$CMAKE" --build /tmp/jarvis-h5.3.5-debug --parallel 2
"$CTEST" --test-dir /tmp/jarvis-h5.3.5-debug --output-on-failure

"$CMAKE" -S neural_runtime -B /tmp/jarvis-h5.3.5-release \
  -DCMAKE_BUILD_TYPE=Release -DJARVIS_BUILD_TESTS=ON \
  -DJARVIS_REQUIRE_QWEN3_TOKENIZER_ASSETS=OFF
"$CMAKE" --build /tmp/jarvis-h5.3.5-release --parallel 2
"$CTEST" --test-dir /tmp/jarvis-h5.3.5-release --output-on-failure

"$CMAKE" -S neural_runtime -B /tmp/jarvis-h5.3.5-asan-ubsan \
  -DCMAKE_BUILD_TYPE=Debug -DJARVIS_BUILD_TESTS=ON \
  -DJARVIS_REQUIRE_QWEN3_TOKENIZER_ASSETS=OFF \
  "-DCMAKE_C_FLAGS=-fsanitize=address,undefined -fno-omit-frame-pointer" \
  "-DCMAKE_CXX_FLAGS=-fsanitize=address,undefined -fno-omit-frame-pointer" \
  "-DCMAKE_EXE_LINKER_FLAGS=-fsanitize=address,undefined" \
  "-DCMAKE_SHARED_LINKER_FLAGS=-fsanitize=address,undefined"
"$CMAKE" --build /tmp/jarvis-h5.3.5-asan-ubsan --parallel 2
ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 \
UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1 \
"$CTEST" --test-dir /tmp/jarvis-h5.3.5-asan-ubsan --output-on-failure \
  -E 'jarvis_python_bridge_tests|jarvis_qwen3_checkpoint_intake_tests'

python3 -m unittest discover -s tests -p 'test_*.py' -v
python3 -m compileall -q .
JARVIS_NATIVE_LIBRARY=/tmp/jarvis-h5.3.5-release/libjarvis_native.so \
JARVIS_QWEN3_TOKENIZER_ASSET_DIR=/home/user/jarvis/models/qwen3/tokenizer \
PYTHONPATH=/home/user/jarvis/neural_runtime/.. \
  python3 -m unittest discover -s neural_runtime/tests/python -p 'test_*.py' -v
```

- The latest source and test changes built in Debug and Release. Full CTest in each configuration registered **15 tests: 14 passed, 1 skipped, 0 failed**. The single expected skip was `jarvis_qwen3_tokenizer_integration_tests`, because the pinned local tokenizer assets are absent. These runs include independent attention-reference comparisons, edge/mask tests (including large finite values in finite and infinite-score rows), 140-token multiblock cache equivalence, failure/reset/destruction coverage, and C ABI session budget-failure/recovery.
- A fresh ASan/UBSan Debug build passed **12/13 selected native tests**, with **1 expected tokenizer-asset skip and 0 failures**. The Python-only `jarvis_python_bridge_tests` and `jarvis_qwen3_checkpoint_intake_tests` were excluded with CTest's `-E` regex. `ASAN_OPTIONS=detect_leaks=1:halt_on_error=1` and `UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1` were enabled; no sanitizer findings were reported.
- The full repository Python suite passed **137/137**. The direct bridge suite against the fresh Release library ran **13 tests: 12 passed, 1 skipped** for absent tokenizer assets. `python3 -m compileall -q .` and `git diff --check` passed.
- GCC `-fanalyzer` compiled the changed `qwen3_transformer.cpp`, `qwen3_model.cpp`, and `qwen3_memory_benchmark.cpp` translation units without diagnostics; the benchmark compile included `src/model` for the internal helper header. `clang-format`, `clang-tidy`, `cppcheck`, and Ruff were not installed in this environment; no Python source files changed in H5.3.5.
- The optional Release synthetic microbenchmark rebuilt and ran with one warm-up and three samples. It verified max attention output delta `1.86265e-8`, dense vs online score/probability Tensor bytes **1,048,576 vs 0**, and the documented cache payload/peak counts. Single-run timings and scope are recorded in [`BENCHMARKS.md`](BENCHMARKS.md); they are not production performance claims.
- The H5.3.4.1 NumPy golden remains byte-for-byte unchanged at SHA-256 `9fa129557efef4a742f91902dcf87f0f0349aa54c192107e99eafb1995e0b5e4`. Windows CI is not available in this Linux sandbox; no Windows result is claimed. Official tokenizer provenance and checkpoint evidence remain false, and Native text readiness/default routing were not changed.

## Native-only app routing and release packaging — 2026-12-11

The current application migration makes `brain.JarvisBrain` construct only `NativeBackendAdapter`; `auto`, Python, Ollama, and Transformers selections are rejected. The adapter's `generate_reply()` is wired to the pinned tokenizer/chat-template and native UTF-8 stream, but still checks `text_generation`, tokenizer provenance, and official-checkpoint gates before model/tokenizer loading. The shipped config keeps `native_model_path` and `native_tokenizer_path` empty; no successful real-weight inference is claimed.

`tools/build_desktop.py` now configures CMake 3.20+, builds `jarvis_native` in Release, loads it through the Python bridge for an ABI/runtime smoke test without opening a model, and stages a stable shared-library filename for PyInstaller. Use `python tools/build_desktop.py --native-only` to run just that stage. The freezer places the library beside `neural_runtime/bridge.py`; Windows Inno Setup and the Linux `.deb` package the full frozen bundle. Source runs can set `native_library` or `JARVIS_NATIVE_LIBRARY`; otherwise the bridge checks only its package directory and the local `build/native-runtime-package` staging directory, not arbitrary system-library search.

Validation on 2026-12-11 used GCC/G++ 12.2.0 and CMake 4.5.1 installed into a temporary tooling directory. `python tools/build_desktop.py --native-only` successfully configured and compiled the Release `jarvis_native` shared library, staged it at `build/native-runtime-package/libjarvis_native.so`, loaded it through `neural_runtime.bridge`, and passed the runtime/inference ABI smoke test without opening a model. A separate Release test build registered **15 CTest tests: 14 passed, 1 skipped, 0 failed**; the only skip was `jarvis_qwen3_tokenizer_integration_tests` because pinned local tokenizer assets are absent. The native bridge and synthetic-checkpoint tests passed. With the staged library selected by `JARVIS_NATIVE_LIBRARY` and the shipped config, a real `JarvisBrain.reply()` call failed closed with `model_configuration_unavailable`; status reported `text_generation_ready=false` and `model_loaded=false`. The full repository Python suite passed **178/178**; `compileall`, JavaScript syntax, Linux smoke-script syntax, and `git diff --check` also passed. These results confirm a Linux Release build, packaged-library handoff, API behavior, and fail-closed routing only—not Windows packaging, official checkpoint/tokenizer provenance, or real-weight inference. Native production text readiness remains false.
