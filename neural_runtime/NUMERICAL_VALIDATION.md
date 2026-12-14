# Numerical Validation and Fixture Provenance

## Independent reference source

The checked-in reference values in `tests/golden/qwen3_transformer_reference.json` were generated from the Hugging Face Transformers Qwen3 eager implementation. The exact fixture SHA-256 is `f638cc670b881c07138b919581b0c2aa701f0c28de0be527bed36bc3ce1b0210`; the reference source environment is pinned as follows:

- Transformers version: **4.52.4**
- Transformers revision: **`51f94ea06d19a6308c61bbb4dc97c40aabd12bad`** (`v4.52.4`)
- PyTorch version: **2.6.0+cu124**, with all reference operations run on **CPU** (CUDA was unavailable)
- Deterministic seed: **20261211**
- Generator: `tools/generate_qwen3_transformer_goldens.py` (fixture generator version 1.1.0)

The fixture records SHA-256 hashes for the pinned `modeling_qwen3.py`, `configuration_qwen3.py`, and `modeling_rope_utils.py` source files. The generator refuses different library versions or source hashes. It records tensor dtype labels for the BF16-quantized RMSNorm inputs; the BF16 decoder case rounds each listed synthetic model weight to BF16 in both the Transformers reference and synthetic Safetensors writer, while expected outputs are stored as F32. During generation, manually assembled intermediate results are also checked against the pinned `Qwen3DecoderLayer` output (`atol=rtol=1e-6`).

This is an independent implementation reference, **not an official checkpoint test**. The fixture uses deterministic synthetic weights and a tiny model (`hidden_size=8`, `intermediate_size=12`, one layer, four query heads, two KV heads, `head_dim=4`, vocabulary 11), with input batch 2 and sequence length 3. No official Qwen3-0.6B weight files are present in the workspace, and no official checkpoint has been validated.

## Tolerances

The fixture provenance declares F32 absolute and relative tolerances of **2e-5**. C++ checks use

```text
abs(actual - expected) <= 2e-5 + 2e-5 * abs(expected)
```

for the compared reference tensors. The BF16 case first quantizes the relevant reference weights to BF16, then compares the resulting F32-accumulation layer output against the pinned expected values using the same tolerance. Small isolated non-contiguous-view and mask-edge tests use stricter exact/near-exact expectations where the inputs and operation order are controlled.

## Checked reference coverage

`tests/unit/qwen3_transformer_reference_tests.cpp` compares C++ results with the checked-in reference for:

- F32 and BF16 embedding lookup;
- F32 and BF16-input RMSNorm, and decoder input/post-attention normalization;
- rank-3 Q/K/V projections, including a BF16-weight projection;
- per-head Q/K RMSNorm;
- RoPE cosine/sine tables and rotate-half Q/K outputs;
- scaled GQA attention scores, masked probabilities, and head outputs;
- attention output projection and residual;
- MLP gate/up projections, SiLU, gated product, down projection, and final residual result.

`tests/unit/qwen3_decoder_layer_tests.cpp` builds a synthetic, shape-valid Safetensors checkpoint with the actual Qwen3 parameter names, loads it through `Qwen3Checkpoint` and `Qwen3Weights`, then compares a complete callable decoder layer in F32-weight and BF16-weight modes. It also checks tied-weight aliasing and an intentionally exhausted shared-memory budget. `tests/unit/qwen3_transformer_api_tests.cpp` covers F32/BF16 RoPE, F32/BF16 GQA, non-contiguous views, batched positions/padding, stable-softmax edge cases, and malformed inputs. H5.3.5 additionally compares the online `return_probabilities=false` path against the dense probabilities-returning path for deterministic batched GQA inputs crossing partial 8-query/64-key tiles, non-contiguous Q/K/V, custom position/padding masks, large finite logits, positive/all-negative infinities, masked NaN keys, and fully masked rows with nonfinite values. It checks the defined zero output for fully masked rows and rejection of unmasked NaN scores. The existing tensor-op suite continues to compare dispatched linear paths against scalar reference operations where applicable.

## Stage H1: synthetic full-model validation

`tests/unit/qwen3_model_tests.cpp` constructs a temporary two-layer Safetensors checkpoint (hidden size 4, intermediate size 6, two query heads, one KV head, head dimension 2, vocabulary 7, context 12) using deterministic test-only values. The directory is isolated under the system temporary directory and removed by the test; the test does not add synthetic checkpoint files to the repository or `models/qwen3/checkpoint/`.

The cases cover tied and untied output heads; all-F32, all-BF16, and mixed per-tensor F32/BF16 weights; embedding lookup; the full configured decoder stack; GQA; RoPE; causal masking; input, per-head, post-attention, and final normalization; gated SiLU MLP; final logits; and F32 cache values. A separate scalar C++ reference implementation computes full-context logits without calling the production Tensor operations or `Qwen3Model`; comparison uses the same declared bound as the pinned Stage G fixture, `abs(actual-expected) <= 2e-5 + 2e-5*abs(expected)`. Chunked and one-token cached logits are compared with full-context logits, while greedy generated IDs are compared with independent repeated full-context recomputation. H5.3.5 adds a 140-token two-layer cached equivalence case that spans multiple 64-token cache segments and partial tail appends, plus cache reset, reinitialization, destruction, calibrated segment-growth budget failure, and cursor/storage-preservation checks.

Negative checks cover malformed/out-of-range token IDs, empty/oversized input, wrong cache batch/model association, invalid EOS and generation length, missing/extra/wrong-shape second-layer checkpoint mappings (including the tied-head omission case), cache reset, memory exhaustion, and the guarantee that a failed cached forward does not advance the cache cursor. H5.3.5 also exercises a C ABI session whose calibrated budget allows prefill but rejects the next chunk allocation; the session cursor remains valid, reset succeeds, and a later prefill can succeed. These tests do not establish production cache throughput, real-checkpoint correctness, or peak process RAM. Run them with the normal native CTest suite; no Python, PyTorch, Transformers, or network access is needed.

Normal CMake/CTest builds consume the Stage G JSON fixture and execute the Stage H1 synthetic test. They do not import Python, PyTorch, or Transformers and run offline.

## Independent NumPy full-model fixture

`tests/golden/qwen3_full_model_numpy_reference.json` adds a full forward-pass oracle for the same tiny two-layer F32 synthetic checkpoint used by `tests/unit/qwen3_model_tests.cpp`. It contains one batch of four token IDs and the complete `[1,4,7]` logits. `tools/generate_qwen3_numpy_model_golden.py` rebuilds those exact deterministic test-only weights from their name/index formula and computes the model path in Python/NumPy scalar loops, without importing or calling the native runtime, C++ tensor operations, or the C++ reference implementation. The checked-in fixture records NumPy version **2.2.6**, generator version, synthetic-only provenance, config, token IDs, and the `2e-5` absolute/relative tolerance. Regeneration refuses a different NumPy version rather than silently changing the recorded reference environment. The C++ test verifies the provenance, complete config, input, dtype, and tolerance metadata and compares every output logit against both the existing independent scalar C++ reference and this separate NumPy result.

NumPy is needed only to regenerate this development fixture; regular CMake/CTest runs parse the checked-in JSON and remain offline with no NumPy/PyTorch/Transformers runtime dependency. The extra full-model comparison improves independent numerical coverage but remains strictly synthetic: it proves neither compatibility with official weights nor real-model inference.

## Stage H2 C ABI and Python synthetic integration

`tests/unit/c_api_model_tests.cpp` writes a separate temporary one-layer Safetensors model through the public C ABI. The fixture has vocabulary 5, hidden size 4, intermediate size 6, one decoder layer, zero projection/embedding/head weights, and unit norm vectors. It checks that only fully materialized/validated models set runtime `model_loaded`, queries fixed-width config/status, runs two independent session caches, exercises reset and F32 logits, rejects invalid IDs/context, confirms short output buffers do not advance the cache, checks stateless greedy IDs, and verifies model/runtime destruction expires child operations safely.

`tests/python/test_jarvis_native_bridge.py` independently creates a tiny test-only synthetic fixture and drives the same native API through `neural_runtime/bridge.py`. It checks typed exception conversion, config/capabilities, batch-major memoryview logits, independent sessions, reset, greedy IDs, and explicit close. The fixtures live under temporary directories and are not real or fabricated production checkpoints; neither test allocates a 0.6B model or validates official weights. These API tests test lifecycle and data contracts, not numerical equivalence to the pinned Transformers fixture.

## Reproducing the fixture (development only)

Use Python with PyTorch 2.6.0 and Transformers 4.52.4, then run:

```sh
python tools/generate_qwen3_transformer_goldens.py
```

The default command overwrites `neural_runtime/tests/golden/qwen3_transformer_reference.json`. Source-hash checks fail if the installed Transformers files do not match the recorded pin. Regenerating the fixture is not required to build or run native tests.

The separate full-model NumPy fixture can be regenerated with Python 3 and NumPy **2.2.6**:

```sh
python -m pip install numpy==2.2.6
python tools/generate_qwen3_numpy_model_golden.py
```

This command overwrites `neural_runtime/tests/golden/qwen3_full_model_numpy_reference.json`. The generator also refuses `--output` destinations under the repository's `models/` tree, including symlink-resolved paths. It creates only deterministic synthetic values and performs no checkpoint acquisition; NumPy is not needed by the native test executable.

## What these results do not establish

The pinned fixture and H1 scalar-reference tests validate operation ordering and synthetic full-model numerics; H2 C/Python tests validate the lifecycle and buffer contracts using separate tiny synthetic checkpoints. They do not establish compatibility with `Qwen/Qwen3-0.6B`, correctness on official checkpoint files or actual 28-layer weights, official tokenizer/model integration, production throughput, or peak process RAM. H5.3.5 adds only isolated synthetic attention/cache operation microbenchmarks, not a full-model inference or production-memory benchmark. A fresh runtime reports `model_loaded: false`; it becomes true only after a local checkpoint has been fully materialized and validated, which does not by itself imply official-checkpoint compatibility.
