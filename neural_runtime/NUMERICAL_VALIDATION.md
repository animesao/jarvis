# Stage G: Numerical Validation and Fixture Provenance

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

`tests/unit/qwen3_decoder_layer_tests.cpp` builds a synthetic, shape-valid Safetensors checkpoint with the actual Qwen3 parameter names, loads it through `Qwen3Checkpoint` and `Qwen3Weights`, then compares a complete callable decoder layer in F32-weight and BF16-weight modes. It also checks tied-weight aliasing and an intentionally exhausted shared-memory budget. `tests/unit/qwen3_transformer_api_tests.cpp` covers F32/BF16 RoPE, F32/BF16 GQA, non-contiguous views, batched positions/padding, stable-softmax edge cases, and malformed inputs. The existing tensor-op suite continues to compare dispatched linear paths against scalar reference operations where applicable.

Normal CMake/CTest builds consume the JSON fixture directly. They do not import Python, PyTorch, or Transformers and run offline.

## Reproducing the fixture (development only)

Use Python with PyTorch 2.6.0 and Transformers 4.52.4, then run:

```sh
python tools/generate_qwen3_transformer_goldens.py
```

The default command overwrites `neural_runtime/tests/golden/qwen3_transformer_reference.json`. Source-hash checks fail if the installed Transformers files do not match the recorded pin. Regenerating the fixture is not required to build or run native tests.

## What these results do not establish

The small fixture validates operation ordering and numerical agreement on synthetic weights; it does not establish the correctness of actual Qwen3-0.6B checkpoint loading, a 28-layer model, logits, generation, KV-cache decoding, production throughput, or peak process RAM. There is no Stage G model-level benchmark. The C ABI still reports `model_loaded: false`.
