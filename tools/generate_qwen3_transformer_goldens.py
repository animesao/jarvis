#!/usr/bin/env python3
"""Generate tiny, independent Qwen3 operation/layer goldens from pinned HF code.

Development-only. The checked-in C++ tests consume the resulting JSON and do
not import Python, PyTorch, Transformers, or any model runtime at test time.
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import math
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
import transformers
from transformers.models.qwen3.configuration_qwen3 import Qwen3Config
from transformers.models.qwen3.modeling_qwen3 import (
    Qwen3DecoderLayer,
    Qwen3MLP,
    Qwen3RMSNorm,
    Qwen3RotaryEmbedding,
    apply_rotary_pos_emb,
    eager_attention_forward,
    repeat_kv,
)

GENERATOR_VERSION = "1.1.0"
SEED = 20261211
TRANSFORMERS_VERSION = "4.52.4"
TRANSFORMERS_COMMIT = "51f94ea06d19a6308c61bbb4dc97c40aabd12bad"
SOURCE_SHA256 = {
    "modeling_qwen3.py": "69d13b8f2ea9fae48ce595c90b00df7a3df478a9a66fbcdf970f964a4e2bc462",
    "configuration_qwen3.py": "87f0d17326c44f2dfe1bfc329faf9201ab4b19a89ad555da085b4cc81461b201",
    "modeling_rope_utils.py": "3a0bcdd0d4223c7645fc4bdcc53ff43d16689ead85e0751ed604dd173dba4358",
}


def check_reference_sources() -> None:
    if transformers.__version__ != TRANSFORMERS_VERSION:
        raise SystemExit(
            f"Expected Transformers {TRANSFORMERS_VERSION}, found {transformers.__version__}"
        )
    if torch.__version__.split("+", 1)[0] != "2.6.0":
        raise SystemExit(f"Expected PyTorch 2.6.0, found {torch.__version__}")
    from transformers import modeling_rope_utils

    source_paths = {
        "modeling_qwen3.py": Path(inspect.getfile(Qwen3DecoderLayer)),
        "configuration_qwen3.py": Path(inspect.getfile(Qwen3Config)),
        "modeling_rope_utils.py": Path(inspect.getfile(modeling_rope_utils)),
    }
    for name, path in source_paths.items():
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != SOURCE_SHA256[name]:
            raise SystemExit(
                f"{path}: source hash {actual} differs from pinned {name} "
                f"{SOURCE_SHA256[name]} at {TRANSFORMERS_COMMIT}"
            )


def as_fixture(tensor: torch.Tensor, *, dtype: str = "F32") -> dict[str, Any]:
    values = tensor.detach().to(device="cpu", dtype=torch.float32).contiguous().view(-1)
    return {
        "shape": list(tensor.shape),
        "dtype": dtype,
        "values": [float(value) for value in values],
    }


def random_values(generator: torch.Generator, shape: tuple[int, ...], scale: float) -> torch.Tensor:
    return torch.randn(shape, generator=generator, dtype=torch.float32, device="cpu") * scale


def norm_scale(generator: torch.Generator, size: int) -> torch.Tensor:
    return 0.9 + torch.rand((size,), generator=generator, dtype=torch.float32) * 0.2


def set_layer_parameters(layer: Qwen3DecoderLayer, generator: torch.Generator) -> None:
    with torch.no_grad():
        for name, parameter in layer.named_parameters():
            if name.endswith("norm.weight"):
                parameter.copy_(norm_scale(generator, parameter.numel()).reshape(parameter.shape))
            else:
                parameter.copy_(random_values(generator, tuple(parameter.shape), 0.075))


def write_fixture(path: Path) -> None:
    check_reference_sources()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    generator = torch.Generator(device="cpu").manual_seed(SEED)

    batch, sequence, hidden = 2, 3, 8
    query_heads, kv_heads, head_dim, intermediate = 4, 2, 4, 12
    config = Qwen3Config(
        vocab_size=11,
        hidden_size=hidden,
        intermediate_size=intermediate,
        num_hidden_layers=1,
        num_attention_heads=query_heads,
        num_key_value_heads=kv_heads,
        head_dim=head_dim,
        hidden_act="silu",
        max_position_embeddings=32,
        rms_norm_eps=1e-6,
        tie_word_embeddings=True,
        rope_theta=1_000_000.0,
        rope_scaling=None,
        attention_bias=False,
        use_sliding_window=False,
        sliding_window=0,
        max_window_layers=1,
        attention_dropout=0.0,
    )
    config._attn_implementation = "eager"
    layer = Qwen3DecoderLayer(config, layer_idx=0).cpu().eval()
    set_layer_parameters(layer, generator)

    hidden_states = random_values(generator, (batch, sequence, hidden), 0.35)
    position_ids = torch.tensor([[2, 3, 4], [6, 7, 8]], dtype=torch.long)
    key_padding_mask = torch.tensor([[1, 1, 1], [1, 0, 1]], dtype=torch.uint8)
    token_ids = torch.tensor([[1, 4, 3], [0, 2, 5]], dtype=torch.long)

    embedding_weight = random_values(generator, (config.vocab_size, hidden), 0.2)
    embedding_weight_bf16 = embedding_weight.to(torch.bfloat16).to(torch.float32)
    embedding_output = F.embedding(token_ids, embedding_weight)
    embedding_output_bf16 = F.embedding(token_ids, embedding_weight_bf16)

    rms_input = random_values(generator, (2, 3, 4), 0.4)
    rms_weight = norm_scale(generator, 4)
    rms_module = Qwen3RMSNorm(4, eps=config.rms_norm_eps).cpu().eval()
    with torch.no_grad():
        rms_module.weight.copy_(rms_weight)
    rms_output = rms_module(rms_input)
    rms_input_bf16 = rms_input.to(torch.bfloat16).to(torch.float32)
    rms_weight_bf16 = rms_weight.to(torch.bfloat16).to(torch.float32)
    with torch.no_grad():
        rms_module.weight.copy_(rms_weight_bf16)
    rms_output_bf16 = rms_module(rms_input_bf16)

    hidden_shape = hidden_states.shape
    normalized = layer.input_layernorm(hidden_states)
    q_weight = layer.self_attn.q_proj.weight.detach().clone()
    k_weight = layer.self_attn.k_proj.weight.detach().clone()
    v_weight = layer.self_attn.v_proj.weight.detach().clone()
    q_projection = F.linear(normalized, q_weight)
    k_projection = F.linear(normalized, k_weight)
    v_projection = F.linear(normalized, v_weight)
    q_heads_sequence = q_projection.view(batch, sequence, query_heads, head_dim)
    k_heads_sequence = k_projection.view(batch, sequence, kv_heads, head_dim)
    v_heads_sequence = v_projection.view(batch, sequence, kv_heads, head_dim)
    q_norm = layer.self_attn.q_norm(q_heads_sequence)
    k_norm = layer.self_attn.k_norm(k_heads_sequence)

    rotary = Qwen3RotaryEmbedding(config=config).cpu().eval()
    cosine, sine = rotary(hidden_states, position_ids)
    q_heads = q_norm.transpose(1, 2)
    k_heads = k_norm.transpose(1, 2)
    q_rotated_heads, k_rotated_heads = apply_rotary_pos_emb(
        q_heads, k_heads, cosine, sine, unsqueeze_dim=1
    )
    q_rotated_sequence = q_rotated_heads.transpose(1, 2).contiguous()
    k_rotated_sequence = k_rotated_heads.transpose(1, 2).contiguous()

    repeated_key = repeat_kv(k_rotated_heads, query_heads // kv_heads)
    attention_scores = torch.matmul(
        q_rotated_heads, repeated_key.transpose(2, 3)
    ) * (head_dim ** -0.5)
    attention_mask = torch.full(
        (batch, 1, sequence, sequence),
        torch.finfo(torch.float32).min,
        dtype=torch.float32,
    )
    for batch_index in range(batch):
        for query_index in range(sequence):
            for key_index in range(sequence):
                if key_index <= query_index and bool(key_padding_mask[batch_index, key_index]):
                    attention_mask[batch_index, 0, query_index, key_index] = 0.0

    attention_output_sequence, attention_probabilities = eager_attention_forward(
        layer.self_attn,
        q_rotated_heads,
        k_rotated_heads,
        v_heads_sequence.transpose(1, 2),
        attention_mask,
        scaling=head_dim ** -0.5,
        dropout=0.0,
    )
    attention_output_heads = attention_output_sequence.transpose(1, 2).contiguous()
    attention_output_flat = attention_output_sequence.reshape(batch, sequence, -1)
    attention_projection = layer.self_attn.o_proj(attention_output_flat)
    attention_residual = hidden_states + attention_projection
    post_attention_norm = layer.post_attention_layernorm(attention_residual)
    gate_projection = layer.mlp.gate_proj(post_attention_norm)
    up_projection = layer.mlp.up_proj(post_attention_norm)
    activated_gate = F.silu(gate_projection)
    gated_hidden = activated_gate * up_projection
    mlp_output = layer.mlp.down_proj(gated_hidden)
    manual_layer_output = attention_residual + mlp_output
    official_layer_output = layer(
        hidden_states,
        attention_mask=attention_mask,
        position_ids=position_ids,
        position_embeddings=(cosine, sine),
    )[0]
    if not torch.allclose(manual_layer_output, official_layer_output, atol=1e-6, rtol=1e-6):
        raise RuntimeError("manual reference intermediates diverged from official Qwen3DecoderLayer")

    bf16_layer = Qwen3DecoderLayer(config, layer_idx=0).cpu().eval()
    with torch.no_grad():
        source_state = layer.state_dict()
        for name, parameter in bf16_layer.named_parameters():
            parameter.copy_(source_state[name].to(torch.bfloat16).to(torch.float32))
    bf16_layer_output = bf16_layer(
        hidden_states,
        attention_mask=attention_mask,
        position_ids=position_ids,
        position_embeddings=(cosine, sine),
    )[0]
    bf16_q_weight = q_weight.to(torch.bfloat16).to(torch.float32)
    bf16_q_projection = F.linear(normalized, bf16_q_weight)

    weights: list[dict[str, Any]] = [
        {"name": "model.embed_tokens.weight", **as_fixture(embedding_weight)},
        {"name": "model.norm.weight", **as_fixture(norm_scale(generator, hidden))},
    ]
    for name, parameter in layer.named_parameters():
        weights.append({
            "name": f"model.layers.0.{name}",
            **as_fixture(parameter.detach()),
        })

    fixture = {
        "provenance": {
            "reference": "Hugging Face Transformers Qwen3 official eager implementation",
            "transformers_version": transformers.__version__,
            "torch_version": torch.__version__,
            "device": "CPU; main reference math uses float32; BF16 cases are rounded to BF16 then promoted to float32 for the HF eager path; token IDs, positions, and masks are integer-valued",
            "source_tag": "v4.52.4",
            "source_revision": TRANSFORMERS_COMMIT,
            "source_files_sha256": SOURCE_SHA256,
            "generator": "tools/generate_qwen3_transformer_goldens.py",
            "generator_version": GENERATOR_VERSION,
            "seed": SEED,
            "bf16_weight_case": (
                "Each listed synthetic model weight is rounded to BF16 for the HF and "
                "Safetensors layer tests; expected layer outputs are stored as F32."
            ),
            "tolerance": {"f32_absolute": 2e-5, "f32_relative": 2e-5},
        },
        "config": {
            "model_type": "qwen3",
            "architectures": ["Qwen3ForCausalLM"],
            "hidden_size": hidden,
            "intermediate_size": intermediate,
            "num_hidden_layers": 1,
            "num_attention_heads": query_heads,
            "num_key_value_heads": kv_heads,
            "head_dim": head_dim,
            "vocab_size": config.vocab_size,
            "rms_norm_eps": config.rms_norm_eps,
            "rope_theta": config.rope_theta,
            "max_position_embeddings": config.max_position_embeddings,
            "hidden_act": config.hidden_act,
            "tie_word_embeddings": True,
            "attention_bias": False,
            "attention_dropout": 0.0,
            "use_sliding_window": False,
            "partial_rotary_factor": 1.0,
            "rope_scaling": None,
        },
        "inputs": {
            "hidden_states": as_fixture(hidden_states),
            "position_ids": {"shape": [batch, sequence], "values": [int(x) for x in position_ids.reshape(-1)]},
            "key_padding_mask": {"shape": [batch, sequence], "values": [int(x) for x in key_padding_mask.reshape(-1)]},
            "token_ids": {"shape": [2, 3], "values": [int(x) for x in token_ids.reshape(-1)]},
            "rms_norm_input": as_fixture(rms_input),
            "rms_norm_bf16_input": as_fixture(rms_input_bf16, dtype="BF16"),
            "rms_norm_bf16_weight": as_fixture(rms_weight_bf16, dtype="BF16"),
        },
        "weights": weights,
        "rms_norm_weight": as_fixture(rms_weight),
        "expected": {
            "embedding_output": as_fixture(embedding_output),
            "embedding_output_bf16": as_fixture(embedding_output_bf16),
            "rms_norm_output": as_fixture(rms_output),
            "rms_norm_bf16_output": as_fixture(rms_output_bf16),
            "input_layernorm_output": as_fixture(normalized),
            "q_projection": as_fixture(q_projection),
            "q_projection_bf16_weight": as_fixture(bf16_q_projection),
            "k_projection": as_fixture(k_projection),
            "v_projection": as_fixture(v_projection),
            "q_norm_input": as_fixture(q_heads_sequence),
            "q_norm_output": as_fixture(q_norm),
            "k_norm_input": as_fixture(k_heads_sequence),
            "k_norm_output": as_fixture(k_norm),
            "rope_cosine": as_fixture(cosine),
            "rope_sine": as_fixture(sine),
            "query_rope_input": as_fixture(q_norm),
            "key_rope_input": as_fixture(k_norm),
            "query_rope_output": as_fixture(q_rotated_sequence),
            "key_rope_output": as_fixture(k_rotated_sequence),
            "attention_scores": as_fixture(attention_scores),
            "attention_probabilities": as_fixture(attention_probabilities),
            "attention_output_heads": as_fixture(attention_output_heads),
            "attention_projection": as_fixture(attention_projection),
            "attention_residual": as_fixture(attention_residual),
            "post_attention_norm": as_fixture(post_attention_norm),
            "mlp_gate_projection": as_fixture(gate_projection),
            "mlp_up_projection": as_fixture(up_projection),
            "mlp_activated_gate": as_fixture(activated_gate),
            "mlp_gated_hidden": as_fixture(gated_hidden),
            "mlp_output": as_fixture(mlp_output),
            "decoder_layer_output": as_fixture(official_layer_output),
            "decoder_layer_output_bf16_weights": as_fixture(bf16_layer_output),
        },
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(fixture, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {path} using Transformers {transformers.__version__} at {TRANSFORMERS_COMMIT}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("neural_runtime/tests/golden/qwen3_transformer_reference.json"),
    )
    args = parser.parse_args()
    write_fixture(args.output)


if __name__ == "__main__":
    main()
