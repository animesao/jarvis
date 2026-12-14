#!/usr/bin/env python3
"""Generate an independent NumPy golden for the tiny synthetic Qwen3 model test.

Development-only. This mirrors the deterministic test fixture's parameter
formula, not an official checkpoint. It does not import the native bridge,
load model files, access the network, or write under a model path.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

GENERATOR_VERSION = "1.0.0"
REFERENCE_NUMPY_VERSION = "2.2.6"
REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
REFERENCE_CONFIG: dict[str, Any] = {
    "model_type": "qwen3",
    "hidden_size": 4,
    "intermediate_size": 6,
    "num_hidden_layers": 2,
    "num_attention_heads": 2,
    "num_key_value_heads": 1,
    "head_dim": 2,
    "vocab_size": 7,
    "rms_norm_eps": 1e-5,
    "rope_theta": 10_000.0,
    "tie_word_embeddings": True,
}
REFERENCE_TOKEN_IDS = (1, 2, 5, 3)


def validate_reference_config(
    config: dict[str, Any], token_ids: tuple[int, ...]
) -> None:
    if config.get("model_type") != "qwen3":
        raise ValueError("NumPy reference config must use model_type 'qwen3'")
    integer_fields = (
        "hidden_size",
        "intermediate_size",
        "num_hidden_layers",
        "num_attention_heads",
        "num_key_value_heads",
        "head_dim",
        "vocab_size",
    )
    for field in integer_fields:
        value = config.get(field)
        if type(value) is not int or value <= 0:
            raise ValueError(
                f"NumPy reference config field {field!r} must be a positive integer"
            )
    if config.get("tie_word_embeddings") is not True:
        raise ValueError("NumPy reference implementation requires tied word embeddings")
    if config["num_attention_heads"] % config["num_key_value_heads"] != 0:
        raise ValueError(
            "NumPy reference config query heads must be divisible by KV heads"
        )
    if config["head_dim"] % 2 != 0:
        raise ValueError(
            "NumPy reference config head_dim must be even for rotate-half RoPE"
        )
    for field in ("rms_norm_eps", "rope_theta"):
        value = config.get(field)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"NumPy reference config field {field!r} must be numeric")
        try:
            numeric_value = float(value)
        except (OverflowError, ValueError) as error:
            raise ValueError(
                f"NumPy reference config field {field!r} must fit F32"
            ) from error
        if not math.isfinite(numeric_value) or numeric_value <= 0.0:
            raise ValueError(
                f"NumPy reference config field {field!r} must be finite and positive"
            )
        float32_minimum = float(np.nextafter(np.float32(0.0), np.float32(1.0)))
        if (
            numeric_value > float(np.finfo(np.float32).max)
            or numeric_value < float32_minimum
        ):
            raise ValueError(
                f"NumPy reference config field {field!r} must be representable as F32"
            )
    if not token_ids:
        raise ValueError("NumPy reference token IDs must not be empty")
    for token_id in token_ids:
        if type(token_id) is not int or not 0 <= token_id < config["vocab_size"]:
            raise ValueError(
                "NumPy reference token IDs must be integer IDs within vocab_size"
            )


def stable_hash(text: str) -> int:
    value = 2166136261
    for character in text.encode("ascii"):
        value = ((value ^ character) * 16777619) & 0xFFFFFFFF
    return value


def make_weight(name: str, shape: tuple[int, ...], index: int) -> np.ndarray:
    element_count = math.prod(shape)
    salt = stable_hash(name) % 19
    values: list[float] = []
    for element in range(element_count):
        mixed = element * 7 + salt + index * 3
        if "norm.weight" in name:
            centered = mixed % 9 - 4
            values.append(1.0 + centered / 128.0)
        else:
            centered = mixed % 11 - 5
            values.append(centered / 32.0)
    # These deterministic binary fractions are exactly representable in F32
    # and BF16. The golden below uses the all-F32 synthetic fixture.
    return np.asarray(values, dtype=np.float32).reshape(shape)


def make_weights(config: dict[str, Any]) -> dict[str, np.ndarray]:
    hidden_size = config["hidden_size"]
    intermediate_size = config["intermediate_size"]
    vocabulary = config["vocab_size"]
    query_projection_size = config["num_attention_heads"] * config["head_dim"]
    kv_projection_size = config["num_key_value_heads"] * config["head_dim"]
    entries: list[tuple[str, tuple[int, ...]]] = [
        ("model.embed_tokens.weight", (vocabulary, hidden_size)),
        ("model.norm.weight", (hidden_size,)),
    ]
    for layer in range(config["num_hidden_layers"]):
        prefix = f"model.layers.{layer}."
        attention = prefix + "self_attn."
        mlp = prefix + "mlp."
        entries.extend(
            [
                (prefix + "input_layernorm.weight", (hidden_size,)),
                (prefix + "post_attention_layernorm.weight", (hidden_size,)),
                (
                    attention + "q_proj.weight",
                    (query_projection_size, hidden_size),
                ),
                (attention + "k_proj.weight", (kv_projection_size, hidden_size)),
                (attention + "v_proj.weight", (kv_projection_size, hidden_size)),
                (attention + "o_proj.weight", (hidden_size, query_projection_size)),
                (attention + "q_norm.weight", (config["head_dim"],)),
                (attention + "k_norm.weight", (config["head_dim"],)),
                (mlp + "gate_proj.weight", (intermediate_size, hidden_size)),
                (mlp + "up_proj.weight", (intermediate_size, hidden_size)),
                (mlp + "down_proj.weight", (hidden_size, intermediate_size)),
            ]
        )
    return {
        name: make_weight(name, shape, index)
        for index, (name, shape) in enumerate(entries)
    }


def linear(weight: np.ndarray, inputs: np.ndarray) -> np.ndarray:
    """F32 row-major linear with the same explicit scalar accumulation order."""
    output_features, input_features = weight.shape
    rows = inputs.reshape(-1, input_features)
    outputs = np.empty((rows.shape[0], output_features), dtype=np.float32)
    for row_index, row in enumerate(rows):
        for output_feature in range(output_features):
            accumulator = np.float32(0.0)
            for input_feature in range(input_features):
                product = np.float32(
                    weight[output_feature, input_feature] * row[input_feature]
                )
                accumulator = np.float32(accumulator + product)
            outputs[row_index, output_feature] = accumulator
    return outputs.reshape(*inputs.shape[:-1], output_features)


def rms_norm(inputs: np.ndarray, weight: np.ndarray, epsilon: float) -> np.ndarray:
    width = inputs.shape[-1]
    rows = inputs.reshape(-1, width)
    outputs = np.empty_like(rows, dtype=np.float32)
    epsilon_f32 = np.float32(epsilon)
    for row_index, row in enumerate(rows):
        sum_squares = 0.0
        for item in row:
            value = float(item)
            sum_squares += value * value
        mean_square = np.float32(sum_squares / width)
        mean_square_epsilon = np.float32(mean_square + epsilon_f32)
        inverse_rms = np.float32(
            np.float32(1.0) / np.sqrt(mean_square_epsilon, dtype=np.float32)
        )
        for column in range(width):
            normalized = np.float32(row[column] * inverse_rms)
            outputs[row_index, column] = np.float32(normalized * weight[column])
    return outputs.reshape(inputs.shape)


def silu(inputs: np.ndarray) -> np.ndarray:
    outputs = np.empty_like(inputs, dtype=np.float32)
    for index, raw_value in enumerate(inputs.reshape(-1)):
        value = np.float32(raw_value)
        if np.isinf(value) and value < 0.0:
            outputs.reshape(-1)[index] = np.float32(0.0)
            continue
        if value >= 0.0:
            exponential = np.float32(math.exp(-float(value)))
            sigmoid = np.float32(np.float32(1.0) / np.float32(1.0 + exponential))
        else:
            exponential = np.float32(math.exp(float(value)))
            sigmoid = np.float32(exponential / np.float32(1.0 + exponential))
        outputs.reshape(-1)[index] = np.float32(value * sigmoid)
    return outputs


def rope_in_place(
    query: np.ndarray,
    key: np.ndarray,
    positions: tuple[int, ...],
    theta: float,
) -> None:
    head_dim = query.shape[-1]
    half_dim = head_dim // 2
    theta_f32 = np.float32(theta)
    for position_index, position in enumerate(positions):
        for query_head in range(query.shape[2]):
            for frequency_index in range(half_dim):
                exponent = np.float32(
                    np.float32(2 * frequency_index) / np.float32(head_dim)
                )
                theta_power = np.float32(np.power(theta_f32, exponent))
                inverse_frequency = np.float32(np.float32(1.0) / theta_power)
                phase = np.float32(np.float32(position) * inverse_frequency)
                cosine = np.float32(math.cos(float(phase)))
                sine = np.float32(math.sin(float(phase)))
                first = query[0, position_index, query_head, frequency_index]
                second = query[
                    0, position_index, query_head, half_dim + frequency_index
                ]
                query[0, position_index, query_head, frequency_index] = np.float32(
                    np.float32(first * cosine) - np.float32(second * sine)
                )
                query[0, position_index, query_head, half_dim + frequency_index] = (
                    np.float32(np.float32(second * cosine) + np.float32(first * sine))
                )
        for key_head in range(key.shape[2]):
            for frequency_index in range(half_dim):
                exponent = np.float32(
                    np.float32(2 * frequency_index) / np.float32(head_dim)
                )
                theta_power = np.float32(np.power(theta_f32, exponent))
                inverse_frequency = np.float32(np.float32(1.0) / theta_power)
                phase = np.float32(np.float32(position) * inverse_frequency)
                cosine = np.float32(math.cos(float(phase)))
                sine = np.float32(math.sin(float(phase)))
                first = key[0, position_index, key_head, frequency_index]
                second = key[0, position_index, key_head, half_dim + frequency_index]
                key[0, position_index, key_head, frequency_index] = np.float32(
                    np.float32(first * cosine) - np.float32(second * sine)
                )
                key[0, position_index, key_head, half_dim + frequency_index] = (
                    np.float32(np.float32(second * cosine) + np.float32(first * sine))
                )


def grouped_query_attention(
    query: np.ndarray,
    key: np.ndarray,
    value: np.ndarray,
    positions: tuple[int, ...],
) -> np.ndarray:
    batch, query_heads, query_length, head_dim = query.shape
    key_heads = key.shape[1]
    key_length = key.shape[2]
    group_size = query_heads // key_heads
    scale = np.float32(np.float32(1.0) / np.sqrt(np.float32(head_dim)))
    output = np.zeros((batch, query_heads, query_length, head_dim), dtype=np.float32)

    for batch_index in range(batch):
        for query_head in range(query_heads):
            kv_head = query_head // group_size
            for query_position in range(query_length):
                scores = np.empty((key_length,), dtype=np.float32)
                for key_position in range(key_length):
                    dot = np.float32(0.0)
                    for dimension in range(head_dim):
                        product = np.float32(
                            query[batch_index, query_head, query_position, dimension]
                            * key[batch_index, kv_head, key_position, dimension]
                        )
                        dot = np.float32(dot + product)
                    scores[key_position] = np.float32(dot * scale)

                allowed = [
                    key_position
                    for key_position in range(key_length)
                    if positions[key_position] <= positions[query_position]
                ]
                maximum = max(float(scores[index]) for index in allowed)
                exponentials = {
                    index: math.exp(float(scores[index]) - maximum) for index in allowed
                }
                denominator = sum(exponentials.values())
                probabilities = {
                    index: np.float32(exponential / denominator)
                    for index, exponential in exponentials.items()
                }
                for dimension in range(head_dim):
                    accumulator = np.float32(0.0)
                    for key_position in allowed:
                        product = np.float32(
                            probabilities[key_position]
                            * value[batch_index, kv_head, key_position, dimension]
                        )
                        accumulator = np.float32(accumulator + product)
                    output[batch_index, query_head, query_position, dimension] = (
                        accumulator
                    )
    return output


def reference_forward(
    token_ids: tuple[int, ...],
    weights: dict[str, np.ndarray],
    config: dict[str, Any],
) -> np.ndarray:
    batch = 1
    sequence = len(token_ids)
    hidden_size = config["hidden_size"]
    query_heads = config["num_attention_heads"]
    kv_heads = config["num_key_value_heads"]
    head_dim = config["head_dim"]
    epsilon = np.float32(config["rms_norm_eps"])
    rope_theta = float(config["rope_theta"])
    positions = tuple(range(sequence))

    embeddings = weights["model.embed_tokens.weight"]
    hidden = (
        embeddings[np.asarray(token_ids, dtype=np.intp)]
        .reshape(batch, sequence, hidden_size)
        .copy()
    )

    for layer_index in range(config["num_hidden_layers"]):
        prefix = f"model.layers.{layer_index}."
        attention_prefix = prefix + "self_attn."
        mlp_prefix = prefix + "mlp."
        normalized = rms_norm(
            hidden, weights[prefix + "input_layernorm.weight"], epsilon
        )
        query = linear(weights[attention_prefix + "q_proj.weight"], normalized).reshape(
            batch, sequence, query_heads, head_dim
        )
        key = linear(weights[attention_prefix + "k_proj.weight"], normalized).reshape(
            batch, sequence, kv_heads, head_dim
        )
        value = linear(weights[attention_prefix + "v_proj.weight"], normalized).reshape(
            batch, sequence, kv_heads, head_dim
        )
        query = rms_norm(query, weights[attention_prefix + "q_norm.weight"], epsilon)
        key = rms_norm(key, weights[attention_prefix + "k_norm.weight"], epsilon)
        rope_in_place(query, key, positions, rope_theta)

        attended = grouped_query_attention(
            query.transpose(0, 2, 1, 3),
            key.transpose(0, 2, 1, 3),
            value.transpose(0, 2, 1, 3),
            positions,
        )
        attention_sequence = attended.transpose(0, 2, 1, 3).copy()
        flattened_attention = attention_sequence.reshape(
            batch, sequence, query_heads * head_dim
        )
        projected_attention = linear(
            weights[attention_prefix + "o_proj.weight"], flattened_attention
        )
        attention_residual = np.add(hidden, projected_attention, dtype=np.float32)

        post_normalized = rms_norm(
            attention_residual,
            weights[prefix + "post_attention_layernorm.weight"],
            epsilon,
        )
        gate = linear(weights[mlp_prefix + "gate_proj.weight"], post_normalized)
        up = linear(weights[mlp_prefix + "up_proj.weight"], post_normalized)
        activated_gate = silu(gate)
        gated = np.multiply(activated_gate, up, dtype=np.float32)
        feed_forward = linear(weights[mlp_prefix + "down_proj.weight"], gated)
        hidden = np.add(attention_residual, feed_forward, dtype=np.float32)

    final_normalized = rms_norm(hidden, weights["model.norm.weight"], epsilon)
    return linear(embeddings, final_normalized)


def tensor_spec(values: np.ndarray) -> dict[str, Any]:
    contiguous = np.asarray(values, dtype=np.float32, order="C")
    return {
        "shape": list(contiguous.shape),
        "dtype": "F32",
        "values": [float(value) for value in contiguous.reshape(-1)],
    }


def build_fixture() -> dict[str, Any]:
    config = dict(REFERENCE_CONFIG)
    token_ids = REFERENCE_TOKEN_IDS
    validate_reference_config(config, token_ids)
    weights = make_weights(config)
    logits = reference_forward(token_ids, weights, config)
    return {
        "provenance": {
            "reference": "Independent NumPy scalar implementation of a two-layer synthetic Qwen3 forward pass",
            "generator": "tools/generate_qwen3_numpy_model_golden.py",
            "generator_version": GENERATOR_VERSION,
            "numpy_version": np.__version__,
            "fixture_kind": "synthetic-only; not derived from an official checkpoint",
            "weight_formula": "FNV-1a(name) and stable element index, using exactly representable binary fractions",
            "float32_tolerance": {
                "absolute": 2e-5,
                "relative": 2e-5,
            },
        },
        "config": config,
        "input_token_ids": {
            "shape": [1, len(token_ids)],
            "values": list(token_ids),
        },
        "expected_logits": tensor_spec(logits),
    }


def is_model_asset_path(output_path: Path) -> bool:
    model_root = REPOSITORY_ROOT / "models"
    candidates = (
        (output_path.expanduser().absolute(), model_root.absolute()),
        (output_path.expanduser().resolve(), model_root.resolve()),
    )
    for output_candidate, model_candidate in candidates:
        try:
            output_candidate.relative_to(model_candidate)
        except ValueError:
            continue
        return True
    return False


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=REPOSITORY_ROOT
        / "neural_runtime/tests/golden/qwen3_full_model_numpy_reference.json",
    )
    args = parser.parse_args()
    if np.__version__ != REFERENCE_NUMPY_VERSION:
        parser.error(
            "reference fixture generation is pinned to NumPy "
            f"{REFERENCE_NUMPY_VERSION}; found {np.__version__}"
        )
    if is_model_asset_path(args.output):
        parser.error(
            "refusing to write synthetic NumPy data under the repository models/ path"
        )
    fixture = build_fixture()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(fixture, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"Wrote {args.output} using NumPy {np.__version__}; fixture is synthetic-only"
    )


if __name__ == "__main__":
    main()
