#!/usr/bin/env python3
"""Measure H4 runtime stages using a deterministic, test-only tiny Qwen3 model.

No model or tokenizer is downloaded. All timings include the scope named in the
result key; this script does not extrapolate to a production checkpoint.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import platform
import statistics
import struct
import sys
import tempfile
import time
from pathlib import Path
from typing import Callable

_REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(_REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPOSITORY_ROOT))

from neural_runtime.bridge import ExperimentalNativeRuntime  # noqa: E402


_HIDDEN = 16
_INTERMEDIATE = 24
_LAYERS = 2
_VOCAB = 64
_CONTEXT = 32
_PROMPT = [1, 2, 3, 4]
_NEW_TOKENS = 6


def _synthetic_tensors() -> list[tuple[str, list[int], float]]:
    tensors: list[tuple[str, list[int], float]] = [
        ("model.embed_tokens.weight", [_VOCAB, _HIDDEN], 0.0),
        ("model.norm.weight", [_HIDDEN], 1.0),
    ]
    for layer in range(_LAYERS):
        prefix = f"model.layers.{layer}."
        attention = prefix + "self_attn."
        mlp = prefix + "mlp."
        tensors.extend(
            [
                (prefix + "input_layernorm.weight", [_HIDDEN], 1.0),
                (prefix + "post_attention_layernorm.weight", [_HIDDEN], 1.0),
                (attention + "q_proj.weight", [_HIDDEN, _HIDDEN], 0.0),
                (attention + "k_proj.weight", [_HIDDEN // 2, _HIDDEN], 0.0),
                (attention + "v_proj.weight", [_HIDDEN // 2, _HIDDEN], 0.0),
                (attention + "o_proj.weight", [_HIDDEN, _HIDDEN], 0.0),
                (attention + "q_norm.weight", [_HIDDEN // 2], 1.0),
                (attention + "k_norm.weight", [_HIDDEN // 2], 1.0),
                (mlp + "gate_proj.weight", [_INTERMEDIATE, _HIDDEN], 0.0),
                (mlp + "up_proj.weight", [_INTERMEDIATE, _HIDDEN], 0.0),
                (mlp + "down_proj.weight", [_HIDDEN, _INTERMEDIATE], 0.0),
            ]
        )
    tensors.append(("lm_head.weight", [_VOCAB, _HIDDEN], 0.0))
    return tensors


def _write_synthetic_model(directory: Path) -> None:
    config = {
        "model_type": "qwen3",
        "architectures": ["Qwen3ForCausalLM"],
        "hidden_size": _HIDDEN,
        "intermediate_size": _INTERMEDIATE,
        "num_hidden_layers": _LAYERS,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": _HIDDEN // 2,
        "vocab_size": _VOCAB,
        "rms_norm_eps": 0.00001,
        "rope_theta": 10000.0,
        "max_position_embeddings": _CONTEXT,
        "hidden_act": "silu",
        "tie_word_embeddings": False,
        "attention_bias": False,
        "attention_dropout": 0.0,
        "use_sliding_window": False,
        "partial_rotary_factor": 1.0,
        "rope_scaling": None,
    }
    (directory / "config.json").write_text(
        json.dumps(config, separators=(",", ":")), encoding="utf-8"
    )

    header: dict[str, object] = {}
    payload = bytearray()
    for name, shape, value in _synthetic_tensors():
        begin = len(payload)
        count = math.prod(shape)
        payload.extend(struct.pack("<f", value) * count)
        header[name] = {
            "dtype": "F32",
            "shape": shape,
            "data_offsets": [begin, len(payload)],
        }
    encoded = json.dumps(header, separators=(",", ":")).encode("utf-8")
    encoded += b" " * (-len(encoded) % 8)
    (directory / "model.safetensors").write_bytes(
        struct.pack("<Q", len(encoded)) + encoded + payload
    )


def _median_ms(function: Callable[[], object], samples: int, warmups: int = 2) -> float:
    for _ in range(warmups):
        function()
    values: list[float] = []
    for _ in range(samples):
        started = time.perf_counter_ns()
        function()
        values.append((time.perf_counter_ns() - started) / 1_000_000.0)
    return statistics.median(values)


def _median_operation_ms(
    setup: Callable[[], object],
    operation: Callable[[], object],
    samples: int,
    warmups: int = 2,
) -> float:
    for _ in range(warmups):
        setup()
        operation()
    values: list[float] = []
    for _ in range(samples):
        setup()
        started = time.perf_counter_ns()
        operation()
        values.append((time.perf_counter_ns() - started) / 1_000_000.0)
    return statistics.median(values)


def _median_per_call_ns(
    function: Callable[[], object], samples: int, calls_per_sample: int
) -> float:
    for _ in range(2):
        for _ in range(calls_per_sample):
            function()
    values: list[float] = []
    for _ in range(samples):
        started = time.perf_counter_ns()
        for _ in range(calls_per_sample):
            function()
        values.append((time.perf_counter_ns() - started) / calls_per_sample)
    return statistics.median(values)


def _runtime_initialization(library: Path, samples: int) -> float:
    def create_and_close() -> None:
        runtime = ExperimentalNativeRuntime(library)
        runtime.close()

    return _median_ms(create_and_close, samples)


def _model_load(library: Path, model_dir: Path, samples: int) -> float:
    def load_and_close() -> None:
        runtime = ExperimentalNativeRuntime(library)
        try:
            model = runtime.load_model(model_dir)
            model.close()
        finally:
            runtime.close()

    return _median_ms(load_and_close, samples)


def _generation_once(model, prompt: list[int], maximum: int) -> None:
    with model.begin_generation(prompt, maximum) as generation:
        emitted = list(generation)
    if len(emitted) != maximum:
        raise RuntimeError(f"expected {maximum} synthetic tokens, got {len(emitted)}")


def run(library: Path, samples: int, bridge_calls: int) -> dict[str, object]:
    with tempfile.TemporaryDirectory(prefix="jarvis_h4_benchmark_") as temporary:
        model_dir = Path(temporary) / "synthetic-qwen3"
        model_dir.mkdir()
        _write_synthetic_model(model_dir)

        runtime_init_ms = _runtime_initialization(library, samples)
        model_load_ms = _model_load(library, model_dir, samples)

        runtime = ExperimentalNativeRuntime(library)
        try:
            model = runtime.load_model(model_dir)
            baseline_memory = int(model.status["memory_used_bytes"])

            session_create_ms = _median_ms(
                lambda: model.create_session().close(), samples * 3
            )
            session = model.create_session()
            prefill_logit_count = len(_PROMPT) * _VOCAB

            def reset_session() -> None:
                session.reset()

            def run_prefill() -> None:
                logits = session.forward(_PROMPT)
                if len(logits) != prefill_logit_count:
                    raise RuntimeError(
                        "synthetic prompt forward returned malformed logits"
                    )

            prompt_forward_ms = _median_operation_ms(
                reset_session, run_prefill, samples * 3
            )

            def prepare_cached_step() -> None:
                session.reset()
                session.forward(_PROMPT)

            def run_cached_step() -> None:
                logits = session.forward([5])
                if len(logits) != _VOCAB:
                    raise RuntimeError("cached token forward returned malformed logits")

            cached_token_ms = _median_operation_ms(
                prepare_cached_step, run_cached_step, samples * 3
            )
            session.reset()
            session.forward(_PROMPT)
            cache_memory = int(model.status["memory_used_bytes"])
            session.reset()
            memory_after_session_reset = int(model.status["memory_used_bytes"])
            session.close()

            zero_token_lifecycle_ms = _median_ms(
                lambda: _zero_token_generation(model), samples * 3
            )
            incremental_generation_ms = _median_ms(
                lambda: _generation_once(model, _PROMPT, _NEW_TOKENS), samples
            )
            memory_after_generation = int(model.status["memory_used_bytes"])

            library_handle = ctypes.CDLL(str(library))
            library_handle.jarvis_get_inference_api_version.restype = ctypes.c_uint32
            abi_version = library_handle.jarvis_get_inference_api_version
            raw_ffi_call_ns = _median_per_call_ns(abi_version, samples, bridge_calls)
            capabilities_query_ms = _median_ms(
                lambda: runtime.capabilities, samples * 3
            )
            runtime_status_query_ms = _median_ms(lambda: runtime.status, samples * 3)
            final_status = runtime.status
            model_status = model.status
            return {
                "scope": "deterministic test-only synthetic Qwen3 checkpoint; no production inference claim",
                "synthetic_model": {
                    "hidden_size": _HIDDEN,
                    "intermediate_size": _INTERMEDIATE,
                    "layers": _LAYERS,
                    "vocab_size": _VOCAB,
                    "context_limit": _CONTEXT,
                    "weight_dtype": "F32",
                    "all_projection_weights_zero": True,
                },
                "environment": {
                    "python": sys.version.split()[0],
                    "platform": platform.platform(),
                    "library": str(library),
                    "samples": samples,
                    "ctypes_calls_per_sample": bridge_calls,
                },
                "median_timings": {
                    "runtime_create_and_close_ms": runtime_init_ms,
                    "checkpoint_model_load_ms": model_load_ms,
                    "session_create_and_close_ms": session_create_ms,
                    "prompt_prefill_forward_through_python_bridge_ms": prompt_forward_ms,
                    "cached_single_token_forward_through_python_bridge_ms": cached_token_ms,
                    "zero_token_generation_lifecycle_no_forward_ms": zero_token_lifecycle_ms,
                    "six_token_incremental_generation_end_to_end_ms": incremental_generation_ms,
                    "raw_ctypes_version_call_ns": raw_ffi_call_ns,
                    "bridge_capabilities_json_query_ms": capabilities_query_ms,
                    "bridge_runtime_status_json_query_ms": runtime_status_query_ms,
                },
                "accounted_tensor_memory_bytes": {
                    "model_weights_current": baseline_memory,
                    "session_prefill_current": cache_memory,
                    "session_reset_current": memory_after_session_reset,
                    "generation_terminal_current": memory_after_generation,
                    "manager_peak_high_water": int(
                        final_status["memory_peak_used_bytes"]
                    ),
                    "allocation_failures": int(final_status["allocation_failures"]),
                    "open_session_handles": int(final_status["open_session_handles"]),
                    "generation_handles": int(final_status["generation_handles"]),
                    "active_generations": int(final_status["active_generations"]),
                    "model_status_peak": int(model_status["memory_peak_used_bytes"]),
                },
                "readiness_gates": {
                    "tokenizer_ready": bool(final_status["tokenizer_ready"]),
                    "text_generation_ready": bool(
                        final_status["text_generation_ready"]
                    ),
                    "official_checkpoint_validated": bool(
                        final_status["official_checkpoint_validated"]
                    ),
                },
            }
        finally:
            runtime.close()


def _zero_token_generation(model) -> None:
    with model.begin_generation([1], 0) as generation:
        try:
            next(generation)
        except StopIteration:
            return
        raise RuntimeError("zero-token generation unexpectedly emitted a token")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--library", required=True, type=Path, help="built native shared library"
    )
    parser.add_argument(
        "--samples", type=int, default=9, help="median samples per measurement"
    )
    parser.add_argument(
        "--bridge-calls",
        type=int,
        default=10000,
        help="raw ctypes calls per timing sample",
    )
    arguments = parser.parse_args()
    if arguments.samples < 3:
        parser.error("--samples must be at least 3")
    if arguments.bridge_calls < 100:
        parser.error("--bridge-calls must be at least 100")
    library = arguments.library.expanduser().resolve()
    if not library.is_file():
        parser.error(f"native library does not exist: {library}")
    print(json.dumps(run(library, arguments.samples, arguments.bridge_calls), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
