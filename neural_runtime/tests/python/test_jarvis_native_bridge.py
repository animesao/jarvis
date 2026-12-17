from __future__ import annotations

import json
import os
import struct
import tempfile
import threading
import unittest
from pathlib import Path

from ai_backends.contracts import BackendError, ErrorCategory
from ai_backends.native_backend import NativeBackendAdapter
from neural_runtime.bridge import (
    ExperimentalNativeRuntime,
    NativeContextOverflowError,
    NativeGenerationCancelledError,
    NativeHandleExpiredError,
    NativeInvalidUtf8Error,
    NativeModelAlreadyLoadedError,
    NativeModelLoadError,
    NativeOperationInProgressError,
    NativeOutOfMemoryError,
    NativeTokenizerLoadError,
    NativeOutOfRangeError,
)


def _synthetic_model(directory: Path, vocab_size: int = 5) -> None:
    """Write a tiny test-only Qwen3 Safetensors checkpoint, never app weights."""
    config = {
        "model_type": "qwen3",
        "architectures": ["Qwen3ForCausalLM"],
        "hidden_size": 4,
        "intermediate_size": 6,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 2,
        "vocab_size": vocab_size,
        "rms_norm_eps": 0.00001,
        "rope_theta": 10000.0,
        "max_position_embeddings": 8,
        "hidden_act": "silu",
        "tie_word_embeddings": False,
        "attention_bias": False,
        "attention_dropout": 0.0,
        "use_sliding_window": False,
        "partial_rotary_factor": 1.0,
        "rope_scaling": None,
    }
    (directory / "config.json").write_text(json.dumps(config), encoding="utf-8")

    tensors: list[tuple[str, list[int], float]] = [
        ("model.embed_tokens.weight", [vocab_size, 4], 0.0),
        ("model.norm.weight", [4], 1.0),
        ("model.layers.0.input_layernorm.weight", [4], 1.0),
        ("model.layers.0.post_attention_layernorm.weight", [4], 1.0),
        ("model.layers.0.self_attn.q_proj.weight", [4, 4], 0.0),
        ("model.layers.0.self_attn.k_proj.weight", [2, 4], 0.0),
        ("model.layers.0.self_attn.v_proj.weight", [2, 4], 0.0),
        ("model.layers.0.self_attn.o_proj.weight", [4, 4], 0.0),
        ("model.layers.0.self_attn.q_norm.weight", [2], 1.0),
        ("model.layers.0.self_attn.k_norm.weight", [2], 1.0),
        ("model.layers.0.mlp.gate_proj.weight", [6, 4], 0.0),
        ("model.layers.0.mlp.up_proj.weight", [6, 4], 0.0),
        ("model.layers.0.mlp.down_proj.weight", [4, 6], 0.0),
        ("lm_head.weight", [vocab_size, 4], 0.0),
    ]
    header: dict[str, object] = {}
    payload = bytearray()
    for name, shape, value in tensors:
        begin = len(payload)
        count = 1
        for dimension in shape:
            count *= dimension
        payload.extend(struct.pack("<f", value) * count)
        header[name] = {
            "dtype": "F32",
            "shape": shape,
            "data_offsets": [begin, len(payload)],
        }
    encoded_header = json.dumps(header, separators=(",", ":")).encode("utf-8")
    encoded_header += b" " * (-len(encoded_header) % 8)
    (directory / "model.safetensors").write_bytes(
        struct.pack("<Q", len(encoded_header)) + encoded_header + payload
    )


@unittest.skipUnless(
    os.environ.get("JARVIS_NATIVE_LIBRARY"),
    "CTest supplies the just-built native library path",
)
class NativeBridgeTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory(prefix="jarvis_native_bridge_")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.model_dir = self.root / "synthetic-model"
        self.model_dir.mkdir()
        _synthetic_model(self.model_dir)
        self.runtime = ExperimentalNativeRuntime()
        self.addCleanup(self.runtime.close)

    def test_capabilities_load_validation_config_and_exception_conversion(self) -> None:
        capabilities = self.runtime.capabilities
        self.assertEqual(capabilities["inference_api_version"], 1)
        self.assertTrue(capabilities["token_id_forward"])
        self.assertTrue(capabilities["independent_session_kv_cache"])
        self.assertTrue(capabilities["token_id_streaming"])
        self.assertTrue(capabilities["generation_cancellation"])
        self.assertTrue(capabilities["generation_poll_operations_serialized"])
        self.assertTrue(capabilities["generation_cancel_thread_safe"])
        self.assertTrue(capabilities["concurrent_independent_sessions"])
        self.assertTrue(capabilities["tokenizer_integration"])
        self.assertTrue(capabilities["tokenizer_assets_verified_at_load"])
        self.assertTrue(capabilities["chat_template_rendering"])
        self.assertTrue(capabilities["text_generation_api"])
        self.assertTrue(capabilities["text_streaming_api"])
        self.assertTrue(capabilities["text_stop_sequences"])
        self.assertFalse(capabilities["text_generation"])
        self.assertFalse(capabilities["tokenizer_assets_provenance_verified"])
        self.assertFalse(capabilities["official_qwen3_0_6b_checkpoint_validated"])
        self.assertFalse(self.runtime.status["tokenizer_assets_provenance_verified"])
        self.assertFalse(self.runtime.status["model_loaded"])

        with self.assertRaises(NativeModelLoadError):
            self.runtime.load_model(self.root / "not-a-model")
        self.assertFalse(self.runtime.status["model_loaded"])
        self.assertIn("model path", self.runtime.last_error)
        self.runtime.clear_error()

        model = self.runtime.load_model(self.model_dir)
        self.assertTrue(self.runtime.status["model_loaded"])
        self.assertFalse(self.runtime.status["tokenizer_assets_provenance_verified"])
        self.assertFalse(self.runtime.status["official_checkpoint_validated"])
        self.assertFalse(self.runtime.status["text_generation_ready"])
        self.assertEqual(model.status["state"], "ready")
        self.assertFalse(model.status["production_model_validated"])
        self.assertFalse(model.status["tokenizer_assets_provenance_verified"])
        self.assertFalse(model.status["text_generation_ready"])
        self.assertEqual(model.config.hidden_size, 4)
        self.assertEqual(model.config.num_hidden_layers, 1)
        self.assertEqual(model.config.vocab_size, 5)
        with self.assertRaises(NativeModelAlreadyLoadedError):
            self.runtime.load_model(self.model_dir)

    def test_trust_flags_are_closed_for_a_fresh_runtime(self) -> None:
        self.runtime.close()
        restarted_runtime = ExperimentalNativeRuntime()
        self.addCleanup(restarted_runtime.close)

        capabilities = restarted_runtime.capabilities
        self.assertFalse(capabilities["tokenizer_assets_provenance_verified"])
        self.assertFalse(capabilities["official_qwen3_0_6b_checkpoint_validated"])
        self.assertFalse(
            restarted_runtime.status["tokenizer_assets_provenance_verified"]
        )
        self.assertFalse(restarted_runtime.status["official_checkpoint_validated"])
        self.assertFalse(restarted_runtime.status["text_generation_ready"])

    def test_pinned_tokenizer_chat_and_synthetic_text_streaming(self) -> None:
        asset_directory = os.environ.get("JARVIS_QWEN3_TOKENIZER_ASSET_DIR")
        if not asset_directory or not all(
            (Path(asset_directory) / name).is_file()
            for name in (
                "tokenizer.json",
                "tokenizer_config.json",
                "vocab.json",
                "merges.txt",
            )
        ):
            self.skipTest("local pinned tokenizer assets were not installed")
        self.assertTrue(self.runtime.tokenizer_api_available)
        self.assertTrue(self.runtime.text_generation_api_available)
        with self.assertRaises(ValueError):
            self.runtime.load_tokenizer("invalid\0asset-path")
        if os.name == "posix":
            # A literal backslash followed by zero is a valid POSIX filename;
            # only an actual NUL byte must be rejected before the C ABI call.
            with self.assertRaises(NativeTokenizerLoadError):
                self.runtime.load_tokenizer(str(self.root / r"missing\0assets"))

        tokenizer = self.runtime.load_tokenizer(asset_directory)
        self.addCleanup(tokenizer.close)
        self.assertTrue(self.runtime.status["tokenizer_ready"])
        self.assertFalse(self.runtime.status["tokenizer_assets_provenance_verified"])
        self.assertFalse(self.runtime.status["official_checkpoint_validated"])
        self.assertFalse(self.runtime.status["text_generation_ready"])
        info = tokenizer.info
        self.assertEqual(info["base_vocab_size"], 151643)
        self.assertEqual(info["vocab_size"], 151669)
        self.assertEqual(info["model_max_length"], 131072)
        self.assertTrue(info["has_eos_token"])

        sample = "Hello, world!"
        token_ids = tokenizer.encode(sample)
        self.assertGreater(len(token_ids), 0)
        self.assertEqual(tokenizer.decode(token_ids), sample)
        self.assertEqual(
            tokenizer.render_chat([{"role": "user", "content": "hi"}]),
            "<|im_start|>user\nhi<|im_end|>\n",
        )
        self.assertEqual(
            tokenizer.render_chat(
                [{"role": "user", "content": "hi"}],
                add_generation_prompt=True,
            ),
            "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n",
        )
        with self.assertRaises(NativeInvalidUtf8Error):
            tokenizer.encode("\ud800")
        with self.assertRaises(ValueError):
            tokenizer.render_chat(
                [{"role": "assistant", "content": "tool", "tool_calls": []}]
            )

        wide_model_dir = self.root / "wide-synthetic-model"
        wide_model_dir.mkdir()
        _synthetic_model(wide_model_dir, vocab_size=151669)
        model = self.runtime.load_model(wide_model_dir)
        self.addCleanup(model.close)
        self.assertFalse(model.status["tokenizer_assets_provenance_verified"])
        generation = model.begin_text_generation(tokenizer, "!", 100)
        self.assertEqual(list(generation), ["!"] * 7)
        final_status = generation.status
        self.assertEqual(final_status["state"], "partial")
        self.assertEqual(final_status["stop_reason"], "context_exhausted")
        self.assertEqual(final_status["requested_max_new_tokens"], 100)
        self.assertEqual(final_status["effective_max_new_tokens"], 7)
        self.assertEqual(final_status["generated_token_count"], 7)
        self.assertEqual(final_status["context_used"], 8)
        self.assertFalse(self.runtime.status["text_generation_ready"])
        self.assertEqual(self.runtime.status["active_text_generations"], 0)

        stopped = model.begin_text_generation(
            tokenizer, "!", 100, stop_sequences=("!!",)
        )
        self.assertEqual(list(stopped), [])
        self.assertEqual(stopped.status["state"], "completed")
        self.assertEqual(stopped.status["stop_reason"], "stop_sequence")
        self.assertEqual(stopped.status["generated_token_count"], 2)
        self.assertFalse(stopped.status["cancellation_requested"])
        self.assertEqual(self.runtime.status["active_generations"], 0)
        self.assertEqual(self.runtime.status["active_text_generations"], 0)

        incomplete_stop = model.begin_text_generation(
            tokenizer, "!", 100, stop_sequences=("!!!!!!!!!",)
        )
        self.assertEqual("".join(incomplete_stop), "!" * 7)
        self.assertEqual(incomplete_stop.status["state"], "partial")
        self.assertEqual(incomplete_stop.status["stop_reason"], "context_exhausted")

        with self.assertRaises(ValueError):
            model.begin_text_generation(tokenizer, "!", 1, stop_sequences=("",))
        with self.assertRaises(TypeError):
            model.begin_text_generation(tokenizer, "!", 1, stop_sequences="END")
        with self.assertRaises(ValueError):
            model.begin_text_generation(
                tokenizer, "!", 1, stop_sequences=("bad\x00stop",)
            )

        empty = model.begin_text_generation(tokenizer, "!", 0)
        self.assertEqual(list(empty), [])
        self.assertEqual(empty.status["state"], "completed")

        cancelled = model.begin_text_generation(tokenizer, "!", 3)
        self.assertTrue(cancelled.cancel())
        with self.assertRaises(NativeGenerationCancelledError):
            next(cancelled)
        self.assertEqual(cancelled.status["state"], "cancelled")

        with self.assertRaises(NativeContextOverflowError):
            model.begin_text_generation(tokenizer, "123456789", 1)

        retained = model.begin_text_generation(tokenizer, "!", 1)
        tokenizer.close()
        self.assertEqual(next(retained), "!")
        with self.assertRaises(StopIteration):
            next(retained)

    def test_logits_sessions_are_isolated_reset_and_greedy_ids_are_stateless(
        self,
    ) -> None:
        model = self.runtime.load_model(self.model_dir)
        first = model.create_session()
        second = model.create_session()
        batched = model.create_session(batch_size=2)

        logits = first.forward([1, 2])
        self.assertEqual(logits.shape, (1, 2, 5))
        self.assertEqual(len(logits.values), 10)
        self.assertTrue(all(value == 0.0 for value in logits.values))
        self.assertEqual(first.sequence_length, 2)
        self.assertEqual(second.sequence_length, 0)

        second_logits = second.forward([[3, 4]])
        self.assertEqual(second_logits.shape, (1, 2, 5))
        self.assertEqual(second.sequence_length, 2)
        self.assertEqual(first.sequence_length, 2)

        batch_logits = batched.forward([[1], [2]])
        self.assertEqual(batch_logits.shape, (2, 1, 5))
        self.assertEqual(batched.sequence_length, 1)

        with self.assertRaises(NativeOutOfRangeError):
            first.forward([5])
        self.assertEqual(first.sequence_length, 2)

        first.reset()
        self.assertEqual(first.sequence_length, 0)
        self.assertEqual(second.sequence_length, 2)
        self.assertEqual(model.generate_greedy([1, 2], 3, eos_token_id=0), [0])
        self.assertEqual(first.sequence_length, 0)
        self.assertEqual(second.sequence_length, 2)
        with self.assertRaises(NativeOutOfRangeError):
            model.generate_greedy([1] * 8, 1)

    def test_application_adapter_uses_h2_token_ids_without_claiming_text_readiness(
        self,
    ) -> None:
        adapter = NativeBackendAdapter({"native_model_path": str(self.model_dir)})
        self.addCleanup(adapter.close)
        adapter.initialize()
        self.assertTrue(adapter.status(selected=True).initialized)
        self.assertFalse(adapter.status().runtime_diagnostics["model_loaded"])
        self.assertFalse(adapter.status().text_generation_ready)
        self.assertFalse(
            adapter.status().capabilities["tokenizer_assets_provenance_verified"]
        )
        self.assertFalse(adapter.status().model_ready)

        with self.assertRaises(BackendError) as text_error:
            adapter.generate_reply(
                [{"role": "user", "content": "hello"}], "en", "web-tab"
            )
        self.assertEqual(text_error.exception.category, ErrorCategory.MODEL_NOT_READY)
        self.assertFalse(adapter._runtime.status["model_loaded"])

        first = adapter.forward_token_ids("web-tab-a", [1, 2])
        second = adapter.forward_token_ids("web-tab-b", [3])
        self.assertEqual(first.shape, (1, 2, 5))
        self.assertEqual(second.shape, (1, 1, 5))
        self.assertEqual(adapter.session_length("web-tab-a"), 2)
        self.assertEqual(adapter.session_length("web-tab-b"), 1)
        self.assertEqual(adapter.generate_token_ids([1], 2), [0, 0])
        self.assertTrue(adapter.status().token_id_inference_ready)
        self.assertFalse(adapter.status().text_generation_ready)
        self.assertEqual(adapter.status().model_state, "structurally_loaded_unverified")

        adapter.reset_conversation("web-tab-a")
        self.assertEqual(adapter.session_length("web-tab-a"), 0)
        adapter.close_conversation("web-tab-a")
        self.assertIsNone(adapter.session_length("web-tab-a"))
        self.assertEqual(adapter.session_length("web-tab-b"), 1)

    def test_incremental_generation_eos_zero_tokens_status_and_memory_release(
        self,
    ) -> None:
        model = self.runtime.load_model(self.model_dir)
        weights_bytes = int(model.status["memory_used_bytes"])

        generation = model.begin_generation([1, 2], 3)
        self.assertEqual(generation.state, "ready")
        self.assertEqual(generation.status["context_used"], 2)
        for index in range(3):
            self.assertEqual(next(generation), 0)
            self.assertEqual(generation.generated_token_count, index + 1)
            self.assertEqual(generation.status["context_used"], 3 + index)
        self.assertEqual(generation.state, "completed")
        with self.assertRaises(StopIteration):
            next(generation)
        self.assertEqual(generation.status["state"], "completed")
        self.assertEqual(int(model.status["memory_used_bytes"]), weights_bytes)

        eos_generation = model.begin_generation([1], 3, eos_token_id=0)
        self.assertEqual(next(eos_generation), 0)
        self.assertEqual(eos_generation.state, "completed")
        with self.assertRaises(StopIteration):
            next(eos_generation)

        empty_generation = model.begin_generation([1], 0)
        self.assertEqual(empty_generation.state, "completed")
        with self.assertRaises(StopIteration):
            next(empty_generation)
        runtime_status = self.runtime.status
        self.assertEqual(runtime_status["active_generations"], 0)
        self.assertEqual(runtime_status["generation_handles"], 0)
        self.assertFalse(runtime_status["text_generation_ready"])

    def test_incremental_cancellation_is_request_local_and_releases_cache(self) -> None:
        model = self.runtime.load_model(self.model_dir)
        weights_bytes = int(model.status["memory_used_bytes"])
        first = model.begin_generation([1], 3)
        second = model.begin_generation([2], 3)
        self.assertEqual(next(first), 0)
        self.assertEqual(next(second), 0)

        self.assertTrue(first.cancel())
        with self.assertRaises(NativeGenerationCancelledError):
            next(first)
        self.assertEqual(first.status["state"], "cancelled")
        self.assertEqual(first.generated_token_count, 1)
        self.assertEqual(next(second), 0)
        second.close()
        self.assertEqual(second.status["state"], "cancelled")
        self.assertEqual(int(model.status["memory_used_bytes"]), weights_bytes)
        self.assertEqual(self.runtime.status["active_generations"], 0)
        self.assertEqual(self.runtime.status["generation_handles"], 0)

    def test_native_adapter_scopes_stream_cancellation_and_conversation_reset(
        self,
    ) -> None:
        adapter = NativeBackendAdapter({"native_model_path": str(self.model_dir)})
        self.addCleanup(adapter.close)
        adapter.initialize()
        first = adapter.stream_token_ids(
            "request-a", [1], 3, conversation_id="conversation-a"
        )
        second = adapter.stream_token_ids(
            "request-b", [2], 3, conversation_id="conversation-b"
        )
        self.assertEqual(next(first), 0)
        self.assertEqual(next(second), 0)
        duplicate = adapter.stream_token_ids(
            "request-a", [3], 2, conversation_id="conversation-duplicate"
        )
        with self.assertRaises(BackendError) as duplicate_error:
            next(duplicate)
        self.assertEqual(
            duplicate_error.exception.category, ErrorCategory.INVALID_INPUT
        )
        self.assertEqual(adapter._runtime.status["generation_handles"], 2)
        self.assertTrue(adapter.cancel_request("request-a"))
        self.assertFalse(adapter.cancel_request("missing-request"))
        with self.assertRaises(BackendError) as cancelled:
            next(first)
        self.assertEqual(cancelled.exception.category, ErrorCategory.REQUEST_CANCELLED)
        self.assertEqual(next(second), 0)

        reset_stream = adapter.stream_token_ids(
            "request-reset", [3], 3, conversation_id="conversation-reset"
        )
        self.assertEqual(next(reset_stream), 0)
        adapter.reset_conversation("conversation-reset")
        with self.assertRaises(BackendError) as reset_cancelled:
            next(reset_stream)
        self.assertEqual(
            reset_cancelled.exception.category, ErrorCategory.REQUEST_CANCELLED
        )
        second.close()
        self.assertEqual(adapter._active_generations, {})
        self.assertEqual(adapter._runtime.status["active_generations"], 0)
        diagnostics = adapter.status().runtime_diagnostics
        self.assertEqual(diagnostics["active_generations"], 0)
        self.assertEqual(diagnostics["generation_handles"], 0)
        self.assertIn("memory_peak_used_bytes", diagnostics)
        self.assertFalse(adapter.status().text_generation_ready)

    def test_brain_exposes_only_explicit_native_token_id_streams(self) -> None:
        from brain import JarvisBrain

        brain = JarvisBrain(
            {
                "backend": "native",
                "native_model_path": str(self.model_dir),
            },
            native_runtime_factory=lambda **kwargs: ExperimentalNativeRuntime(**kwargs),
        )
        self.addCleanup(brain.close)
        stream = brain.stream_token_ids(
            "brain-request", [1], 2, conversation_id="brain-conversation"
        )
        self.assertEqual(next(stream), 0)
        self.assertEqual(brain.last_request["backend_identity"], "native")
        self.assertTrue(brain.cancel_request("brain-request"))
        with self.assertRaises(BackendError) as cancelled:
            next(stream)
        self.assertEqual(cancelled.exception.category, ErrorCategory.REQUEST_CANCELLED)
        self.assertFalse(brain.status.text_generation_ready)
        with self.assertRaises(BackendError) as text_error:
            brain.reply([{"role": "user", "content": "hello"}], language="en")
        self.assertEqual(text_error.exception.category, ErrorCategory.MODEL_NOT_READY)

    def test_cancel_from_another_thread_during_bridge_poll_is_cooperative(self) -> None:
        model = self.runtime.load_model(self.model_dir)
        generation = model.begin_generation([1], 2)
        original_next = self.runtime._library.jarvis_generation_next
        entered = threading.Event()
        release = threading.Event()
        errors: list[BaseException] = []

        def delayed_next(handle, output, has_token):
            entered.set()
            release.wait(timeout=5)
            return original_next(handle, output, has_token)

        def poll() -> None:
            try:
                next(generation)
            except BaseException as error:
                errors.append(error)

        self.runtime._library.jarvis_generation_next = delayed_next
        worker = threading.Thread(target=poll)
        worker.start()
        try:
            self.assertTrue(entered.wait(timeout=5))
            self.assertTrue(generation.cancel())
        finally:
            release.set()
            worker.join(timeout=5)
            self.runtime._library.jarvis_generation_next = original_next
        self.assertFalse(worker.is_alive())
        self.assertEqual(len(errors), 1)
        self.assertIsInstance(errors[0], NativeGenerationCancelledError)
        self.assertEqual(generation.status["state"], "cancelled")
        self.assertEqual(generation.generated_token_count, 0)
        self.assertEqual(self.runtime.status["active_generations"], 0)

    def test_simultaneous_python_polls_are_rejected_without_losing_the_token(
        self,
    ) -> None:
        model = self.runtime.load_model(self.model_dir)
        generation = model.begin_generation([1], 2)
        original_next = self.runtime._library.jarvis_generation_next
        entered = threading.Event()
        release = threading.Event()
        values: list[int] = []
        errors: list[BaseException] = []

        def delayed_next(handle, output, has_token):
            entered.set()
            if not release.wait(timeout=5):
                return original_next(handle, output, has_token)
            return original_next(handle, output, has_token)

        def poll() -> None:
            try:
                values.append(next(generation))
            except BaseException as error:
                errors.append(error)

        self.runtime._library.jarvis_generation_next = delayed_next
        worker = threading.Thread(target=poll)
        worker.start()
        try:
            self.assertTrue(entered.wait(timeout=5))
            with self.assertRaises(NativeOperationInProgressError):
                next(generation)
        finally:
            release.set()
            worker.join(timeout=5)
            self.runtime._library.jarvis_generation_next = original_next
        self.assertFalse(worker.is_alive())
        self.assertEqual(errors, [])
        self.assertEqual(values, [0])
        generation.close()

    def test_incremental_failure_reports_memory_and_releases_private_cache(
        self,
    ) -> None:
        runtime = ExperimentalNativeRuntime(memory_limit_bytes=704)
        self.addCleanup(runtime.close)
        model = runtime.load_model(self.model_dir)
        self.assertEqual(int(model.status["memory_used_bytes"]), 704)
        generation = model.begin_generation([1], 1)
        with self.assertRaises(NativeOutOfMemoryError):
            next(generation)
        self.assertEqual(generation.status["state"], "failed")
        self.assertEqual(generation.generated_token_count, 0)
        self.assertEqual(int(model.status["memory_used_bytes"]), 704)
        self.assertEqual(int(runtime.status["allocation_failures"]), 1)
        self.assertEqual(int(runtime.status["active_generations"]), 0)
        self.assertEqual(int(runtime.status["generation_handles"]), 0)

    def test_explicit_close_expires_python_handles(self) -> None:
        model = self.runtime.load_model(self.model_dir)
        session = model.create_session()
        session.close()
        with self.assertRaises(NativeHandleExpiredError):
            session.forward([1])
        generation = model.begin_generation([1], 2)
        model.close()
        self.assertFalse(self.runtime.status["model_loaded"])
        self.assertEqual(generation.status["state"], "cancelled")
        with self.assertRaises(NativeGenerationCancelledError):
            next(generation)
        self.assertEqual(self.runtime.status["generation_handles"], 0)


if __name__ == "__main__":
    unittest.main()
