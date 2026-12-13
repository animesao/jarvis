from __future__ import annotations

import json
import tempfile
import types
import unittest
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

from ai_backends.contracts import BackendError, ErrorCategory
from ai_backends.native_backend import NativeBackendAdapter
from ai_backends.python_backend import PythonBackendAdapter
from brain import JarvisBrain
from neural_runtime.bridge import (
    NativeAbiMismatchError,
    NativeLibraryUnavailableError,
    NativeOperationInProgressError,
)


class FakeSession:
    def __init__(self, batch_size: int = 1) -> None:
        self.batch_size = batch_size
        self.sequence_length = 0
        self.closed = False

    def forward(self, token_ids):
        if self.closed:
            raise RuntimeError("expired fake session")
        self.sequence_length += len(token_ids)
        return types.SimpleNamespace(
            shape=(self.batch_size, len(token_ids), 5),
            values=tuple(float(value) for value in token_ids),
        )

    def reset(self) -> None:
        self.sequence_length = 0

    def close(self) -> None:
        self.closed = True


class FakeModel:
    def __init__(self, runtime) -> None:
        self.runtime = runtime
        self.sessions: list[FakeSession] = []
        self.closed = False
        self.config = types.SimpleNamespace(vocab_size=5)
        self.status = {"state": "ready", "model_loaded": True}

    def create_session(self, batch_size: int = 1):
        if self.closed:
            raise RuntimeError("expired fake model")
        session = FakeSession(batch_size)
        self.sessions.append(session)
        return session

    def generate_greedy(self, prompt_token_ids, max_new_tokens: int, eos_token_id=None):
        del eos_token_id
        if self.closed:
            raise RuntimeError("expired fake model")
        return list(prompt_token_ids)[:max_new_tokens]

    def close(self) -> None:
        self.closed = True


class FakeRuntime:
    capabilities = {
        "runtime_abi_version": 1,
        "inference_api_version": 1,
        "model_loading": True,
        "token_id_forward": True,
        "logits_type": "float32",
        "independent_session_kv_cache": True,
        "session_reset": True,
        "greedy_generation": True,
        "tokenizer_integration": False,
        "text_generation": False,
        "sampling": False,
        "streaming": False,
        "tokenizer_assets_provenance_verified": False,
        "official_qwen3_0_6b_checkpoint_validated": False,
    }

    def __init__(self, *, library_path=None, memory_limit_bytes=0) -> None:
        self.library_path = library_path
        self.memory_limit_bytes = memory_limit_bytes
        self.load_model_calls: list[str] = []
        self.models: list[FakeModel] = []
        self.closed = False
        self.status = {"state": "initialized", "model_loaded": False}

    def load_model(self, model_directory: str):
        self.load_model_calls.append(model_directory)
        model = FakeModel(self)
        self.models.append(model)
        self.status = {"state": "initialized", "model_loaded": True}
        return model

    def close(self) -> None:
        self.closed = True


class NativeFactory:
    def __init__(self, error: Exception | None = None) -> None:
        self.error = error
        self.runtimes: list[FakeRuntime] = []

    def __call__(self, **kwargs):
        if self.error is not None:
            raise self.error
        runtime = FakeRuntime(**kwargs)
        self.runtimes.append(runtime)
        return runtime


class BackendOrchestrationTests(unittest.TestCase):
    def test_default_and_explicit_python_selection_preserve_legacy_ollama_path(
        self,
    ) -> None:
        for config in (
            {"backend": "auto", "model": "qwen3:0.6b"},
            {"backend": "python", "python_provider": "ollama", "model": "qwen3:0.6b"},
        ):
            brain = JarvisBrain(config)
            self.assertEqual(brain.backend_identity, "python")
            self.assertIsNone(brain.backend)
            with (
                patch.object(
                    PythonBackendAdapter, "_ollama_ready", return_value=(True, None)
                ),
                patch.object(
                    PythonBackendAdapter, "_reply_ollama", return_value="legacy reply"
                ) as reply,
            ):
                self.assertEqual(
                    brain.reply([{"role": "user", "content": "hello"}], language="en"),
                    "legacy reply",
                )
            self.assertEqual(brain.backend, "ollama")
            self.assertEqual(
                brain.last_request,
                {"backend_identity": "python", "provider": "ollama"},
            )
            self.assertTrue(brain.loaded)
            self.assertTrue(brain.status.text_generation_ready)
            reply.assert_called_once()
            brain.close()

    def test_legacy_auto_falls_back_to_transformers_and_explicit_provider_still_works(
        self,
    ) -> None:
        fake_torch = types.ModuleType("torch")
        fake_torch.float32 = object()
        fake_torch.inference_mode = nullcontext
        fake_transformers = types.ModuleType("transformers")
        fake_transformers.AutoTokenizer = types.SimpleNamespace(
            from_pretrained=lambda name: types.SimpleNamespace(name=name)
        )
        model = types.SimpleNamespace(eval=lambda: None)
        fake_transformers.AutoModelForCausalLM = types.SimpleNamespace(
            from_pretrained=lambda name, torch_dtype: model
        )
        brain = JarvisBrain({"backend": "auto", "hf_model": "test/python-model"})
        with (
            patch.object(
                PythonBackendAdapter, "_ollama_ready", return_value=(False, "offline")
            ),
            patch.dict(
                "sys.modules", {"torch": fake_torch, "transformers": fake_transformers}
            ),
        ):
            brain.load()
        self.assertEqual(brain.backend, "transformers")
        self.assertEqual(brain.status.model_identity, "test/python-model")
        self.assertTrue(brain.loaded)
        brain.close()

        explicit = JarvisBrain({"backend": "transformers"})
        self.assertEqual(explicit.backend_identity, "python")
        self.assertEqual(explicit._python_provider, "transformers")
        explicit.close()

    def test_invalid_backend_and_native_configuration_fail_clearly(self) -> None:
        with self.assertRaises(BackendError) as invalid_backend:
            JarvisBrain({"backend": "typo"})
        self.assertEqual(
            invalid_backend.exception.category, ErrorCategory.CONFIGURATION_INVALID
        )

        with self.assertRaises(BackendError) as relative_model:
            JarvisBrain({"backend": "native", "native_model_path": "relative/model"})
        self.assertEqual(
            relative_model.exception.category, ErrorCategory.CONFIGURATION_INVALID
        )

        with self.assertRaises(BackendError) as bad_limit:
            JarvisBrain({"backend": "native", "native_memory_limit_bytes": True})
        self.assertEqual(
            bad_limit.exception.category, ErrorCategory.CONFIGURATION_INVALID
        )

    def test_native_busy_generation_poll_has_a_distinct_error_category(self) -> None:
        adapter = NativeBackendAdapter({})
        error = NativeOperationInProgressError("poll already active", 13)

        wrapped = adapter._native_error(error, "native generation poll failed")

        self.assertEqual(wrapped.category, ErrorCategory.OPERATION_IN_PROGRESS)
        self.assertIn("Another token poll", wrapped.message_for("en"))
        self.assertNotIn("poll already active", wrapped.message_for("en"))

    def test_native_missing_library_and_abi_mismatch_never_fall_back(self) -> None:
        missing_factory = NativeFactory(
            NativeLibraryUnavailableError("secret library path was not found")
        )
        brain = JarvisBrain(
            {"backend": "native"}, native_runtime_factory=missing_factory
        )
        self.assertEqual(brain.backend_identity, "native")
        self.assertEqual(brain.backend, "native")
        with self.assertRaises(BackendError) as missing:
            brain.reply([{"role": "user", "content": "hello"}], language="en")
        self.assertEqual(
            missing.exception.category, ErrorCategory.RUNTIME_LIBRARY_MISSING
        )
        self.assertNotIn("secret library path", missing.exception.message_for("en"))
        self.assertEqual(brain.status.state, "runtime_library_missing")
        self.assertEqual(
            brain.status.error_category, ErrorCategory.RUNTIME_LIBRARY_MISSING
        )

        mismatch_factory = NativeFactory(NativeAbiMismatchError("unsupported ABI", 2))
        incompatible = JarvisBrain(
            {"backend": "native"}, native_runtime_factory=mismatch_factory
        )
        with self.assertRaises(BackendError) as mismatch:
            incompatible.load()
        self.assertEqual(mismatch.exception.category, ErrorCategory.ABI_MISMATCH)
        self.assertEqual(incompatible.status.state, "abi_incompatible")

    def test_native_missing_checkpoint_and_unavailable_tokenizer_are_reported(
        self,
    ) -> None:
        factory = NativeFactory()
        missing_config = {"backend": "native"}
        brain = JarvisBrain(missing_config, native_runtime_factory=factory)
        with self.assertRaises(BackendError) as missing_model:
            brain.load()
        self.assertEqual(
            missing_model.exception.category,
            ErrorCategory.MODEL_CONFIGURATION_UNAVAILABLE,
        )
        self.assertEqual(brain.status.state, "model_configuration_unavailable")
        self.assertTrue(brain.status.initialized)
        self.assertFalse(brain.status.model_ready)
        self.assertEqual(factory.runtimes[0].load_model_calls, [])

        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "checkpoint"
            checkpoint.mkdir()
            (checkpoint / "config.json").write_text(
                json.dumps({"model_type": "qwen3"}), encoding="utf-8"
            )
            (checkpoint / "model.safetensors").write_bytes(b"test-only fixture")
            configured_factory = NativeFactory()
            configured = JarvisBrain(
                {"backend": "native", "native_model_path": str(checkpoint)},
                native_runtime_factory=configured_factory,
            )
            with self.assertRaises(BackendError) as tokenizer:
                configured.reply([{"role": "user", "content": "hello"}], language="en")
            self.assertEqual(
                tokenizer.exception.category, ErrorCategory.TOKENIZER_MISSING
            )
            self.assertEqual(configured.status.state, "tokenizer_unavailable")
            self.assertFalse(configured.status.text_generation_ready)
            self.assertFalse(configured.status.model_ready)
            self.assertEqual(configured_factory.runtimes[0].load_model_calls, [])

    def test_native_text_readiness_requires_independent_tokenizer_provenance(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "checkpoint"
            checkpoint.mkdir()
            (checkpoint / "config.json").write_text(
                json.dumps({"model_type": "qwen3"}), encoding="utf-8"
            )
            (checkpoint / "model.safetensors").write_bytes(b"test-only fixture")
            factory = NativeFactory()
            adapter = NativeBackendAdapter(
                {"native_model_path": str(checkpoint)}, runtime_factory=factory
            )
            self.addCleanup(adapter.close)
            adapter.initialize()
            adapter._capabilities.update(
                {
                    "tokenizer_integration": True,
                    "text_generation_api": True,
                    "text_generation": True,
                    "official_qwen3_0_6b_checkpoint_validated": True,
                    "tokenizer_assets_provenance_verified": False,
                }
            )
            adapter.generate_token_ids([1], 0)
            factory.runtimes[0].status["tokenizer_ready"] = True

            status = adapter.status()
            self.assertTrue(status.capabilities["text_generation"])
            self.assertTrue(status.capabilities["official_checkpoint_validated"])
            self.assertFalse(
                status.capabilities["tokenizer_assets_provenance_verified"]
            )
            self.assertFalse(status.text_generation_ready)

    def test_native_text_readiness_requires_official_checkpoint_validation(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "checkpoint"
            checkpoint.mkdir()
            (checkpoint / "config.json").write_text(
                json.dumps({"model_type": "qwen3"}), encoding="utf-8"
            )
            (checkpoint / "model.safetensors").write_bytes(b"test-only fixture")
            factory = NativeFactory()
            adapter = NativeBackendAdapter(
                {"native_model_path": str(checkpoint)}, runtime_factory=factory
            )
            self.addCleanup(adapter.close)
            adapter.initialize()
            adapter._capabilities.update(
                {
                    "tokenizer_integration": True,
                    "text_generation_api": True,
                    "text_generation": True,
                    "tokenizer_assets_provenance_verified": True,
                    "official_qwen3_0_6b_checkpoint_validated": False,
                }
            )
            adapter.generate_token_ids([1], 0)
            factory.runtimes[0].status["tokenizer_ready"] = True

            status = adapter.status()
            self.assertTrue(
                status.capabilities["tokenizer_assets_provenance_verified"]
            )
            self.assertFalse(status.capabilities["official_checkpoint_validated"])
            self.assertFalse(status.text_generation_ready)
            self.assertFalse(status.model_ready)

    def test_missing_checkpoint_is_distinct_from_missing_model_configuration(
        self,
    ) -> None:
        factory = NativeFactory()
        with tempfile.TemporaryDirectory() as directory:
            missing_path = Path(directory) / "does-not-exist"
            brain = JarvisBrain(
                {"backend": "native", "native_model_path": str(missing_path)},
                native_runtime_factory=factory,
            )
            with self.assertRaises(BackendError) as error:
                brain.load()
            self.assertEqual(error.exception.category, ErrorCategory.MODEL_MISSING)
            self.assertEqual(brain.status.state, "checkpoint_missing")

            empty_checkpoint = Path(directory) / "empty-checkpoint"
            empty_checkpoint.mkdir()
            (empty_checkpoint / "config.json").write_text(
                json.dumps({"model_type": "qwen3"}), encoding="utf-8"
            )
            incomplete = JarvisBrain(
                {"backend": "native", "native_model_path": str(empty_checkpoint)},
                native_runtime_factory=NativeFactory(),
            )
            with self.assertRaises(BackendError) as missing_weights:
                incomplete.load()
            self.assertEqual(
                missing_weights.exception.category, ErrorCategory.MODEL_MISSING
            )
            self.assertEqual(incomplete.status.state, "checkpoint_missing")

    def test_native_checkpoint_weight_and_shard_validation(self) -> None:
        def write_index(checkpoint: Path, shard_name: str) -> None:
            (checkpoint / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": {"model.embed_tokens.weight": shard_name}}),
                encoding="utf-8",
            )

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)

            def assert_checkpoint_error(
                name: str,
                write_assets,
                expected_category: ErrorCategory,
            ) -> None:
                with self.subTest(checkpoint=name):
                    checkpoint = root / name
                    checkpoint.mkdir()
                    (checkpoint / "config.json").write_text(
                        json.dumps({"model_type": "qwen3"}), encoding="utf-8"
                    )
                    write_assets(checkpoint)
                    brain = JarvisBrain(
                        {"backend": "native", "native_model_path": str(checkpoint)},
                        native_runtime_factory=NativeFactory(),
                    )
                    try:
                        with self.assertRaises(BackendError) as error:
                            brain.load()
                        self.assertEqual(error.exception.category, expected_category)
                    finally:
                        brain.close()

            assert_checkpoint_error(
                "empty-single-file",
                lambda checkpoint: (checkpoint / "model.safetensors").write_bytes(b""),
                ErrorCategory.CHECKPOINT_INVALID,
            )
            assert_checkpoint_error(
                "unsafe-shard-path",
                lambda checkpoint: write_index(checkpoint, "../outside.safetensors"),
                ErrorCategory.CHECKPOINT_INVALID,
            )
            assert_checkpoint_error(
                "unsafe-windows-shard-path",
                lambda checkpoint: write_index(
                    checkpoint, ".." + chr(92) + "outside.safetensors"
                ),
                ErrorCategory.CHECKPOINT_INVALID,
            )
            assert_checkpoint_error(
                "missing-shard",
                lambda checkpoint: write_index(
                    checkpoint, "model-00001-of-00001.safetensors"
                ),
                ErrorCategory.MODEL_MISSING,
            )

            def write_empty_shard(checkpoint: Path) -> None:
                shard_name = "model-00001-of-00001.safetensors"
                write_index(checkpoint, shard_name)
                (checkpoint / shard_name).write_bytes(b"")

            assert_checkpoint_error(
                "empty-shard",
                write_empty_shard,
                ErrorCategory.CHECKPOINT_INVALID,
            )

    def test_native_token_id_sessions_are_per_conversation_and_close_on_switch(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "test-only-checkpoint"
            checkpoint.mkdir()
            (checkpoint / "config.json").write_text(
                json.dumps({"model_type": "qwen3"}), encoding="utf-8"
            )
            (checkpoint / "model.safetensors").write_bytes(b"test-only fixture")
            factory = NativeFactory()
            brain = JarvisBrain(
                {"backend": "native", "native_model_path": str(checkpoint)},
                native_runtime_factory=factory,
            )
            first = brain.forward_token_ids("conversation-a", [1, 2])
            second = brain.forward_token_ids("conversation-b", [3])
            self.assertEqual(first.shape, (1, 2, 5))
            self.assertEqual(second.shape, (1, 1, 5))
            adapter = brain._adapter
            self.assertIsInstance(adapter, NativeBackendAdapter)
            self.assertEqual(adapter.session_length("conversation-a"), 2)
            self.assertEqual(adapter.session_length("conversation-b"), 1)
            self.assertEqual(brain.generate_token_ids([1, 2], 2), [1, 2])
            self.assertFalse(brain.status.model_ready)
            self.assertTrue(brain.status.token_id_inference_ready)
            self.assertFalse(brain.status.text_generation_ready)
            self.assertEqual(brain.status.model_state, "structurally_loaded_unverified")

            sessions = list(factory.runtimes[0].models[0].sessions)
            brain.close_conversation("conversation-a")
            self.assertTrue(sessions[0].closed)
            self.assertFalse(sessions[1].closed)
            self.assertIsNone(adapter.session_length("conversation-a"))

            brain.select_backend("python")
            self.assertEqual(brain.backend_identity, "python")
            self.assertTrue(factory.runtimes[0].closed)
            self.assertTrue(all(session.closed for session in sessions))

    def test_native_text_request_never_loads_a_configured_checkpoint(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "synthetic-test-only"
            checkpoint.mkdir()
            (checkpoint / "config.json").write_text(
                json.dumps({"model_type": "qwen3"}), encoding="utf-8"
            )
            (checkpoint / "model.safetensors").write_bytes(b"test-only fixture")
            factory = NativeFactory()
            brain = JarvisBrain(
                {"backend": "native", "native_model_path": str(checkpoint)},
                native_runtime_factory=factory,
            )
            with self.assertRaises(BackendError) as error:
                brain.reply([{"role": "user", "content": "do not infer"}])
            self.assertEqual(error.exception.category, ErrorCategory.TOKENIZER_MISSING)
            self.assertEqual(factory.runtimes[0].load_model_calls, [])
            self.assertFalse(brain.loaded)
            self.assertFalse(brain.status.model_ready)

    def test_backend_switch_rejects_invalid_choice_without_replacing_current_backend(
        self,
    ) -> None:
        brain = JarvisBrain({"backend": "python"})
        with self.assertRaises(BackendError):
            brain.select_backend("future-typo")
        self.assertEqual(brain.backend_identity, "python")
        brain.close()


if __name__ == "__main__":
    unittest.main()
