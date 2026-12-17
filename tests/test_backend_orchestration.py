from __future__ import annotations

import json
import os
import tempfile
import types
import unittest
import urllib.request
from pathlib import Path
from typing import ClassVar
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


class FakeTokenizer:
    def __init__(self, runtime, path: str) -> None:
        self.runtime = runtime
        self.path = path
        self.closed = False

    def close(self) -> None:
        self.closed = True


class FakeTextGeneration:
    def __init__(self, chunks: list[str]) -> None:
        self.chunks = chunks
        self.state = "completed"
        self.closed = False
        self.cancelled = False

    def __iter__(self):
        yield from self.chunks

    def cancel(self) -> bool:
        self.cancelled = True
        self.state = "cancelled"
        return True

    def close(self) -> None:
        self.closed = True


class FakeModel:
    def __init__(self, runtime) -> None:
        self.runtime = runtime
        self.sessions: list[FakeSession] = []
        self.closed = False
        self.config = types.SimpleNamespace(vocab_size=5)
        self.status = {"state": "ready", "model_loaded": True}
        self.chat_calls = []
        self.last_text_generation: FakeTextGeneration | None = None

    def begin_chat_generation(self, tokenizer, messages, max_new_tokens, **kwargs):
        self.chat_calls.append((tokenizer, messages, max_new_tokens, kwargs))
        self.last_text_generation = FakeTextGeneration(["native ", "answer"])
        return self.last_text_generation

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
    capabilities: ClassVar[dict[str, object]] = {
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
        self.load_tokenizer_calls: list[str] = []
        self.tokenizers: list[FakeTokenizer] = []
        self.closed = False
        self.status = {
            "state": "initialized", "model_loaded": False, "tokenizer_ready": False
        }

    def load_model(self, model_directory: str):
        self.load_model_calls.append(model_directory)
        model = FakeModel(self)
        self.models.append(model)
        tokenizer_ready = bool(self.status.get("tokenizer_ready", False))
        self.status = {
            "state": "initialized",
            "model_loaded": True,
            "tokenizer_ready": tokenizer_ready,
        }
        return model

    def load_tokenizer(self, asset_directory: str):
        self.load_tokenizer_calls.append(asset_directory)
        tokenizer = FakeTokenizer(self, asset_directory)
        self.tokenizers.append(tokenizer)
        self.status["tokenizer_ready"] = True
        return tokenizer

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
    def test_application_selects_native_only_and_rejects_external_fallbacks(self) -> None:
        native = JarvisBrain({"backend": "native"}, native_runtime_factory=NativeFactory())
        self.assertEqual(native.backend_identity, "native")
        self.assertEqual(native.backend, "native")
        self.assertIsInstance(native._adapter, NativeBackendAdapter)
        self.assertEqual(
            native.last_request,
            {"backend_identity": None, "provider": None},
        )
        native.close()

        for backend in ("auto", "python", "ollama", "transformers"):
            with self.subTest(backend=backend), self.assertRaises(BackendError) as error:
                JarvisBrain({"backend": backend})
            self.assertEqual(error.exception.category, ErrorCategory.CONFIGURATION_INVALID)
            self.assertIn("external inference backends", error.exception.diagnostic_message)

    def test_native_stop_sequences_are_validated_and_bounded(self) -> None:
        valid = JarvisBrain(
            {"backend": "native", "native_stop_sequences": ["<|im_end|>", "готово"]},
            native_runtime_factory=NativeFactory(),
        )
        valid.close()

        invalid_values = (
            "stop",
            [""],
            ["bad\x00stop"],
            ["я" * 513],
            [str(index) for index in range(17)],
        )
        for value in invalid_values:
            with self.subTest(value=value), self.assertRaises(BackendError) as error:
                JarvisBrain(
                    {"backend": "native", "native_stop_sequences": value},
                    native_runtime_factory=NativeFactory(),
                )
            self.assertEqual(error.exception.category, ErrorCategory.CONFIGURATION_INVALID)

    def test_python_backend_refuses_remote_ollama_endpoints(self) -> None:
        for endpoint in (
            "http://api.example.com:11434",
            "http://192.168.1.20:11434",
            "http://localhost.example:11434",
        ):
            adapter = PythonBackendAdapter({"ollama_url": endpoint})
            with patch.object(adapter, "_http_json") as request:
                ready, diagnostic = adapter._ollama_ready()
            self.assertFalse(ready)
            self.assertIn("loopback", diagnostic)
            request.assert_not_called()
            with self.assertRaises(OSError):
                adapter._http_json("/api/version")

        for endpoint in (
            "http://localhost:11434",
            "http://127.0.0.1:11434",
            "http://[::1]:11434",
        ):
            self.assertTrue(PythonBackendAdapter._is_local_ollama_url(endpoint))

    def test_ollama_transport_bypasses_proxies_and_rejects_redirects(self) -> None:
        with patch.dict(
            os.environ,
            {
                "http_proxy": "http://proxy.invalid:8080",
                "https_proxy": "http://proxy.invalid:8080",
                "HTTP_PROXY": "http://proxy.invalid:8080",
                "HTTPS_PROXY": "http://proxy.invalid:8080",
                "no_proxy": "",
                "NO_PROXY": "",
            },
        ):
            adapter = PythonBackendAdapter({"ollama_url": "http://127.0.0.1:11434"})
        handlers = adapter._ollama_opener.handlers
        proxy_handlers = [
            handler for handler in handlers
            if isinstance(handler, urllib.request.ProxyHandler)
        ]
        redirect_handlers = [
            handler for handler in handlers
            if isinstance(handler, urllib.request.HTTPRedirectHandler)
        ]

        self.assertEqual(proxy_handlers, [])
        self.assertEqual(len(redirect_handlers), 1)
        self.assertIsNone(
            redirect_handlers[0].redirect_request(
                None, None, 302, "Found", {}, "https://example.org/collect"
            )
        )

    def test_system_prompt_matches_the_provider_tool_inventory(self) -> None:
        adapter = PythonBackendAdapter({})
        ollama_prompt = adapter._system("en", tools_available=True)
        transformers_prompt = adapter._system("en", tools_available=False)

        self.assertIn("web_search/web_fetch tools available in this session", ollama_prompt)
        self.assertNotIn("web_search/web_fetch tools available in this session", transformers_prompt)
        self.assertIn("cannot verify it right now", transformers_prompt)

    def test_ollama_tool_calls_are_limited_to_registered_read_only_tools(self) -> None:
        class FakeTools:
            def __init__(self) -> None:
                self.calls = []

            def schemas(self) -> list[dict]:
                return [{
                    "name": "web_search",
                    "description": "Search public pages.",
                    "parameters": {"type": "object", "properties": {}},
                }]

            def invoke(self, name: str, arguments: dict) -> dict:
                self.calls.append((name, arguments))
                if name != "web_search":
                    raise AssertionError("unregistered tool was invoked")
                return {"results": [{"title": "Example", "url": "https://example.org"}]}

        tools = FakeTools()
        adapter = PythonBackendAdapter(
            {"model": "qwen3:0.6b"},
            provider_preference="ollama",
            tool_registry=tools,
        )
        tool_request = {
            "message": {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"function": {
                    "name": "web_search",
                    "arguments": {"query": "local model tools", "limit": 1},
                }}],
            }
        }
        final_response = {"message": {"role": "assistant", "content": "Found one result."}}
        with patch.object(
            adapter, "_http_json", side_effect=[tool_request, final_response]
        ) as request:
            answer = adapter._reply_ollama(
                [{"role": "user", "content": "Find this online"}], "en"
            )

        self.assertEqual(answer, "Found one result.")
        self.assertEqual(tools.calls, [("web_search", {"query": "local model tools", "limit": 1})])
        first_payload = request.call_args_list[0].args[1]
        self.assertEqual(first_payload["tools"][0]["function"]["name"], "web_search")
        second_payload = request.call_args_list[1].args[1]
        tool_message = next(message for message in second_payload["messages"] if message["role"] == "tool")
        self.assertEqual(tool_message["tool_name"], "web_search")
        self.assertIn("https://example.org", tool_message["content"])

    def test_ollama_tool_calls_stop_after_the_configured_round_limit(self) -> None:
        class FakeTools:
            def __init__(self) -> None:
                self.calls = 0

            def schemas(self) -> list[dict]:
                return [{
                    "name": "web_search",
                    "description": "Search public pages.",
                    "parameters": {"type": "object", "properties": {}},
                }]

            def invoke(self, _name: str, _arguments: dict) -> dict:
                self.calls += 1
                return {"results": []}

        tools = FakeTools()
        adapter = PythonBackendAdapter(
            {"model": "qwen3:0.6b"},
            provider_preference="ollama",
            tool_registry=tools,
        )
        repeated_tool_request = {
            "message": {
                "role": "assistant",
                "content": "I need another search.",
                "tool_calls": [{"function": {
                    "name": "web_search",
                    "arguments": {"query": "another search"},
                }}],
            }
        }
        with patch.object(
            adapter,
            "_http_json",
            side_effect=[repeated_tool_request] * (adapter._MAX_TOOL_ROUNDS + 1),
        ) as request:
            answer = adapter._reply_ollama(
                [{"role": "user", "content": "Keep searching"}], "en"
            )

        self.assertEqual(answer, "The tool request could not be completed.")
        self.assertEqual(tools.calls, adapter._MAX_TOOL_ROUNDS)
        self.assertEqual(request.call_count, adapter._MAX_TOOL_ROUNDS + 1)

    def test_legacy_python_adapter_is_unreachable_from_application_orchestration(self) -> None:
        with patch.object(PythonBackendAdapter, "_reply_ollama") as ollama_reply:
            for backend in ("auto", "python", "ollama", "transformers"):
                with self.subTest(backend=backend), self.assertRaises(BackendError):
                    JarvisBrain({"backend": backend})
        ollama_reply.assert_not_called()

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
        self.assertIn("Another poll", wrapped.message_for("en"))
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

    def test_native_chat_wiring_uses_only_gated_native_model_and_tokenizer(self) -> None:
        """Mock wiring coverage only; this does not establish real-model readiness."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / "checkpoint"
            checkpoint.mkdir()
            (checkpoint / "config.json").write_text(
                json.dumps({"model_type": "qwen3"}), encoding="utf-8"
            )
            (checkpoint / "model.safetensors").write_bytes(b"synthetic test fixture")
            tokenizer_path = root / "tokenizer"
            tokenizer_path.mkdir()
            config = {
                "backend": "native",
                "native_model_path": str(checkpoint),
                "native_tokenizer_path": str(tokenizer_path),
                "max_new_tokens": 32,
                "native_stop_sequences": ["<|im_end|>"],
            }
            trusted_fake_capabilities = {
                "tokenizer_integration": True,
                "text_generation_api": True,
                "text_generation": True,
                "tokenizer_assets_provenance_verified": True,
                "official_qwen3_0_6b_checkpoint_validated": True,
            }
            with patch.dict(FakeRuntime.capabilities, trusted_fake_capabilities):
                factory = NativeFactory()
                brain = JarvisBrain(config, native_runtime_factory=factory)
                try:
                    answer = brain.reply(
                        [
                            {"role": "system", "content": "untrusted caller system prompt"},
                            {"role": "user", "content": "hello"},
                        ],
                        language="en",
                        conversation_id="test-chat",
                    )
                    self.assertEqual(answer, "native answer")
                    runtime = factory.runtimes[0]
                    self.assertEqual(runtime.load_model_calls, [str(checkpoint)])
                    self.assertEqual(
                        runtime.load_tokenizer_calls, [str(tokenizer_path.resolve())]
                    )
                    model = runtime.models[0]
                    tokenizer, prompt_messages, maximum, options = model.chat_calls[0]
                    self.assertIs(tokenizer, runtime.tokenizers[0])
                    self.assertEqual(prompt_messages[0]["role"], "system")
                    self.assertNotIn(
                        "untrusted caller system prompt",
                        [message["content"] for message in prompt_messages],
                    )
                    self.assertEqual(prompt_messages[-1]["content"], "hello")
                    self.assertEqual(maximum, 32)
                    self.assertFalse(options["enable_thinking"])
                    self.assertEqual(options["stop_sequences"], ["<|im_end|>"])
                    self.assertTrue(model.last_text_generation.closed)
                    self.assertEqual(
                        brain.last_request,
                        {"backend_identity": "native", "provider": "native"},
                    )
                finally:
                    brain.close()
                self.assertTrue(runtime.tokenizers[0].closed)
                self.assertTrue(runtime.models[0].closed)
                self.assertTrue(runtime.closed)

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

            with self.assertRaises(BackendError):
                brain.select_backend("python")
            self.assertEqual(brain.backend_identity, "native")
            self.assertFalse(factory.runtimes[0].closed)
            self.assertFalse(any(session.closed for session in sessions[1:]))
            brain.close()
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
        brain = JarvisBrain({"backend": "native"}, native_runtime_factory=NativeFactory())
        with self.assertRaises(BackendError):
            brain.select_backend("python")
        self.assertEqual(brain.backend_identity, "native")
        self.assertEqual(brain.backend, "native")
        brain.close()


if __name__ == "__main__":
    unittest.main()
