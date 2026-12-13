from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from tools import verify_qwen3_checkpoint as intake


class Qwen3CheckpointIntakeTests(unittest.TestCase):
    @staticmethod
    def _write_fixture(directory: Path, weight_bytes: bytes = b"test-only weights") -> None:
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "config.json").write_text(
            json.dumps(
                {
                    "model_type": "qwen3",
                    "architectures": ["Qwen3ForCausalLM"],
                }
            ),
            encoding="utf-8",
        )
        (directory / "model.safetensors").write_bytes(weight_bytes)

    @staticmethod
    def _pin(weight_bytes: bytes, digest: str | None = None) -> intake.ArtifactPin:
        return intake.ArtifactPin(
            model_id=intake.PINNED_MODEL_ID,
            revision=intake.PINNED_REVISION,
            required_files=("config.json", "model.safetensors"),
            config_file="config.json",
            weight_file="model.safetensors",
            weight_size_bytes=len(weight_bytes),
            weight_sha256=digest or hashlib.sha256(weight_bytes).hexdigest(),
            manifest_path=Path("test-only manifest"),
        )

    def test_checked_in_artifact_lock_is_explicit_and_fail_closed(self) -> None:
        pin = intake.load_artifact_pin()
        self.assertEqual(pin.model_id, "Qwen/Qwen3-0.6B")
        self.assertEqual(pin.revision, "c1899de289a04d12100db370d81485cdf75e47ca")
        self.assertEqual(pin.required_files, ("config.json", "model.safetensors"))
        self.assertEqual(pin.weight_file, "model.safetensors")
        self.assertEqual(pin.weight_size_bytes, 1_503_300_328)
        self.assertEqual(
            pin.weight_sha256,
            "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b",
        )
        application = json.loads(
            (intake.REPOSITORY_ROOT / "config.json").read_text(encoding="utf-8")
        )
        self.assertEqual(application["native_model_id"], pin.model_id)
        self.assertEqual(application["native_model_path"], "")
        manifest = json.loads(pin.manifest_path.read_text(encoding="utf-8"))
        self.assertFalse(manifest["evidence"]["canonical_revision_tree_verified"])
        self.assertFalse(
            manifest["evidence"]["weight_digest_verified_against_canonical_source"]
        )
        self.assertFalse(
            manifest["evidence"]["official_qwen3_0_6b_checkpoint_validated"]
        )

    def test_synthetic_fixture_can_only_pass_local_integrity_not_trust(self) -> None:
        payload = b"test-only weights"
        with tempfile.TemporaryDirectory() as temporary_directory:
            checkpoint = Path(temporary_directory) / "checkpoint"
            self._write_fixture(checkpoint, payload)
            result = intake.verify_checkpoint_directory(checkpoint, self._pin(payload))

            self.assertTrue(result.local_file_integrity_matches_declared_pin)
            self.assertEqual(
                result.configuration_precheck,
                "qwen3/Qwen3ForCausalLM JSON identity fields matched",
            )
            self.assertFalse(result.native_loader_compatibility_validated)
            self.assertFalse(result.official_qwen3_0_6b_checkpoint_validated)
            self.assertEqual((checkpoint / "model.safetensors").read_bytes(), payload)

    def test_digest_failure_is_non_mutating_and_fail_closed(self) -> None:
        payload = b"test-only weights"
        before_listing: set[str]
        with tempfile.TemporaryDirectory() as temporary_directory:
            checkpoint = Path(temporary_directory) / "checkpoint"
            self._write_fixture(checkpoint, payload)
            before_listing = {path.name for path in checkpoint.iterdir()}
            before_config = (checkpoint / "config.json").read_bytes()
            before_weights = (checkpoint / "model.safetensors").read_bytes()

            with self.assertRaisesRegex(intake.CheckpointIntakeError, "SHA-256 mismatch"):
                intake.verify_checkpoint_directory(
                    checkpoint, self._pin(payload, digest="0" * 64)
                )

            self.assertEqual({path.name for path in checkpoint.iterdir()}, before_listing)
            self.assertEqual((checkpoint / "config.json").read_bytes(), before_config)
            self.assertEqual((checkpoint / "model.safetensors").read_bytes(), before_weights)

    def test_single_file_contract_rejects_shards_indexes_and_extra_files(self) -> None:
        payload = b"test-only weights"
        with tempfile.TemporaryDirectory() as temporary_directory:
            checkpoint = Path(temporary_directory) / "checkpoint"
            self._write_fixture(checkpoint, payload)
            (checkpoint / "model.safetensors.index.json").write_text("{}", encoding="utf-8")
            with self.assertRaisesRegex(intake.CheckpointIntakeError, "exactly config.json"):
                intake.verify_checkpoint_directory(checkpoint, self._pin(payload))

    def test_missing_weight_and_unsupported_model_config_are_rejected(self) -> None:
        payload = b"test-only weights"
        with tempfile.TemporaryDirectory() as temporary_directory:
            checkpoint = Path(temporary_directory) / "checkpoint"
            self._write_fixture(checkpoint, payload)
            (checkpoint / "model.safetensors").unlink()
            with self.assertRaisesRegex(intake.CheckpointIntakeError, "missing: model.safetensors"):
                intake.verify_checkpoint_directory(checkpoint, self._pin(payload))

            (checkpoint / "model.safetensors").write_bytes(payload)
            (checkpoint / "config.json").write_text(
                json.dumps({"model_type": "llama", "architectures": ["LlamaForCausalLM"]}),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(intake.CheckpointIntakeError, "model_type must be 'qwen3'"):
                intake.verify_checkpoint_directory(checkpoint, self._pin(payload))

    def test_manifest_cannot_promote_upstream_evidence(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            (root / "config.json").write_text(
                json.dumps(
                    {
                        "native_model_id": intake.PINNED_MODEL_ID,
                        "native_checkpoint_artifact_manifest": "checkpoint-lock.json",
                    }
                ),
                encoding="utf-8",
            )
            lock_path = intake.REPOSITORY_ROOT / "neural_runtime/qwen3_checkpoint_artifacts.json"
            lock = json.loads(lock_path.read_text(encoding="utf-8"))
            lock["evidence"]["official_qwen3_0_6b_checkpoint_validated"] = True
            (root / "checkpoint-lock.json").write_text(json.dumps(lock), encoding="utf-8")

            with self.assertRaisesRegex(
                intake.CheckpointIntakeError, "cannot promote manifest evidence"
            ):
                intake.load_artifact_pin(root / "config.json")


if __name__ == "__main__":
    unittest.main()
