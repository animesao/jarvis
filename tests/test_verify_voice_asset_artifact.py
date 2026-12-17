from __future__ import annotations

import base64
import hashlib
import json
import tempfile
import zlib
import unittest
import zipfile
import sys
from pathlib import Path

TESTS_DIR = Path(__file__).resolve().parent
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))

from tools import bootstrap_voice_assets as bootstrap
from tools import verify_voice_asset_artifact as verifier
from test_bootstrap_voice_assets import _write_fixture_output


class VoiceAssetArtifactVerifierTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        root = Path(self.temporary.name)
        fixture_dir, _ = _write_fixture_output(root / "capture")
        self.report_bytes = (fixture_dir / bootstrap.REPORT_FILENAME).read_bytes()

    def _archive(self, *, report_bytes: bytes | None = None, extra_file: bool = False) -> bytes:
        from io import BytesIO

        stream = BytesIO()
        with zipfile.ZipFile(stream, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            archive.writestr(bootstrap.REPORT_FILENAME, self.report_bytes if report_bytes is None else report_bytes)
            if extra_file:
                archive.writestr("unexpected.txt", b"not allowed")
        return stream.getvalue()

    def test_archive_report_is_strictly_validated_and_canonical(self) -> None:
        payload = self._archive()
        report, raw, archive_digest = verifier._report_from_archive(payload)

        self.assertEqual(raw, self.report_bytes)
        self.assertEqual(report["schema_version"], bootstrap.REPORT_SCHEMA_VERSION)
        self.assertEqual(archive_digest, hashlib.sha256(payload).hexdigest())
        self.assertEqual(
            verifier._verify_archive_digest(payload, hashlib.sha256(payload).hexdigest(), len(payload)),
            archive_digest,
        )

    def test_archive_digest_or_size_mismatch_fails_closed(self) -> None:
        payload = self._archive()
        with self.assertRaisesRegex(verifier.ArtifactVerificationError, "SHA-256"):
            verifier._verify_archive_digest(payload, "0" * 64, len(payload))
        with self.assertRaisesRegex(verifier.ArtifactVerificationError, "size"):
            verifier._verify_archive_digest(payload, hashlib.sha256(payload).hexdigest(), len(payload) + 1)

    def test_archive_with_extra_member_is_rejected(self) -> None:
        with self.assertRaisesRegex(verifier.ArtifactVerificationError, "exactly one"):
            verifier._report_from_archive(self._archive(extra_file=True))

    def test_noncanonical_report_bytes_are_rejected(self) -> None:
        report = json.loads(self.report_bytes)
        noncanonical = json.dumps(report, ensure_ascii=False).encode("utf-8")
        with self.assertRaisesRegex(verifier.ArtifactVerificationError, "canonical"):
            verifier._report_from_archive(self._archive(report_bytes=noncanonical))

    def test_invalid_schema_and_bad_zip_are_rejected(self) -> None:
        report = json.loads(self.report_bytes)
        report["unexpected"] = True
        malformed = bootstrap._canonical_report_bytes(report)
        with self.assertRaisesRegex(verifier.ArtifactVerificationError, "validation failed"):
            verifier._report_from_archive(self._archive(report_bytes=malformed))
        with self.assertRaisesRegex(verifier.ArtifactVerificationError, "valid ZIP"):
            verifier._report_from_archive(b"not a zip archive")

    def test_compressed_annotation_payload_round_trips_through_strict_validator(self) -> None:
        encoded = base64.b64encode(zlib.compress(self.report_bytes, level=9)).decode("ascii")
        self.assertEqual(verifier.decode_report_evidence_payload(encoded), self.report_bytes)

    def test_malformed_or_oversized_annotation_payload_is_rejected(self) -> None:
        with self.assertRaisesRegex(verifier.ArtifactVerificationError, "malformed"):
            verifier.decode_report_evidence_payload("not-base64!")
        oversized = base64.b64encode(zlib.compress(b"x" * (verifier.MAX_REPORT_BYTES + 1))).decode("ascii")
        with self.assertRaisesRegex(verifier.ArtifactVerificationError, "size bound"):
            verifier.decode_report_evidence_payload(oversized)

    def test_symlink_report_entry_is_rejected(self) -> None:
        from io import BytesIO

        stream = BytesIO()
        with zipfile.ZipFile(stream, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            entry = zipfile.ZipInfo(bootstrap.REPORT_FILENAME)
            entry.create_system = 3
            entry.external_attr = (0o120777 << 16)
            archive.writestr(entry, self.report_bytes)
        with self.assertRaisesRegex(verifier.ArtifactVerificationError, "unsafe"):
            verifier._report_from_archive(stream.getvalue())


if __name__ == "__main__":
    unittest.main()
