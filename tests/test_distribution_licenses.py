import io
import tarfile
import tempfile
import unittest
from pathlib import Path
from email.message import Message
from unittest.mock import patch

from tools import build_corresponding_source as source
from tools import prepare_distribution_licenses as notices


class DistributionLicenseTests(unittest.TestCase):
    def test_vosk_fallback_and_unknown_distribution_fail_closed(self):
        class Distribution:
            version = '0.3.45'
            files = ()

            def __init__(self, name):
                self.metadata = Message()
                self.metadata['Name'] = name

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / 'generated'
            with patch.object(notices, '_REQUIRED_DISTRIBUTIONS', {'vosk'}):
                notices.prepare_distribution_licenses(output, distributions=[Distribution('vosk')])
                original = (output / 'THIRD_PARTY_NOTICES.md').read_bytes()
                self.assertIn(b'Vosk-COPYING', original)
                self.assertEqual(len(list((output / 'python' / 'vosk-0.3.45').iterdir())), 1)
                with self.assertRaisesRegex(RuntimeError, 'No license or notice text'):
                    notices.prepare_distribution_licenses(
                        output, distributions=[Distribution('vosk'), Distribution('unknown')],
                    )
                self.assertEqual((output / 'THIRD_PARTY_NOTICES.md').read_bytes(), original)

    def test_source_validation_rejects_tampering_and_missing_members(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'source.tar.gz'
            payload = b'license text'
            with tarfile.open(path, 'w:gz') as archive:
                member = tarfile.TarInfo('pkg/COPYING')
                member.size = len(payload)
                archive.addfile(member, io.BytesIO(payload))
            digest = source._sha256(path)
            source._validate_sdist(path, digest, ['pkg/COPYING'])
            with self.assertRaisesRegex(RuntimeError, 'missing required files'):
                source._validate_sdist(path, digest, ['pkg/BUILD'])
            with self.assertRaisesRegex(RuntimeError, 'SHA-256 mismatch'):
                source._validate_sdist(path, '0' * 64, ['pkg/COPYING'])
