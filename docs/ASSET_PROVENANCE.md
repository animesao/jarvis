# Voice asset provenance, integrity, and licensing status

## Current status: bootstrap blocked

`assets.lock.json` uses schema version 2 and lists the two Vosk archives and
six Piper files selected for the first desktop package. It also records
per-voice redistribution status and a separate explicit review/approval record.
Its state is intentionally `bootstrap-blocked`; every measured `size_bytes`
and `sha256` is `null`, and no immutable Piper repository commit is pinned.
The sandbox where the initial investigation ran could not access the canonical
Vosk model host (`alphacephei.com`) or Piper voice repository
(`huggingface.co`), so it acquired no source bytes. This is an execution
sandbox limitation, not an upstream availability claim. The current GitHub
release dry run stops because the lock is deliberately inactive;
it does not establish that the hosts are unreachable from GitHub Actions.
Consequently, there are no verified archive hashes/ZIP contents or exact
Piper revision/model cards in this checkout yet.

The selected Piper candidates were changed from `ru_RU-irina-medium` and
`en_US-lessac-medium` to `ru_RU-denis-medium` and `en_US-joe-medium` after
reviewing Piper's pinned commercial-use guidance. That guidance lists both
medium voices in its `rdh`-based CC0 group. This is only an initial screening:
the exact immutable-revision cards and training lines still must be acquired
and checked, and redistribution approval remains false until that review is
recorded. No hash or permission is inferred from an installer or an older
build. `python setup_assets.py` and `python setup_assets.py --verify` therefore
continue to fail closed while the lock is inactive. Normal application startup
still does not download assets.

## Asset provenance rows

The Vosk catalog values below are publisher-reported display sizes, not exact
byte counts measured from the archives. The catalog lists the models under the
versions shown and labels their model license Apache 2.0. The exact archive
contents and embedded notices remain uninspected.

| Lock ID | Requested upstream asset | Version / immutable revision | Upstream size metadata | Measured bytes / SHA-256 | Verification status |
| --- | --- | --- | --- | --- | --- |
| `vosk_ru_archive` | [Official Vosk HTTPS archive](https://alphacephei.com/vosk/models/vosk-model-small-ru-0.22.zip) | `vosk-model-small-ru-0.22` | 45 MB, as listed by the [official Vosk model catalog at commit `f10f63bc6d751cf5c4198a7dc88515f40f2d7020`](https://github.com/alphacep/vosk-space/blob/f10f63bc6d751cf5c4198a7dc88515f40f2d7020/models.md) | Not measured; lock fields null | **Blocked** — archive not downloaded; members, root directory, notices, checksum/signature status at the file host, and two-download comparison not verified |
| `vosk_en_archive` | [Official Vosk HTTPS archive](https://alphacephei.com/vosk/models/vosk-model-small-en-us-0.15.zip) | `vosk-model-small-en-us-0.15` | 40 MB, as listed by the same [official Vosk model catalog](https://github.com/alphacep/vosk-space/blob/f10f63bc6d751cf5c4198a7dc88515f40f2d7020/models.md) | Not measured; lock fields null | **Blocked** — archive not downloaded; members, root directory, notices, checksum/signature status at the file host, and two-download comparison not verified |
| `piper_ru_model` | `rhasspy/piper-voices` · `ru/ru_RU/denis/medium/ru_RU-denis-medium.onnx` | No full commit SHA established | Not retrieved | Not measured; lock fields null | **Blocked** — exact revision, file existence at that revision, actual bytes, and upstream LFS metadata not verified |
| `piper_ru_config` | `rhasspy/piper-voices` · `ru/ru_RU/denis/medium/ru_RU-denis-medium.onnx.json` | No full commit SHA established | Not retrieved | Not measured; lock fields null | **Blocked** — exact revision, file existence at that revision, actual bytes, and upstream metadata not verified |
| `piper_ru_card` | `rhasspy/piper-voices` · `ru/ru_RU/denis/medium/MODEL_CARD` | No full commit SHA established | Not retrieved | Not measured; lock fields null | **Blocked** — exact card bytes and dataset/training statements not inspected |
| `piper_en_model` | `rhasspy/piper-voices` · `en/en_US/joe/medium/en_US-joe-medium.onnx` | No full commit SHA established | Not retrieved | Not measured; lock fields null | **Blocked** — exact revision, file existence at that revision, actual bytes, and upstream LFS metadata not verified |
| `piper_en_config` | `rhasspy/piper-voices` · `en/en_US/joe/medium/en_US-joe-medium.onnx.json` | No full commit SHA established | Not retrieved | Not measured; lock fields null | **Blocked** — exact revision, file existence at that revision, actual bytes, and upstream metadata not verified |
| `piper_en_card` | `rhasspy/piper-voices` · `en/en_US/joe/medium/MODEL_CARD` | No full commit SHA established | Not retrieved | Not measured; lock fields null | **Blocked** — exact card bytes and dataset/training statements not inspected |

The expected Piper repository is the one linked by the official Piper
[`VOICES.md`](https://github.com/OHF-Voice/piper1-gpl/blob/f1c573e11bb793b33ad027496fb7868b992685d7/docs/VOICES.md).
These paths are candidates, not proof that all six files exist together at a
particular immutable revision. The Piper documentation's example URL for a
different voice is not a revision for these selected files. No `main`, tag,
mirror, or fabricated commit has been substituted.

### Vosk checksum/signature finding

The reviewed official Vosk catalog at the commit linked above has no SHA-256,
checksum, or signature values alongside these model rows. The reviewed GitHub
release metadata for `alphacep/vosk-api` did not publish these model archives as
release assets. The canonical `alphacephei.com` host could not be accessed from
the original sandbox, so the presence or absence of a publisher
checksum/signature on that host or its official download response is **not
conclusively established**. An older GitHub dry run is not source-byte evidence
for this lock. No project-owned pin is activated.

If a maintainer later confirms that no authoritative publisher digest exists,
each archive needs two clean downloads from its exact canonical official HTTPS
URL. They must have identical byte counts and SHA-256 values; the archive
contents must then be independently inspected and validated. The active lock
schema requires `pin_basis: "project_pin_from_two_independent_canonical_downloads"`,
two matching size/hash evidence records, and `contents_validated: true`. This
is evidence recorded by the project, not a publisher-authenticated signature.

## Licensing audit — separate from byte integrity

This section records upstream statements and unresolved questions; it is not
legal advice and does not grant permission to use or redistribute an asset.

### Vosk

The official Vosk model catalog labels both selected small models **Apache 2.0**.
That is the upstream catalog statement for the models. Since the archives were
not acquired, their exact contents and any archive-level `LICENSE`, `NOTICE`,
or third-party training/data notices were not inspected. Recheck the notices in
the exact bytes before packaging.

### Piper engine versus voice/data

The official Piper project distinguishes the engine from its voice models:

- The Piper engine code is **GPL-3.0-or-later** ([official licensing guidance at
  commit `31c3011967fe18501621032937acdcd6bd358438`](https://github.com/OHF-Voice/piper1-gpl/blob/31c3011967fe18501621032937acdcd6bd358438/docs/LICENSING.md)).
- Piper says it makes no license grant over voice models. A voice's rights come
  from its training data and trainer, not from the engine's GPL license.
- A card's `License` line describes the voice's directly named dataset only;
  it does not settle the model weights or licenses inherited through
  fine-tuning. The training chain must be followed through the exact base
  voice cards. Whether trained weights are derivative works is described by
  Piper as unsettled.
- The card is the key provenance/licensing record. The official guidance says
  to ship the `MODEL_CARD` when redistributing a voice; an `.onnx` file is a
  redistribution, and an `.onnx.json` configuration is not a substitute for a
  card.

The exact cards and full training chains for the selected files have not yet
been acquired. The official [commercial-use guidance at commit
`31c3011967fe18501621032937acdcd6bd358438`](https://github.com/OHF-Voice/piper1-gpl/blob/31c3011967fe18501621032937acdcd6bd358438/docs/COMMERCIAL_USE.md)
lists `ru_RU-denis-medium` and `en_US-joe-medium` in its `rdh`-based CC0 group.
That is a strong candidate-screening result, but it is not a substitute for
checking that the exact pinned `MODEL_CARD` for each downloaded file names the
expected training lineage. The `rdh` base and each direct dataset must be
verified against the corresponding exact-revision cards before approval.

The previous voice candidates are deliberately no longer selected:

- The same official commercial-use guidance lists `irina` among datasets with
  **no documented license**. This is not a conclusion that rights do or do not
  exist; it is an avoidable uncertainty for the first installer.
- The official [voice licensing guidance](https://github.com/OHF-Voice/piper1-gpl/blob/31c3011967fe18501621032937acdcd6bd358438/docs/LICENSING.md)
  identifies `en_US-lessac-medium` with the Lessac Blizzard 2013 corpus and
  describes restrictions on use of the resulting synthesis. The Piper project
  says it holds no permission from Lessac Technologies/CSTR and makes no
  representation about rights from those recordings.
- Piper documents ongoing retraining: same-named files may have different base
  chains depending on the copy/revision. The exact card for the downloaded
  immutable revision is authoritative for identifying that copy.

Before activating Piper pins or publishing an installer, the exact-revision
cards and training lineage must be checked and a review record added for each
selected voice. The record should capture attribution/share-alike/non-commercial
or other obligations and any uncertainty. Seek qualified legal review where
needed. Do not treat the byte lock, Piper engine license, or a dataset license
as unrestricted rights to the ONNX weights or generated speech.

## What the implementation enforces

- `assets.lock.json` is a strict schema-versioned file outside ignored
  `assets/`. It must enumerate these exact eight assets; unknown, duplicate,
  missing, mutable-revision, malformed-size/hash, or unverified active entries
  are rejected. It stays inactive until bootstrap evidence is supplied.
  Per-voice redistribution status is separately validated; technical integrity
  verification does not imply or grant distribution approval.
- Desktop release packaging additionally requires an explicit reviewed
  permissive-status approval record for each selected Piper voice. The current
  `requires_maintainer_review` statuses fail that packaging gate; no release
  approval or rights conclusion is represented by the technical pins.
- `setup_assets.py` uses HTTPS-only requests, a lock-declared publisher-host
  allowlist for redirects, bounded streaming, exact incremental size/SHA-256
  checks, retries, unique same-filesystem temporary files, and verified atomic
  replacement. `--verify` is offline and never downloads.
- Vosk archives are inspected before extraction. The extractor rejects unsafe
  paths, links/special files, encryption, unsupported compression, duplicate
  or case-colliding names, and excessive member count, size, total expansion,
  path depth, or compression ratio. It stages and verifies the full extracted
  tree against the pinned archive before installation.
- Each selected Piper voice is installed as one validated model/config/card
  set. The card bytes are copied unchanged and packaged as
  `<voice>.MODEL_CARD`. Diagnostics and installer smoke checks require them.
- `.asset-cache/` and generated `assets/` remain outside Git. Release jobs
  download and verify the active lock before PyInstaller; the desktop build
  independently runs the offline verifier. Regular CI uses synthetic offline
  fixtures only and does not download model files.

These controls are implemented, but they cannot establish the identity of bytes
that were not available. Tests with fixture bytes are not upstream validation,
real-asset verification, or a successful packaging run.

## Bootstrap checklist

1. From an approved network environment, use only the canonical official Vosk
   HTTPS archive URLs above and the official `rhasspy/piper-voices` repository.
   Do not use an unrelated mirror or move a mutable branch reference into the
   lock.
2. For each Vosk model, search the publisher's official materials for a
   checksum/signature and inspect the actual archive. If no authoritative
   digest is published, download the canonical archive twice into independent
   clean temporary locations, compare both byte counts and SHA-256 values,
   inspect members and embedded notices, and record the two matching hashes,
   measured size, model root, and validation date.
3. For Piper, identify one full 40-hex repository commit containing all six
   exact paths. Download each file at that commit; record actual byte size and
   SHA-256; compare ONNX hashes/sizes with upstream LFS/content metadata where
   available. Read both unchanged `MODEL_CARD` files and follow each training
   chain to its base. Resolve or explicitly refer the licensing/redistribution
   concerns for maintainer review.
4. Only then replace the nulls in `assets.lock.json`, set the manifest active,
   and record provenance. Run `python -m unittest discover -s tests -v`,
   `python setup_assets.py`, `python setup_assets.py --verify`, the desktop
   bundle checks, and the installer smoke tests with the real locked bytes.
   Record those actual source and packaging results separately from fixture
   tests. Do not publish until both integrity and licensing review are complete.
