# Voice asset provenance, integrity, and licensing status

## Current status: lock remains blocked; installers are not releasable

`assets.lock.json` is schema version 3 and remains `bootstrap-blocked`: all
asset hash/size fields are null and Piper revision fields are unset. The
metadata-only provenance workflow succeeded in GitHub Actions run
[50049165539](https://github.com/animesao/jarvis/actions/runs/50049165539) on
source commit `853586f788bcd1767bb6b0107d34be775997463a`. GitHub reported the
`voice-assets-bootstrap-report` artifact as ID `17115290473`, size 6,175 bytes,
and digest `sha256:dff5d7989fbbbd9fa974d8705ea5c7ee056f26408fd0db3ab8646061f020635a`.
The artifact payload could not be downloaded and independently inspected in
this workspace (the GitHub artifact download returned EOF), so its report has
not been reconciled with the values below. Those values are candidate
measurements reported by the successful runner, **not accepted lock pins**.
The run deleted its model/archive payloads; no voice payload is tracked in Git.

There is also no separate Piper redistribution review. Both Piper policies and
the Vosk distribution policy remain at `requires_maintainer_review`, with
`distribution_approved: false` and no review record. The Release installers
workflow checks the combined distribution gate before downloading voice
payloads, and `tools/build_desktop.py` independently checks it before bundling.
The active-lock check also fails closed. No Windows installer, Debian package,
or GitHub release has been built or published from these assets. Keep release
blocked until the artifact is validated, exact Piper voice/model training-chain
reviews are completed, and the Vosk Apache 2.0 notice obligations are resolved.
Neither acquired Vosk archive contains a recognized license/notice/documentation
file; include applicable notices before redistribution.

Normal application startup does not download assets. `assets/` and
`.asset-cache/` remain outside Git. `setup_assets.py --verify` is offline, but
this checkout has no active pins or model payloads, so verification cannot yet
succeed.

## Candidate measurements reported by the provenance run

The successful run reported all six Piper paths below at immutable revision
`614fc090ceb399b07c52e6c9e4c8cc6523a44b9f` in
[`rhasspy/piper-voices`](https://huggingface.co/rhasspy/piper-voices), including
ONNX comparisons against Hugging Face LFS metadata and immutable-revision
measurements for configs/cards. Git blob IDs are separate identities, not
SHA-256 values. Because the report artifact was not downloaded and reconciled
in this workspace, treat every value in the table as **unverified candidate
metadata**; do not copy it into an active lock until the report digest, schema,
and records have been checked.

| Lock ID | Canonical source | Bytes | SHA-256 | Upstream identity / capture result |
| --- | --- | ---: | --- | --- |
| `vosk_ru_archive` | [Vosk small Russian 0.22 ZIP](https://alphacephei.com/vosk/models/vosk-model-small-ru-0.22.zip) | 46,236,750 | `961d5ff98a17f4aa6de69864d0aa71fa5bac682301d2b5d17a3f24c5c99a46d4` | Two independent canonical downloads matched; valid ZIP, 20 members, expected root `vosk-model-small-ru-0.22`, all required model files present |
| `vosk_en_archive` | [Vosk small English US 0.15 ZIP](https://alphacephei.com/vosk/models/vosk-model-small-en-us-0.15.zip) | 41,205,931 | `30f26242c4eb449f948e42cb302dd7a686cb29a3423a8367f99ff41780942498` | Two independent canonical downloads matched; valid ZIP, 20 members, expected root `vosk-model-small-en-us-0.15`, all required model files present |
| `piper_ru_model` | `ru/ru_RU/denis/medium/ru_RU-denis-medium.onnx` | 63,221,984 | `879bc365cb14d1380e3f5ed6044162ccf54c99f6161871569b7f830aec3ce841` | Git LFS SHA-256 and size matched; final HTTPS host `us.aws.cdn.hf.co`; Git blob ID `e8ab2c702a0bddc7e583fa1c95104de2b2a9dc2f` |
| `piper_ru_config` | `ru/ru_RU/denis/medium/ru_RU-denis-medium.onnx.json` | 6,196 | `5891b94580ae739a8cdc5d17591db6800333f85164d13599aca893883d99b9eb` | Git-blob metadata at the pinned revision; blob ID `59da8d82e1416c9b53095278419c410ad2ed324b` |
| `piper_ru_card` | `ru/ru_RU/denis/medium/MODEL_CARD` | 418 | `917110d5056810771fd3daea2644bbadf1341816b7631f2043b33be245903432` | Git-blob metadata at the pinned revision; blob ID `a97e89d1da2fcbced2e4a42ac49a670a1c19c8a8` |
| `piper_en_model` | `en/en_US/joe/medium/en_US-joe-medium.onnx` | 63,221,984 | `abf4b998e34045cbd00eaf050de2de620f81ded6eb8b85a24b022a1c2b3f08d2` | Git LFS SHA-256 and size matched; final HTTPS host `us.aws.cdn.hf.co`; Git blob ID `c76ff7ea7f1563cce0c9ae9f97fb5da902fb469f` |
| `piper_en_config` | `en/en_US/joe/medium/en_US-joe-medium.onnx.json` | 6,284 | `9b91a652090ffa8a49e36569afa9acc8ead2b3a22a950e8e6ca11914f3e85d56` | Git-blob metadata at the pinned revision; blob ID `90f6ac5044e52f9353bb80d0dd61839b89d89d26` |
| `piper_en_card` | `en/en_US/joe/medium/MODEL_CARD` | 423 | `4b319248135916e8f5433ce7a9fe5271026b05cb598bab05807b22cb17fd129b` | Git-blob metadata at the pinned revision; blob ID `d6c9dc095927749342e44c7f5cf99432ff91a3d9` |

The runner report said the Piper model redirects were `huggingface.co` →
`us.aws.cdn.hf.co`, while config/card requests ended at `huggingface.co`. The
Vosk hashes were reported as project measurements from two matching transfers,
not publisher signatures. The checked catalog rows and archive response
metadata reportedly had no authoritative SHA-256; this is a bounded-source
finding, not proof that no publisher checksum exists elsewhere.

The report said neither Vosk ZIP contained a recognized `LICENSE`, `NOTICE`,
attribution, or documentation file, and that the official model catalog labels
the selected models Apache 2.0. Review the exact obligations and ensure
appropriate license/notice material is included before distribution.

## Exact Piper MODEL_CARD findings — not a permission decision

The runner report says the unchanged cards at that commit were validated and
parsed. It reports that both cards identify the dataset URL as
`https://github.com/OHF-Voice/voice-datasets` and state `License: CC0` in a
bulleted Dataset section. The cards' Training sections reportedly say:

> Finetuned from the rdh base model (medium quality; nl_BE, one Flemish
> speaker, CC0), with MRD and SDP. Default inference settings are noise_scale
> 0.5 and noise_w 0.333. Requires Piper 1.5 or higher.

The parser was corrected to recognize the Markdown-bulleted dataset license
and the card's unlabelled “Finetuned from” training line. The extracted training
text identifies an `rdh` base, but the capture did not acquire an exact
revision `rdh` base MODEL_CARD or independently review the complete training
chain. The selected cards have no separately parsed base-model license or
required-attribution section. These card facts and the CC0 dataset statement do
not, by themselves, grant rights to redistribute the resulting ONNX weights or
synthesized speech.

Piper distinguishes the engine from its voice models:

- The Piper engine is **GPL-3.0-or-later** ([official licensing guidance at
  commit `31c3011967fe18501621032937acdcd6bd358438`](https://github.com/OHF-Voice/piper1-gpl/blob/31c3011967fe18501621032937acdcd6bd358438/docs/LICENSING.md)).
- Piper states it makes no license grant over voice models. A card's dataset
  license does not settle model-weight rights or licenses inherited through
  fine-tuning; whether trained weights are derivative works is described by
  the project as unsettled.
- The official guidance says to ship each voice's `MODEL_CARD` when
  redistributing it. The asset installer and package diagnostics preserve and
  require the exact pinned cards.
- The official [commercial-use guidance at the same pinned documentation
  commit](https://github.com/OHF-Voice/piper1-gpl/blob/31c3011967fe18501621032937acdcd6bd358438/docs/COMMERCIAL_USE.md)
  lists both selected voices in its `rdh`-based CC0 group. This is useful
  screening, not a substitute for exact-card/base-card review or maintainer
  approval.

The previous candidates remain excluded: Piper's guidance lists `irina` among
voices with no documented license, and identifies `en_US-lessac-medium` with
the Lessac Blizzard 2013 corpus and restrictions described by Piper. The
current candidates were selected to reduce those known uncertainties, not to
claim their redistribution is approved.

## What the implementation enforces

- The strict schema describes these eight assets, but every checked-in pin is
  intentionally null and the lock remains `bootstrap-blocked`. The candidate
  provenance values above have not been reconciled with the report artifact and
  are not enabled for retrieval.
- Piper `redistribution_policy` and the separate `vosk_distribution_policy`
  remain unapproved. `setup_assets.py` refuses retrieval/verification while the
  lock is blocked; even a later active lock will not grant redistribution
  rights or bypass the separate release approval gate.
- The Release installers workflow calls `require_distribution_approval()` in
  a shared preflight before either platform installs dependencies or fetches
  voice payloads. That gate requires an active
  lock and explicit approved review records for both Piper voices and Vosk; the
  desktop build repeats it. The current blocked lock and pending decisions both
  fail closed.
- `setup_assets.py` uses HTTPS-only requests, the lock's exact host allowlist,
  bounded streaming, incremental size/SHA-256 checks, retries, unique
  same-filesystem temporary files, and verified atomic replacement. `--verify`
  is offline and never downloads.
- Vosk archives are safely inspected/extracted with limits on paths, links,
  member count, decompression, and total expanded bytes. Piper model/config/card
  triplets are verified as a set; cards are copied unchanged and packaged as
  `<voice>.MODEL_CARD`.
- Regular CI uses synthetic fixtures and does not download voice models. The
  provenance workflow run succeeded, but its report artifact has not been
  inspected here and it is not a desktop installer build or smoke test. No
  Windows `.exe` or Linux `.deb` has been produced by this work.

## Remaining work before a 0.1.0 installer release

1. Download artifact ID `17115290473` from run `50049165539`, verify its ZIP
   digest against GitHub's metadata (`sha256:dff5d7989fbbbd9fa974d8705ea5c7ee056f26408fd0db3ab8646061f020635a`),
   validate its schema, and reconcile every report record with the candidate
   values above. GitHub's metadata says the artifact expires at
   `2026-12-24T12:10:47Z`; the attempted download in this workspace returned
   EOF. Do not activate pins until this verification passes.
2. Separately review the exact Denis/Joe cards, retrieve and review the
   exact-revision `rdh` base card and complete training chain, resolve any
   attribution or other obligations, and record dated per-voice decisions in
   `assets.lock.json`. Do not set `distribution_approved: true` or use
   `permissive` status without that review.
3. Review the Vosk Apache 2.0 catalog claim and obligations for the exact
   archives, which reportedly contain no recognized license/notice files.
   Include applicable notices in the installed package and add an explicit
   Vosk review record. Activate the lock only after verified provenance and
   the required Piper/Vosk reviews are complete.
4. On approved build runners, stage the approved pinned files, run `python
   setup_assets.py --verify`, build the Windows x64 setup `.exe` and Ubuntu
   22.04 x86-64 `.deb`, generate and verify SHA-256 checksums, then complete
   both automated installer smoke tests. Real-asset installer results remain
   unknown; synthetic CI is not a substitute.
5. Complete physical offline RU/EN speech/audio checks on Windows and Linux.
   Publish version `0.1.0` only after required CI, provenance, distribution,
   installer, checksum, and smoke checks pass. Do not infer release readiness
   from the successful workflow status or artifact metadata digest alone.
