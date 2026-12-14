# Native Qwen3-0.6B tokenizer implementation

## Pinned source profile

The implementation intentionally supports one tokenizer revision:

- Model: `Qwen/Qwen3-0.6B`
- Revision: `c1899de289a04d12100db370d81485cdf75e47ca`
- Tokenizer class recorded by the snapshot: `Qwen2Tokenizer`
- `tokenizer.json` model: byte-level BPE
- Base vocabulary: 151,643 IDs (`0..151642`)
- Ranked merges: 151,387
- Added-token entries: 26 (`151643..151668`)

The inspected tokenizer graph is not inferred from a generic BPE preset: its normalizer is NFC; its pre-tokenizer is `Sequence(Split(regex, Isolated), ByteLevel)`; its post-processor and decoder are ByteLevel; the model is BPE with no dropout, unknown-token fallback, continuing prefix, end-of-word suffix, byte fallback, `fuse_unk`, or ignored merges. The exact Split expression is stored and checked in `src/tokenizer/qwen3_tokenizer.cpp`. `merges.txt` has a `#version: 0.2` header; subsequent `#`-prefixed token fragments are ordinary BPE data and are not discarded as comments.

## Asset integrity and bounded loading

Use `tools/download_qwen3_tokenizer.py` to fetch the four source files into `models/qwen3/tokenizer/`. That path is ignored by Git, so model assets never enter the patchset. The downloader is pinned to the revision above and streams to `.part`, enforces a maximum size, verifies exact size and SHA-256, then atomically renames the file. `--verify-only` performs no network access; `--force` redownloads verified files.

### H5.4 current-checkout observation

In the H5.4 audit checkout, `models/qwen3/tokenizer/` and the pinned model's default Hugging Face cache were absent. The offline `--verify-only` command stopped at missing `tokenizer.json`; it made no network request. The integrity table and H5.2 measurement path below are historical evidence about then-present local payloads, not assets available in this checkout and not immutable upstream provenance. See [`H5.4_OFFLINE_AUDIT.md`](H5.4_OFFLINE_AUDIT.md) for the current evidence boundary.

| File | Local bytes | Local SHA-256 | Local Git blob SHA-1 |
|---|---:|---|---|
| `tokenizer.json` | 11,422,654 | `aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4` | `949e1ec83f61520a25c75426edc4a43acc36f29a` |
| `tokenizer_config.json` | 9,732 | `d5d09f07b48c3086c508b30d1c9114bd1189145b74e982a265350c923acd8101` | `417d038a63fa3de29cfde265caedae14d1a58d92` |
| `vocab.json` | 2,776,833 | `ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910` | `4783fe10ac3adce15ac8f358ef5462739852c569` |
| `merges.txt` | 1,671,853 | `8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5` | `31349551d90c7606f325fe0f11bbb8bd5fa0d7c7` |

The loader has independent upper bounds (16 MiB, 1 MiB, 4 MiB, and 2 MiB respectively), checks the exact pinned sizes and SHA-256 values before parsing, then rejects unsupported JSON structure, BPE settings, special-token policy, vocabulary IDs, metadata, or merge ordering with `TokenizerError` and a typed error code. It cross-checks `tokenizer.json`'s embedded vocabulary with `vocab.json`, the ordered merge array with `merges.txt`, and the added-token metadata with `tokenizer_config.json`. The offline loader has no network behavior.

H5.2 identity/provenance note: the table records measurements of the four local files at `/tmp/arena-coding-uploads`. Git blob IDs were calculated from the required Git object bytes (`blob <decimal-size>\0<file-bytes>`) and independently cross-checked against `git hash-object`; these are local content identities only. The three non-`tokenizer.json` blob IDs coincide with user-supplied mirror identifiers, which is corroboration only. The local `tokenizer.json` size and SHA-256 also match the supplied expected values, but neither that match nor cross-file tokenizer consistency establishes upstream origin. The canonical Hugging Face commit tree could not be independently queried in this environment; **none** of the four local blob IDs has been verified against the canonical tree at `Qwen/Qwen3-0.6B@c1899de289a04d12100db370d81485cdf75e47ca`. Therefore `tokenizer_assets_provenance_verified=false` remains unchanged. No model weight/checkpoint files are bundled or implied by this tokenizer verification.

## Four-property trust assessment (H5.2 status)

These are separate gates; a pass in one column does not satisfy another. The offline verifier was run as `python3 tools/download_qwen3_tokenizer.py --verify-only --output-dir /tmp/arena-coding-uploads` and checked all four files without network access.

| Property | H5.1 result | Evidence and limit |
| --- | --- | --- |
| Local integrity | **Established against the checked-in manifest** | All four local files match the recorded byte sizes and SHA-256 values. This proves equality to the repository's manifest, not that the manifest itself came from an independent upstream source. |
| Compatibility with pinned tokenizer configuration | **Validated by current native tests** | The loader checks sizes, hashes, tokenizer graph/config, special-token metadata, and vocab/merge parity. Strict-asset Debug and Release CTest included the asset-backed tokenizer suite. |
| Independent reference-golden correctness | **Validated by current native tests** | C++ tests matched checked-in expected IDs/decodes and complete Jinja-rendered prompt bytes generated with the separate Transformers 4.52.4 slow `Qwen2Tokenizer`/Jinja path. This compares behavior to an independent implementation; because the fixture records local snapshot hashes, it does not authenticate those source bytes. |
| Immutable-upstream provenance | **Not established; `tokenizer_assets_provenance_verified=false`** | H5.2 computed the correct local Git blob IDs for all four files, but could not compare them with the canonical commit tree. Three IDs coincide with supplied mirror IDs; this is corroboration only. No local size, SHA-256, Git object ID, config check, or reference test independently proves upstream provenance. |

To close the last gate, preserve an authoritative record tying **each exact path** to `Qwen/Qwen3-0.6B@c1899de289a04d12100db370d81485cdf75e47ca`, including immutable revision/tree identity and a trustworthy per-file byte identity for all four assets. Then independently compare each local file's bytes with those identities (or with a separately obtained, independently authenticated copy). In particular, obtain an independent `tokenizer.json` body or digest tied to that exact revision; its locally calculated SHA-256 and cross-file consistency are insufficient. Resolver ETags/Git blob IDs must not be relabeled as SHA-256 unless their semantics are explicitly established. Until that evidence is reviewed and a separate code change updates the gate, the provenance flag remains false.

## Unicode, pre-tokenization, and BPE

- `tools/generate_unicode_tables.py` generates the committed `src/tokenizer/unicode_tables.inc` from Python's Unicode Character Database. The table is Unicode 14.0.0 (the checked-in source records the version). It contains letter/number/mark/connector ranges, canonical decompositions, combining classes, compositions, and the limited folds needed by the pinned case-insensitive contraction expression. Runtime code does not call Python, ICU, or an operating-system Unicode API.
- UTF-8 decoding rejects overlong encodings, surrogates, out-of-range scalars, and truncated sequences. Text normalization is canonical NFC, not NFKC. The byte-level decoder follows the configured `errors: "replace"` behavior for malformed decoded byte sequences.
- The Qwen3 Split regex is implemented against Unicode letter/number/whitespace categories, with the contractions, optional prefixes, punctuation/newline handling, and greedy whitespace alternatives represented explicitly. It is not replaced by whitespace splitting or an ASCII-only approximation.
- GPT-2/Qwen byte-to-Unicode mapping is bijective across all 256 byte values. Each pre-tokenized UTF-8 byte becomes its byte-alphabet vocabulary symbol, then the BPE implementation applies the actual ordered rank table. Equal-rank merges are resolved left-to-right. There is no runtime BPE cache or unbounded third-party cache.
- The 26 added tokens retain every `single_word`, `lstrip`, `rstrip`, `normalized`, and `special` flag. Matching is performed separately for unnormalized and normalized spellings; word boundaries and Unicode whitespace behavior are respected. `skip_special_tokens` drops only entries whose `special` flag is true—non-special added tokens such as `<tool_call>` are not reclassified.

`encode()` validates UTF-8 and returns token IDs without automatic BOS/EOS insertion or implicit truncation. `decode()` accepts IDs from the base vocabulary and added-token table, applies replacement semantics to invalid byte sequences, and rejects out-of-range IDs. Cleanup of tokenization spaces is disabled as required by the pinned config.

## Independent reference goldens

`tests/golden/qwen3_0.6b_reference.json` is generated by `tools/generate_qwen3_reference_goldens.py` from the four local assets. The script uses:

- `transformers==4.52.4`, `Qwen2Tokenizer` **slow** implementation (`tokenizer_is_fast: false`) for IDs, decoding, and malformed-byte vectors; this code path uses the Python regex + `vocab.json` + ranked `merges.txt` implementation, not the native C++ code or the Rust fast tokenizer.
- `transformers.apply_chat_template` with the snapshot's configured Jinja template for complete prompt-byte strings; it is an external template-renderer oracle, not template code executed by the C++ implementation.
- Recorded reference environment: Python 3.11.2, Jinja2 3.1.6, `regex` 2026.12.10. The fixture records all four asset sizes/hashes and the exact model revision.

Regenerate offline (the optional development environment must already have those packages installed):

```sh
python3 tools/generate_qwen3_reference_goldens.py \
  --asset-dir models/qwen3/tokenizer \
  --output neural_runtime/tests/golden/qwen3_0.6b_reference.json
```

The native CTest integration test compares the full token-ID arrays, decoded output, special-token skipping, malformed-byte replacement, and complete rendered prompt bytes. These checked-in expected values are not results from the earlier exploratory comparison; they are generated through the pinned slow reference and Jinja path above, with explicit provenance in the fixture.

## Scope

This document describes the native tokenizer/template component, now exposed through additive tokenizer and experimental token-ID-to-text C API entry points; it remains separate from model loading. The experimental Python bridge binds tokenization, template rendering, and incremental decoded generation, while the application adapter keeps text readiness disabled until the tokenizer is ready, the text API/capability is available, and an official checkpoint has been verified. The H5.2 audit recorded size/hash, structural, and independent reference-golden checks against then-present local tokenizer files outside this checkout; their immutable-revision provenance remained unverified. In the current H5.4 checkout, no tokenizer or checkpoint payload is available, so those asset-backed checks could not be rerun. The official model checkpoint also remains unverified. A fresh runtime still reports `model_loaded: false` until a local checkpoint is fully loaded and validated. See [`CHAT_TEMPLATE.md`](CHAT_TEMPLATE.md) for prompt rendering and [`API.md`](API.md), [`QWEN3_MODEL.md`](QWEN3_MODEL.md), and [`BUILD.md`](BUILD.md) for inference boundaries and tests.
