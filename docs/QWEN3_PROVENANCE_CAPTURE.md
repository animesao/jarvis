# Qwen3 pinned provenance capture (H5.4.1)

This workflow is a bounded, tokenless acquisition audit for exactly
`Qwen/Qwen3-0.6B@c1899de289a04d12100db370d81485cdf75e47ca`. It runs on one
GitHub-hosted Ubuntu runner for pull requests that touch the provenance or native
Qwen3 intake contracts, and supports `workflow_dispatch` after the workflow is
available on the default branch. It does not change the normal CI workflow.

## Network and artifact boundaries

- The job fetches its public GitHub event source anonymously with TLS
  verification; it does not use `actions/checkout` credentials.
- The provenance tool makes one bounded GET to the canonical Hugging Face
  revision metadata endpoint. It supplies no authorization header, uses Python's
  normal certificate-verifying HTTPS handler and default proxy behavior, and
  does not configure an authentication or proxy override.
- The response must identify the exact repository and full pinned commit, list
  all six required paths, and provide bounded sizes and usable identities. A
  tree SHA is recorded only if the response actually exposes one.
- Payload requests occur only after those metadata checks and only for the
  existing allowlist: `config.json`, `model.safetensors`, `merges.txt`,
  `tokenizer.json`, `tokenizer_config.json`, and `vocab.json`. The runner
  measures memory and disk before the metadata call and checks metadata-derived
  sizes plus safety reserves before downloading. Per-file and aggregate byte
  caps, request timeouts, a 60-minute job timeout, and HTTPS-only bounded
  redirects limit the operation. Requests are not retried.
- Acquired bytes and native build output live in an isolated temporary
  directory outside the checkout. A failed checkpoint download is classified
  and its partial/final checkpoint bytes are removed; the sanitized diagnostic
  remains in the evidence JSON.
- Local streaming SHA-256 and Git blob SHA-1 calculations are compared
  independently with the canonical identity type that applies. Git blob SHA-1,
  an LFS `sha256:` OID/content digest, a Xet identifier, local file SHA-256,
  and the repository's existing lock expectations remain separate fields.

## Checks and evidence

Only after all six local files pass their upstream identity checks, the job runs
these offline checks against the temporary files:

1. `tools/download_qwen3_tokenizer.py --verify-only` for the four pinned
   tokenizer files.
2. The existing Python checkpoint intake validator.
3. The native Qwen3 tokenizer integration/golden test.
4. The native Qwen3 checkpoint structural validator and a bounded Safetensors
   header inventory.
5. A resource estimate based on the actual downloaded config, Safetensors
   ranges, and measured runner memory. It includes a 25% memory reserve, but
   this stage never materializes model weights or runs inference, even if an
   estimate would fit.

The seven-day Actions artifact contains only
`qwen3-provenance-evidence.json` and `qwen3-provenance-evidence.md`. These
include safe raw metadata, selected nonsensitive response headers, local/upstream
identities, resource samples, validation outcomes, and sanitized diagnostics.
A recursive privacy check rejects credentials, bearer/token-like values, and URLs
with query strings; it allows only an exact set of public tokenizer special-token
schema keys (such as `bos_token` and `eos_token`), while arbitrary token-suffixed
keys remain rejected. The package contains no model/tokenizer payload bytes,
credentials, signed URLs, or URL query strings. Generated evidence is not
committed automatically.

Offline parser, privacy, redirect-policy, resource-estimate, local identity,
checkpoint-lock, and fail-closed backend tests can be run without network access:

```sh
python3 -m unittest discover -s tests -p 'test_qwen3_provenance.py' -v
python3 -m unittest discover -s tests -p 'test_qwen3_checkpoint_intake.py' -v
python3 -m unittest discover -s tests -p 'test_backend_orchestration.py' -v
```

This stage is provenance plus structural validation only. It does not claim a
full model load, inference, numerical agreement, generation quality, or
application readiness. The checkpoint lock remains unmodified;
`tokenizer_assets_provenance_verified=false`,
`official_qwen3_0_6b_checkpoint_validated=false`, `native_model_path` and
`native_tokenizer_path` stay empty, and the app selects only `neural_runtime`.
Native application text readiness remains disabled.
