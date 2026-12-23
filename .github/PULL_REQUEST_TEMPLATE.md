## What changed

<!-- Describe the change and the problem it solves. -->

## Readiness / gates

- [ ] I did not weaken any provenance or readiness gate
      (`tokenizer_assets_provenance_verified`,
      `official_qwen3_0_6b_checkpoint_validated` stay `false`).
- [ ] No fallback to Ollama / Transformers / cloud inference was added.
- [ ] No model weights or voice assets were committed.

## Verification

- [ ] `python3 -m unittest discover -s tests` passes
- [ ] C++ build + `ctest` passes (or the tokenizer-assets skip is the only one)
- [ ] Docs updated if behaviour or readiness changed (`docs/STATUS.md` etc.)
