# Qwen3 tokenizer and chat-template status

## Stage F result

Stage F's native tokenizer and prompt renderer are implemented and checked against the pinned profile, local asset hash manifest, and checked-in reference goldens. H5 exposes them through additive C ABI and experimental Python bridge calls and connects incremental generated token IDs to UTF-8 text chunks. The H3 Native application adapter still does not use this boundary for `reply(messages, language)`; the app remains fail-closed until every tokenizer file is independently verified against the immutable revision and the official model checkpoint is validated. The native runtime starts with `model_loaded: false` and changes it only after a local model has been fully loaded and validated. See [`APPLICATION_INTEGRATION.md`](APPLICATION_INTEGRATION.md) for current app-level scope.

Tokenizer source: [`Qwen/Qwen3-0.6B`](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca), revision `c1899de289a04d12100db370d81485cdf75e47ca`.

The four source assets live in the ignored local directory `models/qwen3/tokenizer/`; they are deliberately not committed. Download and verify them with the standard-library-only script:

```sh
python3 tools/download_qwen3_tokenizer.py
python3 tools/download_qwen3_tokenizer.py --verify-only
```

The downloader refuses other revisions and checks each file's exact byte size and SHA-256. The C++ loader independently repeats the size and hash checks, then validates the tokenizer JSON profile and cross-checks the embedded vocabulary/merge ranks against `vocab.json` and `merges.txt`. It does not evaluate the chat-template Jinja source.

## Native API

```cpp
#include "jarvis/tokenizer/qwen3_tokenizer.h"
#include "jarvis/tokenizer/chat_template.h"

using namespace jarvis::tokenizer;

const Qwen3Tokenizer tokenizer = Qwen3Tokenizer::load("models/qwen3/tokenizer");
const auto ids = tokenizer.encode("Привет, мир!");
const std::string text = tokenizer.decode(ids);

const auto renderer = Qwen3ChatTemplate::from_config(tokenizer.config());
const std::vector<ChatMessage> messages{{"user", "Привет!"}};
const std::string prompt = renderer.render(messages); // no generation prompt by default
```

No BOS/EOS token is automatically inserted for this profile. Prompt rendering is a separate C++ API; it returns bytes and does not invoke tokenization. The library uses only C++20 and the standard library at runtime—no Transformers, Hugging Face Tokenizers, Python bridge, ICU, SentencePiece, subprocess, or local service.

## Verification

- `jarvis_tokenizer_tests` — Unicode/NFC, UTF-8 and byte mapping, ranked BPE, Qwen3 pre-tokenizer, typed config errors, and added-token metadata semantics.
- `jarvis_qwen3_tokenizer_integration_tests` — loads the actual four pinned assets, checks cross-file structure and hashes, compares token-ID/decode vectors against a separate Transformers **slow** tokenizer reference, compares full prompt bytes against the Jinja reference, and checks malformed-byte replacement.
- `JARVIS_REQUIRE_QWEN3_TOKENIZER_ASSETS=ON` makes CMake fail if official local assets are missing; without it, the asset integration test is reported as skipped when assets are absent. The unit suite always runs.
- Golden provenance and the offline regeneration command are recorded in [`TOKENIZER_IMPLEMENTATION.md`](TOKENIZER_IMPLEMENTATION.md) and `tests/golden/qwen3_0.6b_reference.json`.

The native C ABI/Python bridge provides tokenizer loading, exact pinned chat-template rendering, prompt encoding, and greedy decoded-text streaming with incremental UTF-8 replacement behavior. Text streams also support bounded exact UTF-8 stop sequences across decoded chunk boundaries; matched strings and all later output are suppressed. The Native adapter routes Desktop/Web chat through this API only after its existing gates pass. Immutable-revision provenance of all supplied tokenizer files is still outstanding, no official checkpoint has been validated, and no local checkpoint is available, so Native text/chat readiness remains false. Non-greedy sampling is implemented in the C++ model and exposed through the text-generation options ABI, but the application adapter still uses greedy defaults. The checkpoint revision and expected weight identity are separately pinned in the artifact lock, but neither canonical weight provenance nor a verified local checkpoint is available. The four distinct tokenizer trust properties and required provenance evidence are listed in [`TOKENIZER_IMPLEMENTATION.md`](TOKENIZER_IMPLEMENTATION.md).
