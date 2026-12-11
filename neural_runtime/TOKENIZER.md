# Qwen3 tokenizer and chat-template status

## Stage F result

Stage F's native tokenizer and prompt renderer are implemented and checked against the pinned Qwen3-0.6B assets and checked-in reference goldens. The tokenizer/template remain standalone and are not connected to a model input pipeline. Stage G separately adds one callable C++ decoder layer, but the native runtime still has no full-model or generation pipeline; `model_loaded` remains `false`, the C ABI v1 is unchanged, and the application does not call this tokenizer.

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

The tokenizer and prompt renderer do not make `neural_runtime` an LLM. Stage G provides only an independent one-layer decoder API; the complete model stack, sampling, KV cache, generation, app integration, and model-level inference benchmarking remain unimplemented/out of scope.
