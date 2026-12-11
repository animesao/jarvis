# Tokenizer and Chat Template Status

## Current status

No tokenizer code, tokenizer assets, or chat-template renderer exists in `neural_runtime`. There are no official Qwen3 tokenizer files or expected-token test vectors in this repository. Text generation therefore cannot run.

## Required implementation

The target is compatibility with the official files supplied alongside the Qwen3 checkpoint. The native implementation must cover byte-level preprocessing, Unicode handling, merge ranks, special-token recognition, token IDs, decode behavior, and the exact configured Qwen3 chat template. It must not silently fall back to whitespace splitting or use a Transformers/Tokenizers runtime.

The implementation should include verified vectors for Russian, English, punctuation, whitespace, byte/unicode edge cases, special tokens, and encode/decode round trips for ordinary text. Special tokens must be treated distinctly from text that merely resembles their printable spelling.

## Chat messages

The app contract is intended to remain `[{"role":"system|user|assistant", "content":"..."}, ...]`. The runtime must render roles, turn endings, assistant generation prefix, and supported thinking/non-thinking behavior according to the official template/configuration. No custom template has been substituted yet.
