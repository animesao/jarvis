# Qwen3-0.6B chat-template renderer

## Supported source template

`Qwen3ChatTemplate` implements the chat-template profile stored in the pinned `tokenizer_config.json` from `Qwen/Qwen3-0.6B@c1899de289a04d12100db370d81485cdf75e47ca`. The decoded Jinja source is 4,168 UTF-8 bytes with SHA-256 `a55ee1b1660128b7098723e0abcd92caa0788061051c62d51cbe87d9cf1974d8`. `from_config()` refuses a different template. The C++ renderer is handwritten and deterministic: it does **not** interpret or execute Jinja.

```cpp
#include "jarvis/tokenizer/chat_template.h"
#include "jarvis/tokenizer/qwen3_tokenizer.h"

using namespace jarvis::tokenizer;

const auto tokenizer = Qwen3Tokenizer::load("models/qwen3/tokenizer");
const auto renderer = Qwen3ChatTemplate::from_config(tokenizer.config());
const std::vector<ChatMessage> messages{{"user", "Привет!"}};
const std::string prompt = renderer.render(messages); // add_generation_prompt defaults false
```

Messages use `ChatMessage { role, content, reasoning_content?, tool_calls }`. The supported roles are `system`, `user`, `assistant`, and `tool`; unsupported roles, invalid UTF-8, non-object tool definitions, and tool calls on non-assistant messages raise `TokenizerError`. This API intentionally accepts string message content, matching the text-only message branch; it does not represent image/audio/video payload objects.

## Rendered behavior

The implementation matches the pinned template's whitespace control and control-token bytes:

- A first `system` message is emitted before other messages. When tool definitions are supplied, its content is prepended to the tool instructions; the first system message is not emitted a second time in the message loop. Later `system` messages use the template's normal message form.
- `user` messages end in `<|im_end|>\n`. `assistant` messages end in `<|im_end|>\n`; a `tool` response is wrapped in `<tool_response>` and grouped with adjacent tool messages under one user turn.
- The last query index is found by scanning backward for the last `user` message that is not already wrapped by `<tool_response>...</tool_response>`. Assistant messages after that point get the template's thinking layout under the same `loop.last` / nonempty-reasoning conditions as the source.
- `reasoning_content`, when provided as a string, takes precedence. Otherwise, the renderer extracts reasoning from `<think>...</think>` using the source's first/last-close and newline-trimming rules.
- Tool calls accept either a direct name/arguments pair or a `function` object. String arguments are inserted verbatim as in the template; typed JSON arguments are serialized as JSON. The exact `tool_call` wrappers, newlines, tool response grouping, and turn endings are compared byte-for-byte against reference outputs.
- Tool definitions are inserted between `<tools>` markers using the pinned preamble and suffix. The template reference's JSON behavior is preserved: UTF-8 is emitted without ASCII escaping; object keys stay in caller-provided insertion order; arrays and objects use comma-space and colon-space; JSON control characters are escaped. `ChatJsonValue::Object` is an ordered field vector rather than an unordered map.
- `ChatTemplateOptions::add_generation_prompt` defaults to `false`, matching Transformers `apply_chat_template`. If enabled, `<|im_start|>assistant\n` is appended. `enable_thinking` defaults to `true` (equivalent to the template variable being absent for the final prompt); when explicitly false and a generation prompt is requested, the exact empty `<think>\n\n</think>\n\n` block is appended.

The renderer returns prompt bytes; tokenization is a separate operation. It never evaluates the downloaded template, calls Python/Jinja, or makes network requests. The full system/user, reasoning, tool-catalog, tool-call, grouped-tool-response, and thinking-disabled prompt fixtures are in `tests/golden/qwen3_0.6b_reference.json`; `jarvis_qwen3_tokenizer_integration_tests` checks the entire byte string against the Transformers/Jinja reference.

## Limits

- This is a deterministic renderer for the pinned template only; custom templates are rejected.
- Message content is a UTF-8 string, not a multimodal content-block representation.
- The renderer is not connected to an inference pipeline or the application's Python chat path. No inference or generation API is implied.
- The default options follow Transformers `apply_chat_template` rather than any application's desired prompt policy; callers can set options explicitly.
