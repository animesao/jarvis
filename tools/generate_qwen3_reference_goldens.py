#!/usr/bin/env python3
"""Create independent Qwen3 tokenizer/chat-template goldens.

This development-only tool uses the Transformers *slow* Qwen2Tokenizer (the
Python regex + merges.txt implementation) and Transformers' Jinja renderer.
It never downloads assets: --asset-dir must contain the four pinned files.
The native runtime does not use this script or any of its Python packages.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from pathlib import Path
from typing import Any

REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"
ASSETS = {
    "tokenizer.json": (11_422_654, "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"),
    "tokenizer_config.json": (9_732, "d5d09f07b48c3086c508b30d1c9114bd1189145b74e982a265350c923acd8101"),
    "vocab.json": (2_776_833, "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910"),
    "merges.txt": (1_671_853, "8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5"),
}


def ordered_object(*fields: tuple[str, Any]) -> dict[str, Any]:
    """Store object fields as pairs so JSON readers cannot reorder them."""
    return {"fields": [[name, value] for name, value in fields]}


def to_python(value: Any) -> Any:
    if isinstance(value, dict) and set(value) == {"fields"}:
        fields = value["fields"]
        if not isinstance(fields, list):
            raise TypeError("ordered fields must be a list")
        result: dict[str, Any] = {}
        for pair in fields:
            if not isinstance(pair, list) or len(pair) != 2 or not isinstance(pair[0], str):
                raise TypeError("ordered object fields must be [string, value] pairs")
            if pair[0] in result:
                raise ValueError(f"duplicate ordered object key: {pair[0]}")
            result[pair[0]] = to_python(pair[1])
        return result
    if isinstance(value, list):
        return [to_python(item) for item in value]
    if isinstance(value, dict):
        return {key: to_python(item) for key, item in value.items()}
    return value


def tool_definition() -> dict[str, Any]:
    return ordered_object(
        ("type", "function"),
        ("function", ordered_object(
            ("name", "get_weather"),
            ("description", "Прогноз <здесь> & now\nCall \\\"now\\\""),
            ("parameters", ordered_object(
                ("type", "object"),
                ("properties", ordered_object(
                    ("city", ordered_object(("type", "string"))),
                    ("units", ordered_object(("type", "string"),
                                              ("enum", ["celsius", "fahrenheit"]))),
                    ("latency", ordered_object(("type", "number"),
                                                ("default", 1.25),
                                                ("minimum", -0.005),
                                                ("nullable", None))),
                )),
                ("required", ["city"]),
            )),
        )),
    )


def chat_cases() -> list[dict[str, Any]]:
    weather_args = ordered_object(
        ("city", "Челябинск"), ("unit", "°C"), ("count", 2), ("cached", False)
    )
    return [
        {
            "name": "plain_system_user",
            "messages": [
                {"role": "system", "content": "You are concise."},
                {"role": "user", "content": "Hi, Ada."},
            ],
            "options": {"add_generation_prompt": False, "enable_thinking": True},
        },
        {
            "name": "generation_prompt",
            "messages": [{"role": "user", "content": "Привет, мир!"}],
            "options": {"add_generation_prompt": True, "enable_thinking": True},
        },
        {
            "name": "explicit_reasoning",
            "messages": [
                {"role": "user", "content": "Compute 3 + 4."},
                {
                    "role": "assistant",
                    "content": "7",
                    "reasoning_content": "Let me add the values.\n",
                },
            ],
            "options": {"add_generation_prompt": False, "enable_thinking": True},
        },
        {
            "name": "thinking_tags",
            "messages": [
                {"role": "user", "content": "Explain briefly."},
                {
                    "role": "assistant",
                    "content": "prefix <think>\nFirst.\nSecond.\n</think>\n\nDone.",
                },
            ],
            "options": {"add_generation_prompt": False, "enable_thinking": True},
        },
        {
            "name": "tool_catalog",
            "messages": [
                {"role": "system", "content": "Use tools carefully."},
                {"role": "user", "content": "What's the weather?"},
            ],
            "options": {
                "add_generation_prompt": True,
                "enable_thinking": False,
                "tools": [tool_definition()],
            },
        },
        {
            "name": "tool_round_trip",
            "messages": [
                {"role": "user", "content": "What's the weather?"},
                {
                    "role": "assistant",
                    "content": "I will check.",
                    "reasoning_content": "Finding the local forecast.\n",
                    "tool_calls": [
                        {"function": {"name": "lookup", "arguments": weather_args}},
                        {"name": "record", "arguments": "{\"ok\": true, \"count\": 1}"},
                    ],
                },
                {"role": "tool", "content": "2 °C"},
                {"role": "tool", "content": "Clear"},
                {
                    "role": "assistant",
                    "content": "It is clear and 2 °C.",
                    "reasoning_content": "The responses agree.",
                },
            ],
            "options": {"add_generation_prompt": False, "enable_thinking": True},
        },
        {
            "name": "wrapped_tool_response",
            "messages": [
                {"role": "user", "content": "<tool_response>\nsource\n</tool_response>"},
                {"role": "assistant", "content": "The source says hi."},
            ],
            "options": {"add_generation_prompt": False, "enable_thinking": True},
        },
        {
            "name": "secondary_system_message",
            "messages": [
                {"role": "user", "content": "First."},
                {"role": "system", "content": "Additional policy."},
                {"role": "assistant", "content": "Understood."},
            ],
            "options": {"add_generation_prompt": False, "enable_thinking": True},
        },
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--asset-dir",
        type=Path,
        default=Path("models/qwen3/tokenizer"),
        help="local directory containing the pinned Qwen3 tokenizer assets",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("neural_runtime/tests/golden/qwen3_0.6b_reference.json"),
    )
    args = parser.parse_args()

    for name, (expected_size, expected_hash) in ASSETS.items():
        path = args.asset_dir / name
        contents = path.read_bytes()
        if len(contents) != expected_size:
            raise SystemExit(f"{path}: expected {expected_size} bytes, got {len(contents)}")
        actual_hash = hashlib.sha256(contents).hexdigest()
        if actual_hash != expected_hash:
            raise SystemExit(f"{path}: pinned SHA-256 mismatch: {actual_hash}")

    try:
        import jinja2
        import regex
        import transformers
        from transformers import Qwen2Tokenizer
        from transformers.models.gpt2.tokenization_gpt2 import bytes_to_unicode
    except ImportError as error:
        raise SystemExit(
            "Golden generation needs the optional Transformers/Jinja reference environment; "
            "it is not a runtime dependency."
        ) from error

    if transformers.__version__ != "4.52.4":
        raise SystemExit(f"Expected Transformers 4.52.4, found {transformers.__version__}")
    if jinja2.__version__ != "3.1.6":
        raise SystemExit(f"Expected Jinja2 3.1.6, found {jinja2.__version__}")
    if regex.__version__ != "2026.12.10":
        raise SystemExit(f"Expected regex 2026.12.10, found {regex.__version__}")

    tokenizer = Qwen2Tokenizer.from_pretrained(
        args.asset_dir,
        local_files_only=True,
        clean_up_tokenization_spaces=False,
    )
    if tokenizer.vocab_size != 151643 or len(tokenizer) != 151669:
        raise SystemExit("Reference tokenizer loaded an unexpected Qwen3 vocabulary size")

    samples = [
        ("empty", ""),
        ("english_hello", "Hello world"),
        ("english_punctuation_contractions", "Don't? I'm sure we're ready."),
        ("russian", "Привет, мир! Это Джарвис."),
        ("multilingual", "你好，世界。 مرحبا! Καλημέρα."),
        ("whitespace_and_lines", "  alpha\tbeta\r\n  gamma  "),
        ("unicode_whitespace", "\u00a0a\u2003b\u0085c"),
        ("nfc_decomposed", "Cafe\u0301 nai\u0308ve"),
        ("astral_and_emoji", "🧪🛰️ 𝄞"),
        ("core_special_tokens", "<|im_start|>user\nhi<|im_end|>"),
        ("added_non_special_token", '<tool_call>{"name": "x"}</tool_call>'),
        ("special_lookalike_text", "<|im_start| > is ordinary text"),
    ]
    token_vectors = []
    for name, text in samples:
        ids = tokenizer.encode(text, add_special_tokens=False)
        token_vectors.append({
            "name": name,
            "text": text,
            "input_ids": ids,
            "decoded": tokenizer.decode(
                ids, skip_special_tokens=False, clean_up_tokenization_spaces=False
            ),
            "decoded_skip_special": tokenizer.decode(
                ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
            ),
        })

    byte_to_symbol = bytes_to_unicode()
    byte_decode_vectors = []
    byte_samples = [
        ("invalid_continuation", bytes([0xe2, 0x28, 0xa1])),
        ("truncated_three_byte", bytes([0xe2, 0x82])),
        ("overlong_sequence", bytes([0xe0, 0x80, 0x80])),
        ("truncated_four_byte", bytes([0xf0, 0x90, 0x80])),
        ("invalid_leading_byte", bytes([0xff])),
        ("valid_astral", bytes([0xf0, 0x9f, 0xa7, 0xaa])),
    ]
    for name, raw_bytes in byte_samples:
        ids = [tokenizer.encoder[byte_to_symbol[byte]] for byte in raw_bytes]
        byte_decode_vectors.append({
            "name": name,
            "bytes": list(raw_bytes),
            "input_ids": ids,
            "expected_text": tokenizer.decode(
                ids, skip_special_tokens=False, clean_up_tokenization_spaces=False
            ),
        })

    chat_vectors = []
    for case in chat_cases():
        options = case["options"]
        rendered = tokenizer.apply_chat_template(
            to_python(case["messages"]),
            tokenize=False,
            add_generation_prompt=options["add_generation_prompt"],
            enable_thinking=options["enable_thinking"],
            tools=[to_python(item) for item in options.get("tools", [])] or None,
        )
        chat_vectors.append({**case, "expected_prompt": rendered})

    manifest_hashes = {
        name: {"size": size, "sha256": digest}
        for name, (size, digest) in ASSETS.items()
    }
    output = {
        "provenance": {
            "model": "Qwen/Qwen3-0.6B",
            "revision": REVISION,
            "assets": manifest_hashes,
            "reference": {
                "tokenizer": "Transformers Qwen2Tokenizer slow implementation",
                "chat_template": "Transformers apply_chat_template Jinja renderer",
                "transformers": transformers.__version__,
                "jinja2": jinja2.__version__,
                "regex": regex.__version__,
                "python": platform.python_version(),
                "tokenizer_class": type(tokenizer).__name__,
                "tokenizer_is_fast": tokenizer.is_fast,
            },
        },
        "token_vectors": token_vectors,
        "byte_decode_vectors": byte_decode_vectors,
        "chat_template_vectors": chat_vectors,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(output, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(f"Wrote {args.output} using Transformers {transformers.__version__} slow tokenizer")


if __name__ == "__main__":
    main()
