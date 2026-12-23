#!/usr/bin/env python3
"""Train and write the shipped local intent model.

Usage:
    python -m assistant_model.train [--output PATH] [--check]

The split is deterministic (SHA-256 of the utterance: 80% train / 20%
held-out), so re-running reproduces the same artifact and metrics. The
model is a small intent classifier, not a language model.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from .dataset import build_dataset
from .model import IntentModel, evaluate, train

_DEFAULT_OUTPUT = Path(__file__).resolve().parent / "model.json"
_SANITY = [
    ("привет", "greeting"),
    ("сколько будет 12 плюс 5", "math"),
    ("расскажи анекдот", "joke"),
    ("what time is it", "time"),
    ("переведи 20 градусов цельсия в фаренгейты", "convert_temperature"),
    ("кто ты", "who_am_i"),
]


def split_dataset(dataset: list[tuple[str, str]]) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    train_set: list[tuple[str, str]] = []
    test_set: list[tuple[str, str]] = []
    for pair in dataset:
        bucket = int(hashlib.sha256(pair[0].encode("utf-8")).hexdigest()[:8], 16) % 10
        (test_set if bucket < 2 else train_set).append(pair)
    return train_set, test_set


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=_DEFAULT_OUTPUT)
    parser.add_argument("--check", action="store_true", help="load and sanity-check an existing artifact")
    args = parser.parse_args(argv)

    if args.check:
        model = IntentModel.load(args.output)
        failures = [
            f"{text!r}: expected {expected}, got {model.predict(text)}"
            for text, expected in _SANITY
            if not model.predict(text) or model.predict(text)[0] != expected
        ]
        if failures:
            for failure in failures:
                print(f"sanity check failed: {failure}", flush=True)
            return 1
        print(
            f"intent model OK: {len(model.intents)} intents, "
            f"vocab={len(model.vocab)}, metrics={model.metrics}",
            flush=True,
        )
        return 0

    dataset = build_dataset()
    train_set, test_set = split_dataset(dataset)
    model = train(train_set)
    metrics = evaluate(model, test_set)
    model.metrics = {
        "dataset_examples": len(dataset),
        "train_examples": len(train_set),
        "test_examples": len(test_set),
        **metrics,
    }
    model.save(args.output)
    print(
        json.dumps(
            {
                "output": str(args.output),
                "intents": len(model.intents),
                "vocab": len(model.vocab),
                **model.metrics,
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
