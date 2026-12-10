#!/usr/bin/env python3
"""Скачивание ассетов для голосового режима: Vosk-модели, Piper, голоса.

  python setup_assets.py            # всё (~250 МБ)
  python setup_assets.py --vosk     # только распознавание
  python setup_assets.py --piper    # только озвучка
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
import tarfile
import tempfile
import urllib.request
import zipfile

ROOT = os.path.dirname(os.path.abspath(__file__))
ASSETS = os.path.join(ROOT, "assets")

VOSK = {
    "ru": ("https://alphacephei.com/vosk/models/vosk-model-small-ru-0.22.zip", "vosk-ru"),
    "en": ("https://alphacephei.com/vosk/models/vosk-model-small-en-us-0.15.zip", "vosk-en"),
}

PIPER_DOCS = "https://github.com/OHF-Voice/piper1-gpl"

VOICES = [
    "https://huggingface.co/rhasspy/piper-voices/resolve/main/ru/ru_RU/irina/medium/ru_RU-irina-medium.onnx",
    "https://huggingface.co/rhasspy/piper-voices/resolve/main/ru/ru_RU/irina/medium/ru_RU-irina-medium.onnx.json",
    "https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/lessac/medium/en_US-lessac-medium.onnx",
    "https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/lessac/medium/en_US-lessac-medium.onnx.json",
]


def _download(url: str, dest: str) -> None:
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        print(f"  ✓ уже есть: {os.path.basename(dest)}")
        return
    print(f"  ↓ {os.path.basename(dest)} …", flush=True)
    tmp = dest + ".part"
    urllib.request.urlretrieve(url, tmp)
    os.replace(tmp, dest)
    print(f"  ✓ {os.path.basename(dest)} ({os.path.getsize(dest)//1024//1024} МБ)")


def get_vosk() -> None:
    for lang, (url, folder) in VOSK.items():
        target = os.path.join(ASSETS, folder)
        if os.path.isdir(target) and os.listdir(target):
            print(f"  ✓ уже есть: {folder}")
            continue
        with tempfile.TemporaryDirectory() as td:
            zpath = os.path.join(td, "m.zip")
            _download(url, zpath)
            print(f"  распаковка {folder} …")
            with zipfile.ZipFile(zpath) as z:
                z.extractall(td)
            inner = next(
                d for d in os.listdir(td)
                if os.path.isdir(os.path.join(td, d)) and d.startswith("vosk-model")
            )
            os.makedirs(target, exist_ok=True)
            shutil.move(os.path.join(td, inner), os.path.join(target, inner))
        print(f"  ✓ {folder} готова")



def get_voices() -> None:
    """Голоса Piper (сам движок ставится из requirements.txt: piper-tts)."""
    try:
        import piper  # noqa: F401
        print("  ✓ движок Piper установлен (piper-tts)")
    except Exception:  # noqa: BLE001
        print("  ⚠ piper-tts не установлен — выполните: pip install -r requirements.txt")
    vdir = os.path.join(ASSETS, "piper-voices")
    os.makedirs(vdir, exist_ok=True)
    for url in VOICES:
        _download(url, os.path.join(vdir, os.path.basename(url)))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vosk", action="store_true")
    ap.add_argument("--piper", action="store_true")
    args = ap.parse_args()
    only = args.vosk or args.piper

    os.makedirs(ASSETS, exist_ok=True)
    if not only or args.vosk:
        print("== Распознавание речи (Vosk) ==")
        get_vosk()
    if not only or args.piper:
        print("== Озвучка (Piper) ==")
        get_voices()
    print("\nГотово. Запуск: python desktop/run.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
