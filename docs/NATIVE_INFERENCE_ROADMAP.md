# Native inference completion plan

## Goal

All learned inference used by J.A.R.V.I.S. should run behind versioned native APIs, shared by Desktop and Web, with no Python inference provider, subprocess engine, cloud inference, or silent fallback. The native boundary must cover LLM generation, speech recognition, and speech synthesis. Audio device access and UI orchestration may remain in Python, but model execution and streaming state belong to native components.

This is a staged engineering target, not a claim that the current application already meets it.

## Current baseline

- **LLM:** Desktop and Web route free-form text through `NativeBackendAdapter` → `neural_runtime` only. The native Qwen3 model, tokenizer/template, and incremental text bridge are implemented, but the checked-in model/tokenizer paths are empty, no official checkpoint is present, and independent provenance/checkpoint gates remain false. Text readiness is intentionally fail-closed.
- **Speech recognition:** `desktop/stt.py` imports the Python Vosk package and consumes its local model. Wake-word detection and speech transcription therefore do not use `neural_runtime`.
- **Speech synthesis:** `desktop/tts.py` calls the Python Piper package in-process for frozen builds, otherwise may launch its CLI/subprocess. It consumes local ONNX voices; this is not a J.A.R.V.I.S.-owned native speech implementation.
- **Audio I/O:** microphone capture and playback use Python `sounddevice`/NumPy. This is device I/O rather than learned inference and can remain an outer adapter if it feeds native PCM APIs.
- **Voice assets:** A successful [metadata-only provenance run](https://github.com/animesao/jarvis/actions/runs/50049165539) reported candidate Vosk/Piper hashes and a Piper revision, but the artifact payload has not been independently validated in this workspace. `assets.lock.json` stays `bootstrap-blocked` with null pins; separate Piper redistribution and Vosk notice reviews also remain pending. No voice-model files are in this checkout.

## Workstreams and acceptance gates

### 1. Native LLM completion

- **Implemented in this increment:** bounded exact UTF-8 stop sequences flow through C++ → additive versioned C ABI → Python bridge → shared application adapter/config, with prefix withholding and early stop status. An experimental C++-only Qwen3 sampler now supports seeded temperature/top-k/top-p generation with synthetic tests; it is not exposed through the C ABI, bridge, or application path.
- **Done at the C ABI/bridge layer:** sampled generation (temperature/top-k/top-p, optional seed) is exposed through an additive, `struct_size`-versioned extension of `jarvis_text_generation_options` and `bridge.begin_text_generation`/`begin_chat_generation`, with validation and deterministic seeded streams. The application adapter still uses greedy defaults; wiring sampling into `NativeBackendAdapter`/config is a separate, still-pending step. Readiness/provenance gates are unchanged.
- Independently verify immutable tokenizer/checkpoint provenance and compatibility; acquire and load the exact approved Qwen3 checkpoint without weakening trust flags.
- Validate real-weight inference, memory limits, latency, cancellation, and Desktop/Web behavior on supported CPU platforms.
- Keep the production text gate closed until all evidence and end-to-end checks pass.

### 2. Native speech contracts and models

- Specify streaming ASR inputs (mono PCM format/rate, frame bounds), partial/final result semantics, reset/cancellation, and error/status reporting.
- Specify streaming TTS text input, language/voice selection, PCM/WAV output format, cancellation, and resource ownership.
- Select model architectures and model artifacts only after recording training/upstream provenance, license/redistribution terms, expected hardware, and measurable RU/EN quality/latency targets. An inference engine without authorized trained weights is not a usable recognizer or voice.
- Implement native ASR/TTS modules and tests, then connect Desktop microphone/speaker adapters to their C ABI. Production acceptance requires removal of Vosk/Piper Python imports and subprocess fallback from the application path, plus real offline RU/EN audio tests.

### 3. Application and release integration

- Expose one readiness/diagnostics view for LLM, ASR, and TTS without conflating one model's readiness with another's.
- Package only pinned, approved model assets; test clean-machine Linux and Windows installs, device I/O, long utterances, cancellation, and missing/corrupt assets.
- Verify that Web/Desktop have no external inference fallback and accurately report each capability as unavailable until its own gates pass.

## Blocking inputs

This checkout contains neither the Qwen3 weights nor Vosk/Piper voice files. A successful provenance run reported candidate voice-asset measurements, but its artifact payload has not been independently validated here, so the lock remains blocked. Separate Piper redistribution review and Vosk notice handling are also incomplete. Rewriting model execution in C++ cannot manufacture trained weights or establish rights. These inputs must be resolved through approved, verifiable sources before the native speech stack or production LLM can be marked ready. Synthetic fixtures remain test-only.
