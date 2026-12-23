"""Safe, hardware-free diagnostics for source and frozen desktop builds.

The self-test intentionally does not instantiate the assistant, load a model,
query audio devices, synthesize audio, contact the network, or read user config.
It only inspects packaged files, imports runtime modules, and loads PortAudio.
"""
from __future__ import annotations

import ctypes
import ctypes.util
import importlib
import importlib.util
import json
import os
import platform
import re
import sys
import tempfile
from pathlib import Path
from typing import Callable

_REQUIRED_CHECK_IDS = (
    "app.resources",
    "app.version",
    "config.packaged",
    "assets.vosk.ru",
    "assets.vosk.en",
    "assets.piper.ru",
    "assets.piper.en",
    "runtime.portaudio",
    "runtime.native_library",
    "runtime.modules",
    "runtime.onnx_cpu",
)
_VERSION_RE = re.compile(r"^(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)$")
_PIPER_VOICES = {
    "ru": "ru_RU-denis-medium",
    "en": "en_US-joe-medium",
}


_CHECK_MESSAGES = {
    "app.resources": (
        "Application entry point and packaged resource roots are present.",
        "One or more application resources are missing.",
    ),
    "app.version": (
        "Packaged version is a semantic MAJOR.MINOR.PATCH value.",
        "Packaged version is missing or invalid.",
    ),
    "config.packaged": (
        "Packaged default configuration is valid and complete.",
        "Packaged default configuration is missing or invalid.",
    ),
    "assets.vosk.ru": (
        "Russian Vosk model files are present.",
        "Russian Vosk model files are missing or incomplete.",
    ),
    "assets.vosk.en": (
        "English Vosk model files are present.",
        "English Vosk model files are missing or incomplete.",
    ),
    "assets.piper.ru": (
        "Russian Piper model, metadata, and MODEL_CARD are present and valid.",
        "Russian Piper model, metadata, or MODEL_CARD is missing or invalid.",
    ),
    "assets.piper.en": (
        "English Piper model, metadata, and MODEL_CARD are present and valid.",
        "English Piper model, metadata, or MODEL_CARD is missing or invalid.",
    ),
    "runtime.portaudio": (
        "A 64-bit PortAudio library loaded without opening audio devices.",
        "A compatible 64-bit PortAudio library could not be loaded.",
    ),
    "runtime.native_library": (
        "The packaged neural_runtime library loads with a compatible C ABI.",
        "The native inference library is missing or incompatible.",
    ),
    "runtime.modules": (
        "Safe runtime modules import; audio and UI modules are present but not initialized.",
        "One or more required Python runtime modules are unavailable.",
    ),
    "runtime.onnx_cpu": (
        "ONNX Runtime exposes its CPU execution provider.",
        "ONNX Runtime CPU execution provider is unavailable.",
    ),
}


def _resource_root() -> Path:
    """Return the source tree or PyInstaller data directory."""
    if getattr(sys, "frozen", False):
        bundle_root = getattr(sys, "_MEIPASS", None)
        if bundle_root:
            return Path(bundle_root)
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


def _read_version(root: Path) -> str:
    try:
        return (root / "VERSION").read_text(encoding="utf-8").strip()
    except (OSError, UnicodeError):
        return ""


def _resources_present(root: Path) -> bool:
    if not root.is_dir():
        return False
    if not (root / "config.json").is_file() or not (root / "VERSION").is_file():
        return False
    if not (root / "assets").is_dir():
        return False
    if getattr(sys, "frozen", False):
        return Path(sys.executable).is_file()
    return (root / "desktop" / "run.py").is_file()


def _valid_version(version: str) -> bool:
    return _VERSION_RE.fullmatch(version) is not None


def _valid_packaged_config(root: Path) -> bool:
    try:
        config = json.loads((root / "config.json").read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return False
    if not isinstance(config, dict):
        return False

    required_strings = (
        "backend", "native_model_id", "native_checkpoint_artifact_manifest",
        "language", "greeting",
    )
    if any(not isinstance(config.get(key), str) or not config[key] for key in required_strings):
        return False
    if config["backend"] != "native":
        return False
    for key in ("native_library", "native_model_path", "native_tokenizer_path"):
        value = config.get(key, "")
        if not isinstance(value, str) or "\0" in value:
            return False
        if value.strip() and not os.path.isabs(os.path.expanduser(value)):
            return False
    native_model_id = config.get("native_model_id", "Qwen/Qwen3-0.6B")
    if not isinstance(native_model_id, str) or not native_model_id.strip():
        return False
    native_memory_limit = config.get("native_memory_limit_bytes", 0)
    if (
        isinstance(native_memory_limit, bool)
        or not isinstance(native_memory_limit, int)
        or not 0 <= native_memory_limit <= (1 << 64) - 1
    ):
        return False
    if config["language"] not in {"ru", "en"}:
        return False
    if any(
        not isinstance(config.get(key), list)
        or not config[key]
        or any(not isinstance(word, str) or not word for word in config[key])
        for key in ("wake_words", "stop_words")
    ):
        return False
    if type(config.get("max_new_tokens")) is not int or config["max_new_tokens"] <= 0:
        return False
    return True


def _vosk_model_present(root: Path, language: str) -> bool:
    model_parent = root / "assets" / f"vosk-{language}"
    try:
        for candidate in model_parent.iterdir():
            acoustic_model = candidate / "am" / "final.mdl"
            if (candidate.is_dir() and candidate.name.startswith("vosk-model")
                    and acoustic_model.is_file() and acoustic_model.stat().st_size > 0):
                return True
    except OSError:
        return False
    return False


def _valid_piper_pair(root: Path, language: str) -> bool:
    voice_dir = root / "assets" / "piper-voices"
    voice_name = _PIPER_VOICES[language]
    model = voice_dir / f"{voice_name}.onnx"
    metadata_path = voice_dir / f"{voice_name}.onnx.json"
    card_path = voice_dir / f"{voice_name}.MODEL_CARD"
    try:
        if not model.is_file() or model.stat().st_size <= 0:
            return False
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        card = card_path.read_text(encoding="utf-8")
    except (OSError, UnicodeError, json.JSONDecodeError):
        return False
    if not isinstance(metadata, dict) or not card.strip():
        return False
    if any(
        re.search(rf"(?im)^\s*#+\s*{heading}\s*$", card) is None
        for heading in ("Dataset", "Training")
    ):
        return False

    audio = metadata.get("audio")
    espeak = metadata.get("espeak")
    phoneme_ids = metadata.get("phoneme_id_map")
    return (
        isinstance(audio, dict)
        and type(audio.get("sample_rate")) is int
        and audio["sample_rate"] > 0
        and isinstance(espeak, dict)
        and isinstance(espeak.get("voice"), str)
        and bool(espeak["voice"])
        and type(metadata.get("num_symbols")) is int
        and metadata["num_symbols"] > 0
        and type(metadata.get("num_speakers")) is int
        and metadata["num_speakers"] > 0
        and isinstance(phoneme_ids, dict)
        and bool(phoneme_ids)
    )


def _is_supported_64_bit_platform(sys_platform: str, machine: str) -> bool:
    """64-bit hosts the release bundles are built for (see tools/build_desktop.py).

    Windows/Linux are x86-64 only (an x64 build may run under Windows 11's
    x64 emulation on Arm64, where the process ABI check still applies).
    macOS supports both x86-64 and arm64.
    """
    normalized = machine.lower()
    x64_machine = normalized in {"amd64", "x86_64", "x64"}
    windows_x64_compatible = sys_platform.startswith("win") and normalized in {
        "arm64",
        "aarch64",
    }
    if sys_platform.startswith(("win", "linux")):
        return x64_machine or windows_x64_compatible
    if sys_platform == "darwin":
        return x64_machine or normalized in {"arm64", "aarch64"}
    return False


def _is_supported_64_bit_x86() -> bool:
    # Kept for existing callers/tests; the platform set now also covers macOS.
    return (
        _is_supported_64_bit_platform(sys.platform, platform.machine())
        and ctypes.sizeof(ctypes.c_void_p) == 8
    )


def _portaudio_library_name() -> str | None:
    """Locate PortAudio without importing sounddevice (which calls Pa_Initialize)."""
    if sys.platform.startswith("linux"):
        return ctypes.util.find_library("portaudio")
    if sys.platform == "darwin":
        names = ("libportaudio.dylib",)
        if getattr(sys, "frozen", False):
            bundle_root = _resource_root()
            for name in names:
                candidate = bundle_root / name
                if candidate.is_file():
                    return os.fspath(candidate)
        # The macOS sounddevice wheel bundles libportaudio.dylib under
        # _sounddevice_data/portaudio-binaries.
        return _find_bundled_portaudio(names)
    if not sys.platform.startswith("win"):
        return None

    names = (
        "portaudio.dll",
        "libportaudio64.dll",
        "libportaudio-64.dll",
        "libportaudio.dll",
    )
    if getattr(sys, "frozen", False):
        bundle_root = _resource_root()
        for name in names:
            candidate = bundle_root / name
            if candidate.is_file():
                return os.fspath(candidate)

    found = ctypes.util.find_library("portaudio")
    if found:
        return found

    # sounddevice's Windows fallback wheel stores the DLL in this data package.
    # find_spec locates its files without executing package or audio code.
    return _find_bundled_portaudio(names)


def _find_bundled_portaudio(names: tuple[str, ...]) -> str | None:
    """Find a PortAudio binary inside the sounddevice data package, if present."""
    for package_name in ("_sounddevice_data", "sounddevice_data"):
        try:
            spec = importlib.util.find_spec(package_name)
        except (ImportError, ModuleNotFoundError, ValueError):
            spec = None
        if spec is None:
            continue
        for location in spec.submodule_search_locations or ():
            binary_dir = Path(location) / "portaudio-binaries"
            for name in names:
                candidate = binary_dir / name
                if candidate.is_file():
                    return os.fspath(candidate)
    return None


def _load_portaudio() -> bool:
    if not _is_supported_64_bit_x86():
        return False
    try:
        library_name = _portaudio_library_name()
        if not library_name:
            return False
        # Loading the native library checks the process ABI and dependencies;
        # no PortAudio initialization or device query/open is performed.
        ctypes.CDLL(library_name)
        return True
    except Exception:  # noqa: BLE001 - never expose loader paths in the report
        return False


def _runtime_modules_importable() -> bool:
    # Import modules that have no device/UI startup side effects. sounddevice
    # calls Pa_Initialize at import time, and pystray selects a GUI backend, so
    # confirm both packages are present without importing either one.
    importable_modules = (
        "cffi",
        "numpy",
        "vosk",
        "piper_tts",
        "onnxruntime",
        "PIL.Image",
        "PIL.ImageDraw",
    )
    ok = True
    for name in importable_modules:
        try:
            importlib.import_module(name)
        except Exception:  # noqa: BLE001 - report only a generic safe result
            ok = False
    for name in ("sounddevice", "pystray"):
        try:
            if importlib.util.find_spec(name) is None:
                ok = False
        except (ImportError, ModuleNotFoundError, ValueError):
            ok = False
    return ok


def _native_library_available() -> bool:
    """Load the packaged C ABI and query capabilities without opening a model."""
    runtime = None
    try:
        from neural_runtime.bridge import ExperimentalNativeRuntime

        runtime = ExperimentalNativeRuntime()
        capabilities = runtime.capabilities
        status = runtime.status
        return (
            isinstance(capabilities, dict)
            and capabilities.get("runtime_abi_version") == 1
            and capabilities.get("inference_api_version") == 1
            and isinstance(status, dict)
            and not status.get("model_loaded", False)
        )
    except Exception:  # noqa: BLE001 - report a generic sanitized check result
        return False
    finally:
        if runtime is not None:
            try:
                runtime.close()
            except Exception:
                pass


def _onnx_cpu_available() -> bool:
    try:
        onnxruntime = importlib.import_module("onnxruntime")
        return "CPUExecutionProvider" in onnxruntime.get_available_providers()
    except Exception:  # noqa: BLE001 - no model session is constructed here
        return False


def _safe_check(check_id: str, check: Callable[[], bool]) -> dict[str, object]:
    try:
        passed = bool(check())
    except Exception:  # noqa: BLE001 - never serialize exception or environment data
        passed = False
    message = _CHECK_MESSAGES[check_id][0 if passed else 1]
    return {
        "id": check_id,
        "required": True,
        "status": "pass" if passed else "fail",
        "detail": message,
    }


def build_self_test_report(root: Path | None = None) -> dict[str, object]:
    """Collect stable, sanitized checks without starting assistant functionality."""
    root = root if root is not None else _resource_root()
    version = _read_version(root)
    safe_version = version if _valid_version(version) else "unknown"
    previous_dont_write_bytecode = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        checks = [
            _safe_check("app.resources", lambda: _resources_present(root)),
            _safe_check("app.version", lambda: _valid_version(version)),
            _safe_check("config.packaged", lambda: _valid_packaged_config(root)),
            _safe_check("assets.vosk.ru", lambda: _vosk_model_present(root, "ru")),
            _safe_check("assets.vosk.en", lambda: _vosk_model_present(root, "en")),
            _safe_check("assets.piper.ru", lambda: _valid_piper_pair(root, "ru")),
            _safe_check("assets.piper.en", lambda: _valid_piper_pair(root, "en")),
            _safe_check("runtime.portaudio", _load_portaudio),
            _safe_check("runtime.native_library", _native_library_available),
            _safe_check("runtime.modules", _runtime_modules_importable),
            _safe_check("runtime.onnx_cpu", _onnx_cpu_available),
        ]
    finally:
        sys.dont_write_bytecode = previous_dont_write_bytecode
    return {
        "schema_version": 1,
        "status": "pass" if all(check["status"] == "pass" for check in checks) else "fail",
        "version": safe_version,
        "checks": checks,
    }


def _write_json_atomically(destination: Path, report: dict[str, object]) -> None:
    if not destination.is_absolute():
        raise ValueError("Self-test report path must be absolute")
    if not destination.parent.is_dir():
        raise FileNotFoundError("Self-test report directory does not exist")

    file_descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".tmp", dir=os.fspath(destination.parent)
    )
    try:
        with os.fdopen(file_descriptor, "w", encoding="utf-8", newline="\n") as report_file:
            json.dump(report, report_file, ensure_ascii=False, separators=(",", ":"))
            report_file.write("\n")
            report_file.flush()
            os.fsync(report_file.fileno())
        os.replace(temporary_name, destination)
    finally:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass


def run_self_test(output_path: str | os.PathLike[str]) -> int:
    """Write the report atomically; return 0 only when every required check passes."""
    destination = Path(output_path)
    if not destination.is_absolute():
        raise ValueError("Self-test report path must be absolute")
    if not destination.parent.is_dir():
        raise FileNotFoundError("Self-test report directory does not exist")
    report = build_self_test_report()
    _write_json_atomically(destination, report)
    return 0 if report["status"] == "pass" else 1
