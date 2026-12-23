#!/usr/bin/env python3
"""Freeze the desktop application and its downloaded voice assets with PyInstaller."""
from __future__ import annotations

import argparse
import hashlib
import os
import platform
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / "assets"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from setup_assets import require_distribution_approval, verify_assets  # noqa: E402
from tools.prepare_distribution_licenses import prepare_distribution_licenses  # noqa: E402

PORTAUDIO_COMMIT = "147dd722548358763a8b649b3e4b41dfffbcfbb6"
PORTAUDIO_SHA256 = "ba87724cbd6e2bb643fdcdafc50b6ba43881734fa5d106a730db75c5dd729a06"
PORTAUDIO_URL = (
    "https://codeload.github.com/PortAudio/portaudio/zip/" + PORTAUDIO_COMMIT
)


def _is_supported_build_platform(sys_platform: str, machine: str) -> bool:
    """Windows/Linux require x86-64; macOS supports x86-64 and arm64.

    Linux arm64 is intentionally not supported yet: the Debian packaging and
    pinned voice-asset wheels are validated only for x86-64 Linux.
    """
    normalized = machine.lower()
    if sys_platform.startswith(("win", "linux")):
        return normalized in {"amd64", "x86_64", "x64"}
    if sys_platform == "darwin":
        return normalized in {"amd64", "x86_64", "x64", "arm64", "aarch64"}
    return False


def _pystray_hidden_import(sys_platform: str) -> str:
    if sys_platform.startswith("win"):
        return "pystray._win32"
    if sys_platform == "darwin":
        return "pystray._darwin"
    return "pystray._xorg"


def _expected_executable(dist_root: Path, sys_platform: str) -> Path:
    """PyInstaller on macOS produces a ``.app`` bundle, not a plain folder."""
    if sys_platform == "darwin":
        return dist_root / "JARVIS.app" / "Contents" / "MacOS" / "JARVIS"
    return dist_root / "JARVIS" / ("JARVIS.exe" if sys_platform.startswith("win") else "JARVIS")


def _patch_portaudio_cmake_minimum(cmake_lists: Path) -> None:
    """Raise PortAudio's minimum CMake version for current CMake releases."""
    source_cmake = cmake_lists.read_text(encoding="utf-8")
    legacy_minimum = "CMAKE_MINIMUM_REQUIRED(VERSION 2.8)"
    if legacy_minimum not in source_cmake:
        raise ValueError("Pinned PortAudio CMakeLists.txt changed unexpectedly")
    cmake_lists.write_text(
        source_cmake.replace(legacy_minimum, "CMAKE_MINIMUM_REQUIRED(VERSION 3.20)", 1),
        encoding="utf-8",
    )


def _build_windows_portaudio() -> tuple[Path, Path]:
    """Build a pinned PortAudio DLL for the Windows sounddevice runtime."""
    build_root = ROOT / "build" / "windows-portaudio"
    archive = build_root / "portaudio-source.zip"
    extracted = build_root / "source"
    source = extracted / f"portaudio-{PORTAUDIO_COMMIT}"
    cmake_build = build_root / "cmake"
    build_root.mkdir(parents=True, exist_ok=True)

    if not archive.is_file() or hashlib.sha256(archive.read_bytes()).hexdigest() != PORTAUDIO_SHA256:
        request = urllib.request.Request(
            PORTAUDIO_URL,
            headers={"User-Agent": "JARVIS-Windows-release-builder"},
        )
        partial = archive.with_suffix(".zip.part")
        digest = hashlib.sha256()
        try:
            with urllib.request.urlopen(request, timeout=60) as response, partial.open("wb") as output:
                while chunk := response.read(1024 * 1024):
                    digest.update(chunk)
                    output.write(chunk)
            if digest.hexdigest() != PORTAUDIO_SHA256:
                raise ValueError("Pinned PortAudio source archive SHA-256 mismatch")
            os.replace(partial, archive)
        except Exception:
            partial.unlink(missing_ok=True)
            raise

    if extracted.exists():
        shutil.rmtree(extracted)
    extracted.mkdir(parents=True)
    with zipfile.ZipFile(archive) as archive_file:
        root_name = f"portaudio-{PORTAUDIO_COMMIT}/"
        for member in archive_file.infolist():
            if not member.filename.startswith(root_name):
                raise ValueError("Unexpected path in pinned PortAudio archive")
            archive_file.extract(member, extracted)
    cmake_lists = source / "CMakeLists.txt"
    _patch_portaudio_cmake_minimum(cmake_lists)

    if shutil.which("cmake") is None:
        raise RuntimeError("CMake is required to build the bundled Windows PortAudio library")
    subprocess.run(
        [
            "cmake", "-S", str(source), "-B", str(cmake_build),
            "-DCMAKE_BUILD_TYPE=Release",
            "-DPA_BUILD_SHARED=ON",
            "-DPA_BUILD_STATIC=OFF",
            # Keep the name discoverable as portaudio.dll via sounddevice/ctypes.
            "-DPA_LIBNAME_ADD_SUFFIX=OFF",
            "-DPA_BUILD_TESTS=OFF",
            "-DPA_BUILD_EXAMPLES=OFF",
            "-DPA_USE_DS=ON",
            "-DPA_USE_WMME=ON",
            "-DPA_USE_WASAPI=ON",
            # WDMKS needs WDK headers not guaranteed on hosted Windows images.
            "-DPA_USE_WDMKS=OFF",
        ],
        check=True,
    )
    subprocess.run(
        ["cmake", "--build", str(cmake_build), "--config", "Release", "--parallel", "2"],
        check=True,
    )

    candidates = list(cmake_build.rglob("portaudio.dll"))
    license_file = source / "LICENSE.txt"
    if not candidates or not license_file.is_file():
        raise FileNotFoundError("Windows PortAudio build output or its license is missing")
    return candidates[0], license_file


def _build_native_runtime() -> Path:
    """Compile and stage the sole inference library for PyInstaller packaging."""
    cmake = shutil.which("cmake")
    if cmake is None:
        raise RuntimeError(
            "CMake 3.20 or newer is required to build neural_runtime; "
            "the application does not use an external inference runtime"
        )
    build_dir = ROOT / "build" / "native-runtime-release"
    package_dir = ROOT / "build" / "native-runtime-package"
    package_dir.mkdir(parents=True, exist_ok=True)
    if sys.platform.startswith("win"):
        library_name = "jarvis_native.dll"
    elif sys.platform == "darwin":
        library_name = "libjarvis_native.dylib"
    else:
        library_name = "libjarvis_native.so"

    configure_command = [
        cmake,
        "-S", str(ROOT / "neural_runtime"),
        "-B", str(build_dir),
        "-DCMAKE_BUILD_TYPE=Release",
        "-DJARVIS_BUILD_TESTS=OFF",
        "-DJARVIS_BUILD_BENCHMARKS=OFF",
    ]
    if os.name == "nt":
        # The system VC runtime is not an installer prerequisite on Windows.
        configure_command.append("-DCMAKE_MSVC_RUNTIME_LIBRARY=MultiThreaded")
    subprocess.run(configure_command, check=True)
    subprocess.run(
        [
            cmake, "--build", str(build_dir), "--config", "Release",
            "--target", "jarvis_native", "--parallel", "2",
        ],
        check=True,
    )

    candidates: list[Path] = []
    for candidate_name in (
        library_name,
        "libjarvis_native.so.0",
        "libjarvis_native.so.0.1.0",
    ):
        candidates.extend(
            candidate for candidate in build_dir.rglob(candidate_name)
            if candidate.is_file()
        )
    if not candidates:
        raise FileNotFoundError(
            f"CMake completed but did not produce {library_name} under {build_dir}"
        )
    source = candidates[0].resolve()
    staged = package_dir / library_name
    shutil.copy2(source, staged)

    # ABI/runtime smoke test only; this deliberately loads no checkpoint and
    # cannot mark the model or tokenizer as production-ready.
    from neural_runtime.bridge import ExperimentalNativeRuntime

    runtime = ExperimentalNativeRuntime(library_path=staged)
    try:
        capabilities = runtime.capabilities
        if not isinstance(capabilities, dict):
            raise RuntimeError("neural_runtime returned malformed capability data")
    finally:
        runtime.close()
    return staged


def _check_assets() -> None:
    # Technical byte identity and voice redistribution permission are separate
    # gates. The bundle must pass both before the existence sanity checks.
    verify_assets()
    require_distribution_approval()
    for language, folder in (("Russian", "vosk-ru"), ("English", "vosk-en")):
        target = ASSETS / folder
        has_model = target.is_dir() and any(
            model.is_dir() and model.name.startswith("vosk-model")
            and (model / "am").is_dir()
            for model in target.iterdir()
        )
        if not has_model:
            raise FileNotFoundError(
                f"{language} Vosk assets are missing under {target}; run `python setup_assets.py`."
            )

    voice_dir = ASSETS / "piper-voices"
    for name in ("ru_RU-denis-medium", "en_US-joe-medium"):
        for suffix in (".onnx", ".onnx.json", ".MODEL_CARD"):
            if not (voice_dir / f"{name}{suffix}").is_file():
                raise FileNotFoundError(
                    f"Piper voice asset is missing: {voice_dir / f'{name}{suffix}'}; "
                    "run `python setup_assets.py`."
                )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--portaudio-only",
        action="store_true",
        help="build the checksum-pinned Windows audio DLL without freezing the app",
    )
    modes.add_argument(
        "--native-only",
        action="store_true",
        help="build and ABI-smoke-test neural_runtime without freezing the app",
    )
    args = parser.parse_args()
    if args.native_only:
        try:
            native_library = _build_native_runtime()
        except (FileNotFoundError, OSError, RuntimeError,
                subprocess.CalledProcessError) as error:
            print(error, file=sys.stderr)
            return 2
        print(f"Native inference library ready for packaging: {native_library}")
        return 0
    if args.portaudio_only:
        if not sys.platform.startswith("win"):
            print("The PortAudio DLL build is Windows-only.", file=sys.stderr)
            return 2
        try:
            dll, license_file = _build_windows_portaudio()
        except (FileNotFoundError, OSError, ValueError, RuntimeError,
                subprocess.CalledProcessError, zipfile.BadZipFile) as error:
            print(error, file=sys.stderr)
            return 2
        print(f"PortAudio DLL ready: {dll} (license: {license_file})")
        return 0

    if not _is_supported_build_platform(sys.platform, platform.machine()):
        print(
            "Desktop release bundles are built for Windows x64, Linux x86-64, "
            "and macOS x86-64/arm64 only.",
            file=sys.stderr,
        )
        return 2

    try:
        _check_assets()
        native_library = _build_native_runtime()
        windows_portaudio = _build_windows_portaudio() if sys.platform.startswith("win") else None
        extra_license_files = (
            [("PortAudio", windows_portaudio[1])] if windows_portaudio is not None else []
        )
        distribution_licenses = prepare_distribution_licenses(
            ROOT / "build" / "distribution-licenses",
            project_root=ROOT,
            extra_license_files=extra_license_files,
        )
        import PyInstaller.__main__
    except (FileNotFoundError, ImportError, OSError, ValueError, RuntimeError,
            subprocess.CalledProcessError, zipfile.BadZipFile) as error:
        print(error, file=sys.stderr)
        return 2

    separator = os.pathsep
    args = [
        str(ROOT / "desktop" / "run.py"),
        "--name", "JARVIS",
        "--noconfirm",
        "--clean",
        "--onedir",
        "--windowed",
        "--distpath", str(ROOT / "dist"),
        "--workpath", str(ROOT / "build" / "pyinstaller"),
        "--specpath", str(ROOT / "build" / "pyinstaller-spec"),
        "--paths", str(ROOT),
        "--add-data", f"{ROOT / 'config.json'}{separator}.",
        "--add-data", f"{ROOT / 'VERSION'}{separator}.",
        "--add-data", f"{distribution_licenses}{separator}third_party_licenses",
        "--add-data", f"{ASSETS}{separator}assets",
        "--add-data", f"{ROOT / 'neural_runtime' / 'qwen3_checkpoint_artifacts.json'}{separator}neural_runtime",
        "--add-binary", f"{native_library}{separator}neural_runtime",
        "--collect-data", "piper_tts",
        "--collect-binaries", "piper_tts",
        "--collect-all", "onnxruntime",
        "--collect-all", "vosk",
        "--hidden-import", "piper_tts.espeakbridge",
        "--hidden-import", _pystray_hidden_import(sys.platform),
    ]
    if windows_portaudio is not None:
        portaudio_dll, _ = windows_portaudio
        args.extend([
            "--add-binary", f"{portaudio_dll}{separator}.",
        ])
    if sys.platform.startswith("linux"):
        args.extend(["--collect-all", "Xlib"])
    if sys.platform == "darwin":
        # The macOS sounddevice wheel bundles libportaudio.dylib under
        # _sounddevice_data/portaudio-binaries; collect it so the .app is
        # self-contained instead of relying on a system PortAudio install.
        args.extend(["--collect-all", "sounddevice"])
    PyInstaller.__main__.run(args)

    executable = _expected_executable(ROOT / "dist", sys.platform)
    if not executable.is_file():
        print(f"PyInstaller did not produce the expected executable: {executable}", file=sys.stderr)
        return 1
    # dist/JARVIS.app/Contents/MacOS/JARVIS -> dist/JARVIS.app
    bundle = executable.parents[2] if sys.platform == "darwin" else ROOT / "dist" / "JARVIS"
    print(f"Desktop bundle ready: {bundle}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
