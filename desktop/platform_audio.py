"""Platform-specific helpers for locating native audio libraries."""
from __future__ import annotations

import os
import sys

_portaudio_dll_dir = None


def prepare_portaudio_search_path() -> None:
    """Expose a bundled PortAudio DLL to ``ctypes`` in a frozen Windows app."""
    global _portaudio_dll_dir
    if os.name != "nt" or not getattr(sys, "frozen", False):
        return
    bundle_dir = getattr(sys, "_MEIPASS", None)
    if not bundle_dir:
        return
    path = os.environ.get("PATH", "")
    if bundle_dir not in path.split(os.pathsep):
        os.environ["PATH"] = bundle_dir + os.pathsep + path
    if _portaudio_dll_dir is None and hasattr(os, "add_dll_directory"):
        _portaudio_dll_dir = os.add_dll_directory(bundle_dir)
