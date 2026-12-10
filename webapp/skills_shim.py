"""Мост к навыкам из desktop/ для веб-сервера (навыки не зависят от аудио)."""
from __future__ import annotations

import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from desktop.skills import try_skill  # noqa: E402,F401
