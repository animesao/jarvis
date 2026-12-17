"""Native backend contracts and adapter used by the application brain.

The legacy Python/Ollama adapter remains in its module for isolated migration
regression tests, but it is intentionally not imported or exported here.
"""

from .contracts import BackendError, BackendStatus, ErrorCategory
from .native_backend import NativeBackendAdapter

__all__ = [
    "BackendError",
    "BackendStatus",
    "ErrorCategory",
    "NativeBackendAdapter",
]
