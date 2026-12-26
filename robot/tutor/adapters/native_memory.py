"""Hand freed native memory back to the OS after large ONNX inferences.

ONNX Runtime and the speech libraries free their scratch buffers, but glibc
keeps the freed pages, and turns of different lengths fragment them. On a
2 GB server the process grew by ~200 MB per STT model until the kernel killed
it; ``malloc_trim`` after each inference halved that growth. Elsewhere (macOS,
musl) this is a no-op.
"""

from __future__ import annotations

import ctypes
import sys
from collections.abc import Callable
from functools import cache


@cache
def _malloc_trim() -> Callable[[int], int] | None:
    if not sys.platform.startswith("linux"):
        return None
    try:
        libc = ctypes.CDLL("libc.so.6")
    except OSError:
        return None
    return getattr(libc, "malloc_trim", None)


def release_free_memory() -> None:
    """Return memory the allocator holds but no longer uses (a few ms)."""

    trim = _malloc_trim()
    if trim is not None:
        trim(0)
