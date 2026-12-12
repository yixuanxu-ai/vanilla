"""Where things run. This release has one answer: the CPU."""

import os
import platform

from . import _native as N
from .errors import ConfigError


def resolve(device):
    d = str(device).lower()
    if d in ("auto", "cpu"):
        return "cpu"
    if d.split(":")[0] in ("cuda", "mps", "gpu", "modal"):
        raise ConfigError(f"device {device!r} is not in this release.", "this version of vanilla runs on the CPU only; GPU and Modal support are planned.",
                          'use device="auto" or device="cpu".')
    raise ConfigError(f"there is no device {device!r}.", None, 'use device="auto" or device="cpu".')


def ram():
    """Total memory in bytes, or None."""
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (AttributeError, ValueError, OSError):
        pass
    try:
        import ctypes

        class Status(ctypes.Structure):
            _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [(f"v{i}", ctypes.c_ulonglong) for i in range(7)]
        s = Status(length=ctypes.sizeof(Status))
        return s.v0 if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s)) else None
    except Exception:
        return None


def describe():
    return f"cpu ({platform.machine()}, {N.lib.vn_isa().decode().lower()}, {N.lib.vn_num_threads()} threads)"
