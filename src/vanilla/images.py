"""Pictures: decoding, encoding and letterboxing, done by the engine library."""

import ctypes as C
import os

from . import _native as N
from .errors import DataError, EngineError, numpy_for
from .tensor import Tensor

SUFFIXES = (".png", ".jpg", ".jpeg")


class Image:
    """An HxWx3 uint8 RGB picture. NumPy reads it directly: numpy.asarray(image)."""

    __slots__ = ("data", "width", "height")

    def __init__(self, data, width, height):
        if len(data) != width * height * 3:
            raise DataError(f"{len(data)} bytes are not a {width}x{height} RGB picture.")
        self.data, self.width, self.height = bytes(data), width, height

    @property
    def shape(self):
        return (self.height, self.width, 3)

    @property
    def __array_interface__(self):
        return {"version": 3, "shape": self.shape, "typestr": "|u1", "data": self.data}

    def numpy(self):
        """A NumPy copy (needs numpy installed)."""
        return numpy_for("image.numpy()").array(self)

    def __repr__(self):
        return f"Image({self.width}x{self.height})"

    def save(self, path, quality=92):
        path = os.fspath(path)
        n = N.Z()
        q = 0 if path.lower().endswith(".png") else quality
        p = N.lib.vn_image_encode(C.cast(C.c_char_p(self.data), N.H), self.width, self.height, q, C.byref(n))
        if not p:
            raise EngineError(N.last_error())
        raw = C.string_at(p, n.value)
        N.lib.vn_image_free(p, n.value)
        with open(path, "wb") as f:
            f.write(raw)

    def letterbox(self, width, height):
        """(RGB bytes, scale, left, top): resized to fit, centred on grey."""
        out, m = (C.c_char * (width * height * 3))(), (N.F * 3)()
        N.check(N.lib.vn_letterbox(C.cast(C.c_char_p(self.data), N.H), self.width, self.height, C.cast(out, N.H), width, height, m))
        return out, m[0], m[1], m[2]


def decode(raw, name="the picture"):
    w, h = N.Z(), N.Z()
    p = N.lib.vn_image_decode(raw, len(raw), C.byref(w), C.byref(h))
    if not p:
        raise DataError(f"{name} cannot be read as a picture.", N.last_error(), "use a complete PNG or JPEG file.")
    n = w.value * h.value * 3
    try:
        return Image(C.string_at(p, n), w.value, h.value)
    finally:
        N.lib.vn_image_free(p, n)


def read(path):
    try:
        with open(path, "rb") as f:
            raw = f.read()
    except OSError as e:
        raise DataError(f"cannot read {os.fspath(path)!r}.", e.strerror, "check the path.") from None
    return decode(raw, os.fspath(path))


def from_array(a):
    """An Image from an HxWx3 (or HxW, HxWx4) uint8 array."""
    if isinstance(a, Image):
        return a
    if not hasattr(a, "__array_interface__"):
        raise DataError(f"cannot read a picture from {type(a).__name__}.", None, "pass a path, a folder, an HxWx3 uint8 array or a dataset.")
    numpy = numpy_for("a picture array")
    a = numpy.asarray(a)
    if a.dtype != numpy.uint8 or a.ndim not in (2, 3) or (a.ndim == 3 and a.shape[2] not in (1, 3, 4)) or 0 in a.shape:
        raise DataError(f"a picture array must be HxWx3 uint8, got {a.shape} {a.dtype}.", None,
                        "for floats in 0..1: (a * 255).astype('uint8'); for CxHxW: a.transpose(1, 2, 0)")
    if a.ndim == 2 or a.shape[2] == 1:
        a = numpy.repeat(a.reshape(a.shape[0], a.shape[1], 1), 3, 2)
    return Image(numpy.ascontiguousarray(a[:, :, :3]).tobytes(), a.shape[1], a.shape[0])


def batch(buffers, width, height, augment=None):
    """Letterboxed RGB buffers -> a (n, 3, height, width) tensor in 0..1."""
    n = len(buffers)
    out = (N.F * (n * 3 * width * height))()
    ptrs = N.handles([C.addressof(b) for b in buffers])
    N.check(N.lib.vn_batch(ptrs, n, width, height, N.floats(augment) if augment else None, C.cast(out, N.H)))
    shape = (n, 3, height, width)
    return Tensor._wrap(N.lib.vn_from(C.cast(out, N.H), N.dims(shape), 4, 0))
