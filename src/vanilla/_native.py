"""ctypes bindings to the compiled engine (vanilla-core, Rust)."""

import ctypes as C
import os
import sys

from .errors import ConfigError, EngineError

_NAME = {"win32": "vanilla_native.dll", "darwin": "libvanilla_native.dylib"}.get(sys.platform, "libvanilla_native.so")
_path = os.environ.get("VANILLA_LIBRARY") or os.path.join(os.path.dirname(os.path.abspath(__file__)), _NAME)
try:
    lib = C.CDLL(_path)
except OSError as e:
    raise EngineError("the vanilla engine could not be loaded.", str(e),
                      "reinstall a wheel for this platform: pip install --force-reinstall pyvanilla") from None

H, F, I, Z, S, U8 = C.c_void_p, C.c_float, C.c_int32, C.c_size_t, C.c_char_p, C.c_uint8
PF, PZ, PH, PL = C.POINTER(C.c_float), C.POINTER(Z), C.POINTER(H), C.POINTER(C.c_int64)

_SIGNATURES = {
    "vn_abi": (I, []), "vn_init": (None, [C.c_int64]), "vn_last_error": (S, []), "vn_num_threads": (C.c_int64, []),
    "vn_isa": (S, []), "vn_set_grad": (I, [I]), "vn_seed": (None, [C.c_uint64]),
    "vn_from": (H, [H, PZ, Z, I]), "vn_full": (H, [F, PZ, Z, I]), "vn_randn": (H, [F, PZ, Z, I]),
    "vn_free": (None, [H]), "vn_dims": (I, [H, PZ]), "vn_read": (I, [H, H, Z]), "vn_write": (I, [H, H, Z]),
    "vn_assign": (I, [H, H]), "vn_detach": (H, [H]), "vn_requires_grad": (I, [H]), "vn_grad": (H, [H]),
    "vn_zero_grad": (None, [H]), "vn_backward": (I, [H]), "vn_finite": (I, [H]),
    "vn_conv": (H, [H, H, H, Z, Z, Z, Z, Z, PL]), "vn_conv_transpose": (H, [H, H, H, Z, Z, Z, Z, PL]),
    "vn_deform_conv": (H, [H, H, H, H, Z, Z, Z, Z, PL]), "vn_batch_norm": (H, [H, H, H, H, H, I, F, F]),
    "vn_act": (H, [H, I, F]), "vn_pool": (H, [H, I, Z, Z, Z, Z, Z, Z, I]), "vn_global_avg_pool": (H, [H]),
    "vn_upsample": (H, [H, Z, Z]), "vn_concat": (H, [PH, Z, Z]), "vn_slice": (H, [H, Z, Z, Z]),
    "vn_binary": (H, [I, H, H]), "vn_linear": (H, [H, H, H]), "vn_reshape": (H, [H, PZ, Z]),
    "vn_dropout": (H, [H, F, I]), "vn_sum": (H, [H]), "vn_mean": (H, [H]),
    "vn_grad_norm": (C.c_double, [PH, Z]), "vn_adamw": (I, [PH, PH, PH, PF, Z, F, F, F, F, C.c_uint64, F]),
    "vn_sgd": (I, [PH, PH, PF, Z, F, F, I, F]), "vn_ema": (I, [PH, PH, Z, F]), "vn_round": (I, [H, Z, I, PF]),
    "vn_detect_loss": (H, [PH, PF, Z, PF, Z, C.POINTER(C.c_double)]),
    "vn_detect_decode": (I, [PH, PF, Z, F, F, Z, PF, PL]),
    "vn_match": (None, [PF, Z, PF, Z, PF, Z, C.POINTER(U8)]),
    "vn_image_decode": (H, [S, Z, PZ, PZ]), "vn_image_free": (None, [H, Z]),
    "vn_image_encode": (H, [H, Z, Z, I, PZ]), "vn_letterbox": (I, [H, Z, Z, H, Z, Z, PF]),
    "vn_batch": (I, [PH, Z, Z, Z, PF, H]),
    "vn_plan_new": (H, [S, S, PH, Z]), "vn_plan_free": (None, [H]), "vn_plan_run": (I, [H, H, PH, Z]),
    "vn_plan_save": (I, [S, S, PH, Z, S]), "vn_plan_bytes": (H, [S, S, PH, Z, PZ]), "vn_engine_load": (H, [S]),
    "vn_model_read": (H, [S, H, Z]), "vn_model_free": (None, [H]), "vn_model_header": (H, [H, PZ]),
    "vn_model_count": (Z, [H]), "vn_model_name": (H, [H, Z, PZ]), "vn_model_take": (H, [H, Z]),
    "vn_writer_new": (H, []), "vn_writer_free": (None, [H]), "vn_writer_chunk": (I, [H, S, H, Z]),
    "vn_writer_tensor": (I, [H, S, Z, H, I, Z, PF, Z]), "vn_writer_save": (I, [H, S, S]), "vn_writer_bytes": (H, [H, S, PZ]),
}
for _n, (_r, _a) in _SIGNATURES.items():
    _f = getattr(lib, _n)
    _f.restype, _f.argtypes = _r, _a

if lib.vn_abi() != 3:
    raise EngineError("the engine library does not match this version of vanilla.", None, "pip install --force-reinstall pyvanilla")

_t = os.environ.get("VANILLA_THREADS", "0")
if not _t.isdigit():
    raise ConfigError(f"VANILLA_THREADS is {_t!r}.", "it must be a whole number of threads.", "VANILLA_THREADS=4")
lib.vn_init(int(_t))


def last_error():
    return lib.vn_last_error().decode("utf-8", "replace")


def check(status):
    if status != 0:
        raise EngineError(last_error())


def dims(shape):
    return (Z * len(shape))(*shape)


def handles(hs):
    return (H * len(hs))(*hs)


def floats(v):
    return (F * len(v))(*v)
