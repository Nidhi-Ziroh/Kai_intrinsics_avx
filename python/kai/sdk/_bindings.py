"""Low-level ctypes bindings for libkai_runtime.so."""

import ctypes
import os
from pathlib import Path

from ._structs import ModelParams, InferenceParam


class Logits(ctypes.Structure):
    _fields_ = [
        ("data", ctypes.POINTER(ctypes.c_float)),
        ("size", ctypes.c_size_t),
    ]
    
class KaiBindings:
    """Loads libkai_runtime.so and sets up function signatures."""

    def __init__(self, lib_path=None):
        if lib_path is None:
            lib_path = str(
                Path(__file__).resolve().parents[3] / "build" / "lib" / "libkai_runtime.so"
            )

        if not os.path.isfile(lib_path):
            raise FileNotFoundError(
                f"Shared library not found at {lib_path}. "
                "Build with: cmake -B build -DBUILD_SHARED_LIBS=ON -DCMAKE_BUILD_TYPE=Release .. "
                "&& cmake --build build"
            )

        # Pre-load runtime dependencies into the global symbol table.
        for dep in ["libnuma.so", "libiomp5.so", "libtcmalloc.so", "libimf.so"]:
            try:
                ctypes.CDLL(dep, mode=ctypes.RTLD_GLOBAL)
            except OSError:
                pass  # optional dep, may not be needed at runtime

        self._lib = ctypes.CDLL(lib_path)
        self._setup_signatures()

    def _setup_signatures(self):
        """Define argtypes and restype for all exported C functions."""

        # kai_handler initialize_kai(model_params*, const char*)
        self._lib.initialize_kai.argtypes = [
            ctypes.POINTER(ModelParams),
            ctypes.c_char_p,
        ]
        self._lib.initialize_kai.restype = ctypes.c_void_p

        # size_t start_inference(kai_handler, const size_t*, size_t, inference_param*)
        self._lib.start_inference.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_size_t),
            ctypes.c_size_t,
            ctypes.POINTER(InferenceParam),
        ]
        self._lib.start_inference.restype = ctypes.c_size_t

        # bool has_next_token(kai_handler)
        self._lib.has_next_token.argtypes = [ctypes.c_void_p]
        self._lib.has_next_token.restype = ctypes.c_bool

        # size_t get_next_token(kai_handler)
        self._lib.get_next_token.argtypes = [ctypes.c_void_p]
        self._lib.get_next_token.restype = ctypes.c_size_t

        # void end_inference(kai_handler)
        self._lib.end_inference.argtypes = [ctypes.c_void_p]
        self._lib.end_inference.restype = None

        # void destroy_handler(kai_handler)
        self._lib.destroy_handler.argtypes = [ctypes.c_void_p]
        self._lib.destroy_handler.restype = None

        self._lib.get_logits.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_size_t),
            ctypes.c_size_t,
        ]
        self._lib.get_logits.restype = Logits
        
    def initialize(self, model_params, weight_dir):
        """Initialize the KAI runtime and return an opaque handler."""
        handler = self._lib.initialize_kai(
            ctypes.byref(model_params),
            weight_dir.encode("utf-8"),
        )
        if handler is None or handler == 0:
            raise RuntimeError("initialize_kai returned NULL handler")
        return handler

    def start_inference(self, handler, token_ids, infer_params):
        """Start inference; returns the first generated token ID."""
        n = len(token_ids)
        arr = (ctypes.c_size_t * n)(*token_ids)
        return self._lib.start_inference(
            handler, arr, ctypes.c_size_t(n), ctypes.byref(infer_params)
        )
    
  
    def has_next_token(self, handler):
        return self._lib.has_next_token(handler)

    def get_next_token(self, handler):
        return self._lib.get_next_token(handler)

    def end_inference(self, handler):
        self._lib.end_inference(handler)

    def destroy_handler(self, handler):
        self._lib.destroy_handler(handler)
        
    def get_logits(self, handler, token_ids):
        n = len(token_ids)
        arr = (ctypes.c_size_t * n)(*token_ids)

        logits = self._lib.get_logits(
            handler,
            arr,
            ctypes.c_size_t(n),
        )

        if not logits.data:
            raise RuntimeError("get_logits returned NULL data pointer")

        return logits
