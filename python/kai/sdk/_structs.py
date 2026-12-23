"""ctypes structure definitions mirroring the C++ structs."""

import ctypes


class ModelParams(ctypes.Structure):
    """
    Mirrors configs::model_params from src/runtime/model_params.hpp.

    Layout targets 64-bit Linux (x86_64) with 8-byte size_t/pointer.
    std::unique_ptr<rope_scaling> is treated as a raw 8-byte pointer (c_void_p)
    and must be set to None (NULL) -- load_model does not access this field.
    """

    _fields_ = [
        ("context_length", ctypes.c_size_t),
        ("hidden_activation", ctypes.c_char_p),
        ("hidden_size", ctypes.c_size_t),
        ("intermediate_size", ctypes.c_size_t),
        ("max_position_embeddings", ctypes.c_size_t),
        ("original_max_position_embeddings", ctypes.c_size_t),
        ("num_attention_heads", ctypes.c_size_t),
        ("attention_bias", ctypes.c_bool),
        ("max_window_layers", ctypes.c_size_t),
        ("sliding_window", ctypes.c_size_t),
        ("use_sliding_window", ctypes.c_bool),
        ("mlp_bias", ctypes.c_bool),
        ("num_hidden_layers", ctypes.c_size_t),
        ("num_key_value_heads", ctypes.c_size_t),
        ("rms_norm_eps", ctypes.c_float),
        ("rope_scaling", ctypes.c_void_p),  # unique_ptr -> NULL
        ("rope_theta", ctypes.c_float),
        ("dtype", ctypes.c_char_p),
        ("tie_word_embeddings", ctypes.c_bool),
        ("vocab_size", ctypes.c_size_t),
        ("partial_rotary_factor", ctypes.c_float),
        ("qk_layernorm", ctypes.c_bool),
        ("model_name", ctypes.c_char_p),
        ("bos_token_id", ctypes.c_int32),
        ("eos_token_ids", ctypes.POINTER(ctypes.c_size_t)),
        ("eos_token_size", ctypes.c_size_t),
    ]


class InferenceParam(ctypes.Structure):
    """
    Mirrors configs::inference_param from src/runtime/inference_params.hpp.
    """

    _fields_ = [
        ("temperature", ctypes.c_float),
        ("top_p", ctypes.c_float),
        ("max_length", ctypes.c_size_t),
        ("eos_enabled", ctypes.c_bool),
    ]
