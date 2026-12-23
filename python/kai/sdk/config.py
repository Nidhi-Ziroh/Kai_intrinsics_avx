"""Model configuration loading from HuggingFace config.json files."""

import json
from pathlib import Path
import os

# ── HuggingFace config.json -> ModelParams mapping ──────────────────────────

def load_model_config(weights_dir: str, model_name: str | None = None) -> dict:
    """
    Load model configuration from config.json in the weights directory.

    Reads a standard HuggingFace config.json and maps its fields to the
    dict format expected by ``_build_model_params`` / the C++ ModelParams struct.

    Parameters
    ----------
    weights_dir : str
        Path to the directory containing config.json and weight files.
    model_name : str or None
        Override for the model name used for dispatch. If None, the name
        is derived from config.json (``_name_or_path`` or ``model_type``).
    """

    download_weights_if_needed(model_name,weights_dir)

    config_path = Path(weights_dir) / "config.json"
    if not config_path.exists():
        raise FileNotFoundError(
            f"config.json not found in {weights_dir}. "
            "Ensure the weights directory contains HuggingFace model files."
        )

    with open(config_path) as f:
        hf = json.load(f)

    model_type = hf.get("model_type", "unknown")

    # eos_token_id can be int or list in HuggingFace configs
    eos_raw = hf.get("eos_token_id", [])
    eos_ids = eos_raw if isinstance(eos_raw, list) else [eos_raw]

    # Derive model name: CLI override > config._name_or_path > model_type
    resolved_name = model_name or hf.get("_name_or_path", model_type)

    max_pos = hf.get("max_position_embeddings", 2048)

    return {
        "context_length": max_pos,
        "hidden_activation": hf.get("hidden_act", "silu").encode(),
        "hidden_size": hf["hidden_size"],
        "intermediate_size": hf["intermediate_size"],
        "max_position_embeddings": max_pos,
        "original_max_position_embeddings": hf.get(
            "original_max_position_embeddings", max_pos,
        ),
        "num_attention_heads": hf["num_attention_heads"],
        "attention_bias": hf.get("attention_bias", False),
        "max_window_layers": hf.get("max_window_layers", 0),
        "sliding_window": hf.get("sliding_window", 0) or 0,
        "use_sliding_window": hf.get("use_sliding_window", False),
        "mlp_bias": hf.get("mlp_bias", False),
        "num_hidden_layers": hf["num_hidden_layers"],
        "num_key_value_heads": hf.get(
            "num_key_value_heads", hf["num_attention_heads"],
        ),
        "rms_norm_eps": hf.get("rms_norm_eps", 1e-6),
        "rope_theta": hf.get("rope_theta", 10000.0),
        "dtype": hf.get("torch_dtype", "bfloat16").encode(),
        "tie_word_embeddings": hf.get("tie_word_embeddings", False),
        "vocab_size": hf["vocab_size"],
        "partial_rotary_factor": hf.get("partial_rotary_factor", 1.0),
        "qk_layernorm": hf.get("qk_layernorm", False),
        "model_name": resolved_name,
        "bos_token_id": hf.get("bos_token_id", 0),
        "eos_token_ids": eos_ids,
    }

def download_weights_if_needed(model_name, weights_path):
        """
        Download model weights from Hugging Face if weights_path does not exist.
        model_name: Hugging Face model identifier (e.g., 'meta-llama/Llama-2-7b-hf')
        weights_path: Local directory to store weights
        """
        if not os.path.exists(weights_path):
            print(f"[INFO] Weights not found at {weights_path}. Downloading from Hugging Face: {model_name}")
            from huggingface_hub import snapshot_download, login
            # Replace with your actual Hugging Face access token
            HF_TOKEN = "<REDACTED>"
            login(token=HF_TOKEN)
            snapshot_download(
                repo_id=model_name,
                local_dir=weights_path,
                local_dir_use_symlinks=False,
                ignore_patterns=["original/**"]    # Skip the 'original' folder
            )
            print(f"[INFO] Weights downloaded to {weights_path}\n")
# ── Defaults ────────────────────────────────────────────────────────────────

DEFAULT_INFERENCE_PARAMS = {
    "temperature": 0.7,
    "top_p": 0.9,
    "max_length": 32,
    "eos_enabled": True,
}

DEFAULT_LIB_PATH = str(
    Path(__file__).resolve().parents[3] / "build" / "lib" / "libkai_runtime.so"
)
