"""High-level KAI inference engine with tokenization."""

import ctypes

from transformers import AutoTokenizer
import numpy as np

from ._bindings import KaiBindings
from ._structs import ModelParams, InferenceParam
from .config import load_model_config, DEFAULT_LIB_PATH


def _build_model_params(config):
    """
    Build a ModelParams ctypes struct from a config dict.

    Returns (ModelParams, eos_array). The eos_array must be kept alive
    for the lifetime of the struct since the struct holds a raw pointer to it.
    """
    params = ModelParams()

    params.context_length = config["context_length"]
    params.hidden_activation = config["hidden_activation"]
    params.hidden_size = config["hidden_size"]
    params.intermediate_size = config["intermediate_size"]
    params.max_position_embeddings = config["max_position_embeddings"]
    params.original_max_position_embeddings = config["original_max_position_embeddings"]
    params.num_attention_heads = config["num_attention_heads"]
    params.attention_bias = config["attention_bias"]
    params.max_window_layers = config["max_window_layers"]
    params.sliding_window = config["sliding_window"]
    params.use_sliding_window = config["use_sliding_window"]
    params.mlp_bias = config["mlp_bias"]
    params.num_hidden_layers = config["num_hidden_layers"]
    params.num_key_value_heads = config["num_key_value_heads"]
    params.rms_norm_eps = config["rms_norm_eps"]
    params.rope_scaling = None  # unique_ptr -> NULL
    params.rope_theta = config["rope_theta"]
    params.dtype = config["dtype"]
    params.tie_word_embeddings = config["tie_word_embeddings"]
    params.vocab_size = config["vocab_size"]
    params.partial_rotary_factor = config["partial_rotary_factor"]
    params.qk_layernorm = config["qk_layernorm"]
    params.model_name = config["model_name"].encode('utf-8')
    params.bos_token_id = config["bos_token_id"]

    # Build eos_token_ids C array -- caller must keep reference alive
    eos_ids = config["eos_token_ids"]
    eos_arr = (ctypes.c_size_t * len(eos_ids))(*eos_ids)
    params.eos_token_ids = ctypes.cast(eos_arr, ctypes.POINTER(ctypes.c_size_t))
    params.eos_token_size = len(eos_ids)

    return params, eos_arr


class KaiEngine:
    """
    High-level inference engine for the KAI runtime.

    Automatically detects the model type by reading ``config.json``
    from the weights directory. Supports any model whose config.json
    follows the HuggingFace format (Qwen, Llama, etc.).

    Usage::

        engine = KaiEngine(weight_dir="/path/to/weights")
        response = engine.generate("What is the capital of France?")
        print(response)
        engine.close()

    Or as a context manager::

        with KaiEngine(weight_dir="/path/to/weights") as engine:
            for text in engine.generate_stream("Hello"):
                print(text, end="", flush=True)
    """

    def __init__(
        self,
        weight_dir,
        lib_path=DEFAULT_LIB_PATH,
        model_config=None,
        model_name=None,
        tokenizer_path=None,
    ):
        self._handler = None
        self._eos_arr = None  # prevent GC of eos array
        self._weight_dir = weight_dir

        # Auto-load config from weights directory when not provided
        if model_config is not None:
            self._config = model_config
        else:
            self._config = load_model_config(weight_dir, model_name=model_name)

        self._bindings = KaiBindings(lib_path)

        # Load tokenizer from the weights directory (contains tokenizer.json)
        tok_path = tokenizer_path or weight_dir
        self._tokenizer = AutoTokenizer.from_pretrained(tok_path)

    @property
    def model_name(self) -> str:
        return self._config.get("model_name", "unknown")

    @property
    def config(self) -> dict:
        return dict(self._config)

    def _ensure_handler(self):
        """Initialize or re-initialize the C++ handler if needed."""
        if self._handler is not None:
            return
        model_params, self._eos_arr = _build_model_params(self._config)
        self._handler = self._bindings.initialize(model_params, self._weight_dir)

    def _release_handler(self):
        """Destroy the current handler."""
        if self._handler is not None:
            self._bindings.destroy_handler(self._handler)
            self._handler = None
            self._eos_arr = None

    def tokenize(self, text, use_chat_template=True):
        """Convert text to token IDs, optionally applying the chat template."""
        if use_chat_template:
            messages = [{"role": "user", "content": text}]
            return self._tokenizer.apply_chat_template(
                messages, add_generation_prompt=False
            )
        return self._tokenizer.encode(text)

    def detokenize(self, token_ids):
        """Convert token IDs back to text."""
        return self._tokenizer.decode(token_ids, skip_special_tokens=True)

    def generate(
        self,
        prompt,
        max_length=32,
        temperature=0.7,
        top_p=0.9,
        eos_enabled=True,
        use_chat_template=True,
    ):
        """Generate a complete text response from a prompt."""
        generated_ids = list(
            self.generate_tokens(
                prompt, max_length, temperature, top_p, eos_enabled, use_chat_template
            )
        )
        return self.detokenize(generated_ids)

    def generate_stream(
        self,
        prompt,
        max_length=32,
        temperature=0.7,
        top_p=0.9,
        eos_enabled=True,
        use_chat_template=True,
    ):
        """
        Stream-generate text, yielding decoded fragments incrementally.

        Uses incremental detokenization to handle multi-byte characters.
        """
        buffer = []
        prev_text = ""

        for token_id in self.generate_tokens(
            prompt, max_length, temperature, top_p, eos_enabled, use_chat_template
        ):
            buffer.append(token_id)
            current_text = self._tokenizer.decode(buffer, skip_special_tokens=True)
            if len(current_text) > len(prev_text):
                yield current_text[len(prev_text):]
                prev_text = current_text

    def generate_tokens(
        self,
        prompt,
        max_length=512,
        temperature=0.7,
        top_p=0.9,
        eos_enabled=True,
        use_chat_template=True,
    ):
        """
        Core generation loop: yields raw token IDs.

        Lifecycle: tokenize -> start_inference -> has_next_token/get_next_token
        loop -> end_inference -> destroy handler (required because end_inference
        resets the internal transformer).
        """
        self._ensure_handler()
        input_ids = self.tokenize(prompt, use_chat_template=use_chat_template)
        infer_params = InferenceParam()
        infer_params.temperature = temperature
        infer_params.top_p = top_p
        infer_params.max_length = max_length
        infer_params.eos_enabled = eos_enabled

        try:
            first_token = self._bindings.start_inference(
                self._handler, input_ids, infer_params
            )
            yield first_token

            while self._bindings.has_next_token(self._handler):
                token_id = self._bindings.get_next_token(self._handler)
                yield token_id

            self._bindings.end_inference(self._handler)

        except Exception:
            try:
                self._bindings.end_inference(self._handler)
            except Exception:
                pass
            raise

        finally:
            # end_inference destroys the transformer (m_transformer.reset()),
            # so the handler is no longer usable -- must re-create next time.
            self._release_handler()

    def close(self):
        """Clean up resources. Safe to call multiple times."""
        self._release_handler()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
        return False

    def __del__(self):
        self.close()
        
    def get_logits(self, prompt):
        self._ensure_handler()

        tokens = self.tokenize(prompt, use_chat_template=False)

        logits = self._bindings.get_logits(self._handler, tokens)

        
        arr = np.ctypeslib.as_array(logits.data, shape=(logits.size,)).copy()

        self._bindings.end_inference(self._handler)
        self._release_handler()

        return arr
