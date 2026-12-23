# KAI Runtime - Python SDK

Python SDK for the KAI runtime shared library. Handles tokenization of user input, calls the C++ inference engine via ctypes, and detokenizes the output.

Supports any model whose weights directory contains a HuggingFace-format `config.json` (Qwen, Llama, and more). The model type is auto-detected at runtime.

## Prerequisites

- Intel oneAPI toolkit (for `icpx` compiler and runtime libraries)
- Python 3.10+
- HuggingFace `transformers` library
- Model weights in safetensor format (with `config.json` and `tokenizer.json`)

## Setup

### 1. Build the shared library

```bash
cd /home/intel/ziroh/runtime
source /opt/intel/oneapi/setvars.sh

cmake -B build -DBUILD_SHARED_LIBS=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build -j$(nproc)
```

This produces `build/lib/libkai_runtime.so`.

### 2. Install the SDK

```bash
cd /home/intel/ziroh/runtime/python
pip install -e .
```

Or install dependencies only:

```bash
pip install -r requirements.txt
```

## Usage

Always source the Intel oneAPI environment first:

```bash
source /opt/intel/oneapi/setvars.sh
```

### CLI - Single prompt

```bash
python3 main.py --weight-dir /path/to/qwen_weights "What is the capital of France?"
```

With streaming output:

```bash
python3 main.py --weight-dir /path/to/llama_weights "Explain quantum computing" --stream
```

### CLI - Interactive mode

```bash
python3 main.py --weight-dir /path/to/weights
```

```
KAI Runtime - Interactive Mode (Ctrl+D or 'quit' to exit)
Model weights: /path/to/weights

>>> What is 2+2?

The answer is 4.

>>> quit
```

### CLI options

```
python3 main.py [PROMPT] [OPTIONS]

positional arguments:
  PROMPT                Text prompt (omit for interactive mode)

options:
  --weight-dir PATH     Path to model weights directory (required)
                        Must contain config.json and tokenizer.json
  --model-name          namespace/repo_name as defined by hf
  --lib-path PATH       Path to libkai_runtime.so (auto-detected if omitted)
  --max-length N        Maximum tokens to generate (default: 32)
  --temperature FLOAT   Sampling temperature (default: 0.7)
  --top-p FLOAT         Top-p nucleus sampling (default: 0.9)
  --no-chat-template    Send raw text without chat template wrapping
  --stream              Stream tokens as they are generated
```

### Programmatic usage

```python
from kai import KaiEngine

# Auto-detects model type from config.json in the weights directory
with KaiEngine(weight_dir="/path/to/qwen_weights") as engine:
    response = engine.generate("What is the capital of France?")
    print(response)
```

```python
# Works the same way with Llama weights
with KaiEngine(weight_dir="/path/to/llama_weights") as engine:
    for text in engine.generate_stream("Tell me a story"):
        print(text, end="", flush=True)
    print()
```

```python
# Inspect what config was loaded
from kai import load_model_config

config = load_model_config("/path/to/weights")
print(config["model_name"])   # e.g. "Qwen/Qwen2.5-1.5B-Instruct"
print(config["hidden_size"])  # e.g. 1536
```

```python
# Override config or provide a custom one
custom_config = {...}
engine = KaiEngine(weight_dir="/path/to/weights", model_config=custom_config)
```

## Project structure

```
python/
  pyproject.toml   # SDK packaging (pip install -e .)
  kai/
    __init__.py    # Package exports (KaiEngine, ModelParams, InferenceParam, load_model_config)
    _structs.py    # ctypes struct definitions mirroring C++ model_params / inference_param
    _bindings.py   # Loads libkai_runtime.so, sets up C function signatures
    config.py      # Reads config.json from weights directory, maps to ModelParams
    engine.py      # High-level KaiEngine class (tokenize -> infer -> detokenize)
  main.py          # CLI entry point
  requirements.txt # Python dependencies
  README.md        # This file
```
