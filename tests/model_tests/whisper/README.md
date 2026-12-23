# Whisper Audio Preparation & Model Conversion Guide

## 1. Download Sample Audio

Download the sample audio file from the link below:

* **Audio file**: [harvard.wav](https://www.kaggle.com/datasets/pavanelisetty/sample-audio-files-for-speech-recognition)

**Steps:**

1. Open the link
2. Click on the **three dots (⋮)**
3. Select **Download**

---

## 2. Generate `harvard.bin` for C++ Input

Use the following Python script to preprocess the audio file and generate a binary file (`harvard.bin`) that can be used as input for your `test.cpp`.

### Python Script

```python
from transformers import WhisperProcessor, WhisperForConditionalGeneration
import librosa
import torch

# Load model + processor
model_name = "openai/whisper-small"
processor = WhisperProcessor.from_pretrained(model_name)
model = WhisperForConditionalGeneration.from_pretrained(
    model_name,
    device_map="auto",
    attn_implementation="eager"
)

# Load audio (Whisper expects 16kHz)
audio_path = "harvard.wav"  # Update this path if needed
audio, sr = librosa.load(audio_path, sr=16000)

# Preprocess audio
inputs = processor(audio, sampling_rate=16000, return_tensors="pt")

# Generate binary input for C++ code
x = inputs["input_features"]
x = x.squeeze(0).contiguous()
x = x.to(torch.float32)
x.numpy().tofile("harvard.bin")
```

**Output:**

* `harvard.bin` → Input file for your C++ pipeline

---

## 3. Convert Hugging Face Model Weights (F16 → BF16 / FP32)

For larger Whisper models (e.g., `whisper-large-v3`, `whisper-large-v3-turbo`), you may need to convert weights to a different precision format such as **BF16** or **FP32**.

### Python Script for Conversion

```python
import torch
from transformers import AutoModelForSpeechSeq2Seq

model_id = "openai/whisper-large-v3-turbo"

# Change torch.dtype as needed (torch.float32, torch.bfloat16, etc.)
model = AutoModelForSpeechSeq2Seq.from_pretrained(
    model_id,
    torch_dtype=torch.bfloat16,
    low_cpu_mem_usage=True,
    use_safetensors=True
)

# Save converted model
save_directory = "./whisper_large_v3_turbo"
model.save_pretrained(save_directory)
```

**Output:**

* `model.safetensors` saved in `./whisper_large_v3_turbo`
* Converted weights in desired precision format

---

## Notes

* Ensure audio is always resampled to **16kHz**, as required by Whisper.
* Use **BF16** for better performance on supported hardware (e.g., AVX-512 BF16).
* Use **FP32** if higher precision is required or BF16 is unsupported.
* The generated `.bin` file is raw float data—ensure your C++ code reads it accordingly.

---

## Summary

| Step | Description                      |
| ---- | -------------------------------- |
| 1    | Download `harvard.wav`           |
| 2    | Convert audio → `harvard.bin`    |
| 3    | Convert model weights (optional) |

---

This workflow prepares both:

* **Input data (`.bin`) for C++ inference**
* **Model weights in compatible precision**
