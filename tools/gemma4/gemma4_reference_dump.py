#!/usr/bin/env python3
"""
Gemma 4 E4B reference dump: run the HF model on one fixed prompt and save the
intermediate tensors, so each piece of the kai_intrinsics forward pass can be
checked number by number.

Usage:
    python3 gemma4_reference_dump.py \
        --model ~/models/gemma-4-E4B-it \
        --out   ~/models/gemma4_ref \
        [--prompt "The capital of France is"] [--layers 0 5 23 24 41]

Output (in --out):
    meta.json        token ids, generated tokens, scales actually used
    summary.txt      shape + first/last values of every tensor (quick eyeballing)
    *.npy            float32 arrays, batch dim removed:
      embed.npy                    [S, 2560]      embed_tokens(ids) * 50.5
      ple_token_part.npy           [S, 42, 256]   embed_tokens_per_layer(ids) * 16
      per_layer_inputs.npy         [S, 42, 256]   final PLE inputs (slice i -> layer i)
      layer_XX_out.npy             [S, 2560]      output of decoder layer XX (all 42)
      layer_XX.<submodule>.npy     outputs of every submodule, for the --layers listed
      final_norm.npy               [S, 2560]
      logits_last.npy              [262144]       last position, after softcap
"""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def to_np(t):
    a = t.detach().float().cpu().numpy()
    return a[0] if a.ndim > 1 and a.shape[0] == 1 else a  # drop batch dim


def first_tensor(x):
    if torch.is_tensor(x):
        return x
    if isinstance(x, (tuple, list)) and x and torch.is_tensor(x[0]):
        return x[0]
    return None


def find_text_model(model):
    for m in model.modules():
        if type(m).__name__ == "Gemma4TextModel":
            return m
    raise RuntimeError("Gemma4TextModel not found inside the loaded model")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.path.expanduser("~/models/gemma-4-E4B-it"))
    ap.add_argument("--out", default=os.path.expanduser("~/models/gemma4_ref"))
    ap.add_argument("--prompt", default="The capital of France is")
    ap.add_argument("--layers", type=int, nargs="*", default=[0, 5, 23, 24, 41],
                    help="layers whose submodule outputs are also saved "
                         "(0 first sliding, 5 first full, 23/24 around the shared-KV boundary, 41 last)")
    ap.add_argument("--gen", type=int, default=8, help="greedy tokens to generate")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.set_grad_enabled(False)

    print(f"Loading {args.model} (bf16, CPU, eager attention)...")
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, attn_implementation="eager"
    ).eval()
    print(f"Loaded as {type(model).__name__}")

    tm = find_text_model(model)
    n_layers = len(tm.layers)

    ids = tok(args.prompt, return_tensors="pt").input_ids
    if tok.bos_token_id is not None and ids[0, 0].item() != tok.bos_token_id:
        ids = torch.cat([torch.tensor([[tok.bos_token_id]]), ids], dim=1)
    print(f"Prompt: {args.prompt!r}\nToken ids ({ids.shape[1]}): {ids[0].tolist()}")

    saved = {}

    def save(name, t):
        if t is not None:
            saved[name] = to_np(t)

    hooks = []

    def hook_output(name):
        def fn(_mod, _inp, output):
            save(name, first_tensor(output))
        return fn

    # Embedding (output already includes the scale)
    hooks.append(tm.embed_tokens.register_forward_hook(hook_output("embed")))

    # PLE: wrap the two methods that build per_layer_inputs
    orig_get, orig_proj = tm.get_per_layer_inputs, tm.project_per_layer_inputs

    def get_wrapped(*a, **k):
        r = orig_get(*a, **k)
        save("ple_token_part", r)
        return r

    def proj_wrapped(*a, **k):
        r = orig_proj(*a, **k)
        save("per_layer_inputs", r)
        return r

    tm.get_per_layer_inputs, tm.project_per_layer_inputs = get_wrapped, proj_wrapped

    # Every decoder layer's output
    for i, layer in enumerate(tm.layers):
        hooks.append(layer.register_forward_hook(hook_output(f"layer_{i:02d}_out")))

    # Every submodule of the selected layers
    for i in args.layers:
        if not 0 <= i < n_layers:
            continue
        for sub_name, sub in tm.layers[i].named_modules():
            if sub_name:  # skip the layer itself
                hooks.append(sub.register_forward_hook(hook_output(f"layer_{i:02d}.{sub_name}")))

    hooks.append(tm.norm.register_forward_hook(hook_output("final_norm")))

    # ---- One forward pass over the prompt ----
    logits = model(input_ids=ids).logits  # softcap is applied inside
    saved["logits_last"] = logits[0, -1].float().cpu().numpy()

    for h in hooks:
        h.remove()
    tm.get_per_layer_inputs, tm.project_per_layer_inputs = orig_get, orig_proj

    top5 = torch.topk(logits[0, -1].float(), 5)
    next_id = int(top5.indices[0])

    # ---- Greedy generation, for an end-to-end token check ----
    gen = model.generate(input_ids=ids, max_new_tokens=args.gen, do_sample=False)
    gen_ids = gen[0, ids.shape[1]:].tolist()
    print(f"Next token: {next_id} {tok.decode([next_id])!r}")
    print(f"Greedy {args.gen}: {gen_ids} -> {tok.decode(gen_ids)!r}")

    # ---- Save ----
    for name, arr in saved.items():
        np.save(out / f"{name}.npy", arr.astype(np.float32))

    rotary_scaling = {
        k: float(v) for k, v in vars(tm.rotary_emb).items()
        if k.endswith("attention_scaling") and isinstance(v, (int, float))
    } if hasattr(tm, "rotary_emb") else {}

    meta = {
        "prompt": args.prompt,
        "input_ids": ids[0].tolist(),
        "next_token": next_id,
        "top5_ids": top5.indices.tolist(),
        "top5_logits": [float(x) for x in top5.values],
        "generated_ids": gen_ids,
        "generated_text": tok.decode(gen_ids),
        "embed_scale_used": float(tm.embed_tokens.embed_scale.to(torch.bfloat16)),
        "rotary_attention_scaling": rotary_scaling,
        "detailed_layers": args.layers,
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2))

    with open(out / "summary.txt", "w") as f:
        for name in sorted(saved):
            a = saved[name]
            flat = a.reshape(-1)
            f.write(f"{name:55s} {str(list(a.shape)):18s} "
                    f"first {np.array2string(flat[:3], precision=5)}  "
                    f"last {np.array2string(flat[-3:], precision=5)}\n")

    print(f"\nSaved {len(saved)} tensors to {out}")
    print(f"embed scale used: {meta['embed_scale_used']}  rotary scaling: {rotary_scaling}")


if __name__ == "__main__":
    main()