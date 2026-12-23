#!/usr/bin/env python3
"""
Build attention-internal reference tensors for one Gemma 4 layer from the HF dump,
named like the C++ dumps in gqa_gemma4.cpp:

  layer_XX.attn.Q     [S, 8*hd]   q_norm output + RoPE      (C++: Q_out, fused norm+RoPE)
  layer_XX.attn.K     [S, 2*hd]   k_norm output + RoPE      (C++: K_out)
  layer_XX.attn.V     [S, 2*hd]   v_norm output             (C++: V_out after V-norm)
  layer_XX.attn.QkTV  [S, 8*hd]   softmax(Q K^T) V, scale 1, causal (+ window); before o_proj

Usage:
    python3 make_attn_ref.py [--layer 0] [--ref ~/models/gemma4_ref]

Only for layers that compute their own K/V (0..23) and are in the reference dump's
--layers list (default 0, 5, 23, 24, 41).
"""

import argparse
import os
from pathlib import Path

import numpy as np

SLIDING_WINDOW = 512


def rope_half_split(x, theta, rope_pairs):
    """x: [S, H, hd]. Pair j <-> j + hd/2 (HF rotate_half). Pairs >= rope_pairs untouched."""
    S, _, hd = x.shape
    half = hd // 2
    j = np.arange(half, dtype=np.float64)
    inv_freq = np.where(j < rope_pairs, theta ** (-2.0 * j / hd), 0.0)
    ang = np.arange(S, dtype=np.float64)[:, None] * inv_freq[None, :]  # [S, half]
    cos = np.cos(ang)[:, None, :]
    sin = np.sin(ang)[:, None, :]
    x1, x2 = x[..., :half], x[..., half:]
    return np.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], axis=-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layer", type=int, default=0)
    ap.add_argument("--ref", default=os.path.expanduser("~/models/gemma4_ref"))
    a = ap.parse_args()

    ref, L = Path(a.ref), a.layer
    full = (L % 6 == 5)
    hd = 512 if full else 256
    theta = 1_000_000.0 if full else 10_000.0
    rope_pairs = 64 if full else hd // 2  # proportional RoPE on full layers

    def load(name):
        return np.load(ref / f"layer_{L:02d}.self_attn.{name}.npy").astype(np.float64)

    q = load("q_norm")  # [S, 8, hd]  (after norm, before RoPE)
    k = load("k_norm")  # [S, 2, hd]
    v = load("v_norm")  # [S, 2, hd]
    S, Hq, _ = q.shape
    Hkv = k.shape[1]

    q = rope_half_split(q, theta, rope_pairs)
    k = rope_half_split(k, theta, rope_pairs)

    # attention, scale 1.0
    i = np.arange(S)[:, None]
    jj = np.arange(S)[None, :]
    mask = jj <= i
    if not full:
        mask &= (i - jj) < SLIDING_WINDOW
    out = np.zeros((S, Hq, hd))
    group = Hq // Hkv
    for h in range(Hq):
        kv = h // group
        s = q[:, h, :] @ k[:, kv, :].T
        s = np.where(mask, s, -np.inf)
        s = np.exp(s - s.max(axis=1, keepdims=True))
        p = s / s.sum(axis=1, keepdims=True)
        out[:, h, :] = p @ v[:, kv, :]

    for name, arr in (("Q", q), ("K", k), ("V", v), ("QkTV", out)):
        np.save(ref / f"layer_{L:02d}.attn.{name}.npy", arr.reshape(S, -1).astype(np.float32))

    # sanity: QkTV @ o_proj^T should reproduce HF's self_attn output if this script is right
    print(f"layer {L}: hd {hd}, theta {theta:g}, rope pairs {rope_pairs}, S {S} -> wrote attn.Q/K/V/QkTV")


if __name__ == "__main__":
    main()