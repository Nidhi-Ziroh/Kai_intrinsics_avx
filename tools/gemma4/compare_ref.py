#!/usr/bin/env python3
"""
Compare C++ dumps against the HF reference dump.

Usage:
    python3 compare_ref.py ~/models/gemma4_ref ~/models/gemma4_cpp [name ...]

With no names, compares every .npy in the C++ folder that also exists in the
reference folder. Arrays are reshaped to the reference shape when the sizes match.

Pass rule (bf16 pipeline): cosine >= 0.9999 and max |diff| <= 2% of max |ref|.
"""

import sys
from pathlib import Path

import numpy as np


def compare(name, ref, cpp):
    if ref.size != cpp.size:
        return f"{name:40s} SIZE MISMATCH ref {list(ref.shape)} vs cpp {list(cpp.shape)}"
    cpp = cpp.reshape(ref.shape)
    r, c = ref.astype(np.float64).ravel(), cpp.astype(np.float64).ravel()
    diff = np.abs(r - c)
    scale = max(np.abs(r).max(), 1e-12)
    cos = float(np.dot(r, c) / (np.linalg.norm(r) * np.linalg.norm(c) + 1e-30))
    worst = np.unravel_index(int(diff.argmax()), ref.shape)
    ok = cos >= 0.9999 and diff.max() <= 0.02 * scale
    return (f"{name:40s} {'OK  ' if ok else 'FAIL'} cos {cos:.6f}  "
            f"max|d| {diff.max():.4g} ({100 * diff.max() / scale:.2f}% of max|ref|)  "
            f"mean|d| {diff.mean():.3g}  worst at {tuple(int(i) for i in worst)}: "
            f"ref {ref[worst]:.5g} cpp {cpp[worst]:.5g}")


def main():
    if len(sys.argv) < 3:
        print(__doc__)
        sys.exit(1)
    ref_dir, cpp_dir = Path(sys.argv[1]).expanduser(), Path(sys.argv[2]).expanduser()
    names = sys.argv[3:] or sorted(p.stem for p in cpp_dir.glob("*.npy"))

    for name in names:
        rp, cp = ref_dir / f"{name}.npy", cpp_dir / f"{name}.npy"
        if not rp.exists() or not cp.exists():
            print(f"{name:40s} missing ({'ref' if not rp.exists() else 'cpp'})")
            continue
        print(compare(name, np.load(rp), np.load(cp)))


if __name__ == "__main__":
    main()