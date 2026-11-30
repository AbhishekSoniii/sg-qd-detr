"""Precompute per-query CLAP joint-space similarity curves (z-normalised) used by the `clap_prior` flag."""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
from clap_baseline import similarities  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# ===== z-normalise a curve (mean 0, std 1) =====
def znorm(s):
    return ((s - s.mean()) / (s.std() + 1e-6)).astype(np.float32)


# ===== precompute the CLAP similarity curve of every question (input of the '+ CLAP prior' versions) =====
if __name__ == "__main__":
    torch.set_num_threads(4)
    for D, splits in [("castella", ["train", "val", "test"]), ("realtest", [None])]:
        base = os.path.join(ROOT, "data", D)
        out = os.path.join(base, "clap_sim")
        os.makedirs(out, exist_ok=True)
        for s in splits:
            j = f"{base}/castella_{s}_release.jsonl" if s else f"{base}/realtest.jsonl"
            for q, sim in similarities(j, f"{base}/clap", f"{base}/clap_text").items():
                np.save(os.path.join(out, f"{q}.npy"), znorm(sim))
        print(D, len(os.listdir(out)))
