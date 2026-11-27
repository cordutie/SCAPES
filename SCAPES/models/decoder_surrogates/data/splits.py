"""Splits of the audio: 80/10/10 inside each file (time) or of whole files (FSDE), and the starts of the atoms."""
from pathlib import Path

import numpy as np


# train, val, test regions of one file of num_samples samples (80, 10, 10 %)
def split_regions(num_samples: int) -> dict:
    a = num_samples * 8 // 10
    b = num_samples * 9 // 10
    return {"train": (0, a), "val": (a, b), "test": (b, num_samples)}


# whole files: names whose basename is in exclude are left out first; the rest are sorted and permuted with seed
def split_files(names, seed=0, exclude=()) -> dict:
    exclude = set(exclude)
    excluded = sorted(n for n in names if Path(n).name in exclude)
    kept = sorted(n for n in names if Path(n).name not in exclude)
    order = np.random.default_rng(seed).permutation(len(kept))
    shuffled = [kept[i] for i in order]
    n_train = len(shuffled) * 8 // 10
    n_val = len(shuffled) // 10
    rest = shuffled[n_train + n_val:]
    half = len(rest) // 2
    return {"train": shuffled[:n_train], "val": shuffled[n_train:n_train + n_val], "test": rest[:half],
            "reserve": rest[half:], "excluded": excluded}


# starts (samples) of the atoms in [lo, hi), each atom must fit before hi: dataset hop, dense hop/4, or random
def atom_starts(lo, hi, spec, mode="dataset", seed=0) -> np.ndarray:
    C, H = spec.atom_samples, spec.hop_samples
    last = hi - C
    if last < lo:
        return np.zeros(0, dtype=np.int64)
    if mode == "dataset":
        return np.arange(lo, last + 1, H, dtype=np.int64)
    if mode == "dense":
        return np.arange(lo, last + 1, H // 4, dtype=np.int64)
    if mode == "random":
        # as many as the dataset mode, uniform in the range, sorted
        n = len(np.arange(lo, last + 1, H))
        rng = np.random.default_rng(seed)
        return np.sort(rng.integers(lo, last + 1, size=n)).astype(np.int64)
    raise ValueError(f"unknown atom mode {mode!r}")


# k distinct sorted items out of n (seeded); all of them when k is None or k >= n
def subset_items(n_items: int, k, seed=0) -> np.ndarray:
    if k is None or k >= n_items:
        return np.arange(n_items, dtype=np.int64)
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(n_items, size=k, replace=False)).astype(np.int64)
