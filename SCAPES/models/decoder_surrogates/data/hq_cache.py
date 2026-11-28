"""Latent cache of a large set of stereo files: one random excerpt of each file, split by whole files into train and val.

    python -m SCAPES.models.decoder_surrogates.data.hq_cache --list files.txt --cache-root DIR [--seconds 90] [--val 0.03]

Writes <cache-root>/MTGHQ/{train,val}_dataset.pt in the format of data/cache.py. The arrays are allocated once."""
import argparse
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio

from ..geometry import AtomSpec, LATENT_DIM, SAMPLE_RATE
from .cache import CODEC_NAME, codec_encode_fn, encode_file_atoms
from .splits import atom_starts


# at most `seconds` of a file from a random place, float32 [2, N] at 44100 Hz
def read_excerpt(path, seconds, rng):
    info = sf.info(str(path))
    n = int(seconds * info.samplerate)
    start = int(rng.integers(0, max(1, info.frames - n)))
    data, sr = sf.read(str(path), start=start, frames=n, dtype="float32", always_2d=True)
    x = torch.from_numpy(data.T.copy())[:2]
    if sr != SAMPLE_RATE:
        x = torchaudio.functional.resample(x, sr, SAMPLE_RATE)
    return x[:, :int(seconds * SAMPLE_RATE)]


def build(files, split, out, seconds, encode_fn, spec=AtomSpec()):
    if out.exists():
        return
    A, most = spec.atom_latents, int(seconds * SAMPLE_RATE)
    per_file = len(atom_starts(0, most, spec, "dataset"))
    audio = torch.zeros(2 * most * len(files), dtype=torch.float16)
    latent = torch.zeros(2 * per_file * len(files), LATENT_DIM, A, dtype=torch.float16)
    starts = torch.zeros(len(latent), dtype=torch.int64)
    stream = torch.zeros(len(latent), dtype=torch.int64)
    streams, offset, items = [], 0, 0
    rng = np.random.default_rng(0)
    for i, path in enumerate(files):
        try:
            x = read_excerpt(path, seconds, rng)
        except Exception as exc:
            print(f"  skipped {path}: {type(exc).__name__}", flush=True)
            continue
        N = x.shape[1]
        rel = [int(s) for s in atom_starts(0, N, spec, "dataset")]
        if not rel or x.shape[0] != 2:
            continue
        z = encode_file_atoms(x, rel, spec, encode_fn)                     # [2, K, 64, A]
        for c in range(2):
            streams.append({"file": str(path), "channel": c, "offset": offset, "length": N})
            audio[offset:offset + N] = x[c].half()
            latent[items:items + len(rel)] = z[c]
            starts[items:items + len(rel)] = offset + torch.tensor(rel)
            stream[items:items + len(rel)] = len(streams) - 1
            offset += N
            items += len(rel)
        if i % 50 == 0:
            print(f"  {split}: {i} / {len(files)} files", flush=True)
    # the views keep the whole allocation in the file; the unused tail is only the short files
    data = {"audio": audio[:offset], "starts": starts[:items].clone(), "stream": stream[:items].clone(),
            "latent": latent[:items], "streams": streams, "spec": {"new_latents": spec.new_latents},
            "dataset": "MTGHQ", "split": split, "mode": "dataset", "codec_weights": CODEC_NAME}
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    torch.save(data, tmp)
    tmp.rename(out)
    print(f"{out}: {len(streams) // 2} files, {items} items, {offset / 2 / SAMPLE_RATE / 3600:.1f} h", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--list", required=True)
    p.add_argument("--cache-root", required=True)
    p.add_argument("--seconds", type=float, default=90)
    p.add_argument("--val", type=float, default=0.03)
    a = p.parse_args()
    files = [line for line in Path(a.list).read_text().splitlines() if line]
    order = np.random.default_rng(0).permutation(len(files))
    n_val = max(1, int(a.val * len(files)))
    parts = {"val": [files[i] for i in order[:n_val]], "train": [files[i] for i in order[n_val:]]}
    encode_fn = codec_encode_fn("cuda" if torch.cuda.is_available() else "cpu")
    for split in ("val", "train"):
        build(parts[split], split, Path(a.cache_root) / "MTGHQ" / f"{split}_dataset.pt", a.seconds, encode_fn)


if __name__ == "__main__":
    main()
