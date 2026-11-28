"""Latent cache of a large set of short stereo clips (mtgjamhq-mini), written to disk as it goes, so its size does not
depend on the memory of the machine.

    python -m SCAPES.models.decoder_surrogates.data.mini_cache --clips DIR --cache-root DIR [--val-clips 600]

--clips holds manifest.csv (columns file, split). Writes <cache-root>/<name of DIR>/{train,val}_dataset.pt, each with
its audio and latents beside it in raw files (<split>_dataset.audio.bin, .latent.bin) that data/cache.py maps. val
takes --val-clips clips evenly spread over the val split. An interrupted build goes on where it stopped."""
import argparse
import csv
import json
import os
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from ..geometry import AtomSpec, LATENT_DIM, SAMPLE_RATE
from .cache import CODEC_NAME, codec_encode_fn, encode_atoms, read_audio
from .splits import atom_starts

GROUP = 8                   # clips encoded together
KEEP_FREE_GB = 40


# one clip as float32 [2, N] at 44100 Hz, or None
def load(path):
    try:
        x = read_audio(path)
    except Exception as exc:
        print(f"  skipped {path}: {type(exc).__name__}", flush=True)
        return None
    return x if x.shape[0] == 2 else None


def build(files, split, out, encode_fn, spec=AtomSpec(), batch=96):
    if out.exists():
        return
    C, A = spec.atom_samples, spec.atom_latents
    audio_path, latent_path = out.with_suffix(".audio.bin"), out.with_suffix(".latent.bin")
    log_path = out.with_suffix(".progress.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    # the log has one line per finished clip; the raw files are cut back to what it covers
    records = [json.loads(line) for line in log_path.read_text().splitlines() if line.endswith("}")] if log_path.exists() else []
    samples = sum(2 * r["samples"] for r in records if r["samples"])
    items = sum(2 * r["atoms"] for r in records)
    for path, size in ((audio_path, 2 * samples), (latent_path, 2 * items * LATENT_DIM * A)):
        with open(path, "ab") as f:
            f.truncate(size)
    log_path.write_text("".join(json.dumps(r) + "\n" for r in records))
    todo = files[len(records):]
    with open(audio_path, "ab") as audio, open(latent_path, "ab") as latent, open(log_path, "a") as log, \
            ThreadPoolExecutor(8) as pool:
        for g in range(0, len(todo), GROUP):
            names = todo[g:g + GROUP]
            clips = list(pool.map(load, names))
            starts = [[] if x is None else [int(s) for s in atom_starts(0, x.shape[1], spec, "dataset")] for x in clips]
            # segments in the order (clip, atom, channel): the two channels of one atom are consecutive
            segments = [x[c, s:s + C] for x, ss in zip(clips, starts) for s in ss for c in range(2)]
            z = encode_atoms(encode_fn, torch.stack(segments), batch=batch).cpu().half() if segments else None
            first = 0
            for name, x, ss in zip(names, clips, starts):
                n = len(ss)
                if n:
                    audio.write(x.half().numpy().tobytes())                                  # left, then right
                    part = z[first:first + 2 * n].reshape(n, 2, LATENT_DIM, A).permute(1, 0, 2, 3)
                    latent.write(part.contiguous().numpy().tobytes())                       # [2, n, 64, A]
                    first += 2 * n
                record = {"file": str(name), "samples": x.shape[1] if n else 0, "atoms": n}
                records.append(record)
                for f in (audio, latent):
                    f.flush()
                log.write(json.dumps(record) + "\n")
            for f in (audio, latent):                   # the data is on disk before the log says so
                os.fsync(f.fileno())
            log.flush()
            if (g // GROUP) % 250 == 0:
                print(f"  {split}: {len(records)} / {len(files)} clips", flush=True)
    streams, start_parts, stream_parts, offset = [], [], [], 0
    for r in records:
        if not r["atoms"]:
            continue
        rel = torch.tensor([int(s) for s in atom_starts(0, r["samples"], spec, "dataset")], dtype=torch.int64)
        for c in range(2):
            streams.append({"file": r["file"], "channel": c, "offset": offset, "length": r["samples"]})
            start_parts.append(offset + rel)
            stream_parts.append(torch.full((len(rel),), len(streams) - 1, dtype=torch.int64))
            offset += r["samples"]
    items = sum(len(s) for s in start_parts)
    data = {"audio": {"file": audio_path.name, "shape": [offset]},
            "latent": {"file": latent_path.name, "shape": [items, LATENT_DIM, A]},
            "starts": torch.cat(start_parts), "stream": torch.cat(stream_parts), "streams": streams,
            "spec": {"new_latents": spec.new_latents}, "dataset": out.parent.name, "split": split, "mode": "dataset",
            "codec_weights": CODEC_NAME}
    tmp = out.with_name(out.name + ".tmp")
    torch.save(data, tmp)
    tmp.rename(out)
    print(f"{out}: {len(streams) // 2} clips, {items} items, {offset / 2 / SAMPLE_RATE / 3600:.1f} h", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--clips", required=True, type=Path)
    p.add_argument("--cache-root", required=True, type=Path)
    p.add_argument("--val-clips", type=int, default=600)
    p.add_argument("--new-latents", type=int, default=AtomSpec().new_latents)
    a = p.parse_args()
    clips = a.clips.resolve()
    rows = list(csv.DictReader(open(clips / "manifest.csv")))
    train = [str(clips / r["file"]) for r in rows if r["split"] == "train"]
    val = [str(clips / r["file"]) for r in rows if r["split"] == "val"]
    if len(val) > a.val_clips:
        val = [val[int(i)] for i in np.linspace(0, len(val) - 1, a.val_clips)]
    root = a.cache_root / clips.name
    # 10 s of stereo audio as float16 and its latents: about 1.9 MB a clip
    need = sum(1.9e-3 for _ in train + val) - sum(f.stat().st_size for f in root.glob("*.bin")) / 1e9
    a.cache_root.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(a.cache_root).free / 1e9
    print(f"{len(train)} train and {len(val)} val clips, about {need:.0f} GB to write, {free:.0f} GB free", flush=True)
    done = all((root / f"{s}_dataset.pt").exists() for s in ("train", "val"))
    if not done and free - need < KEEP_FREE_GB:
        raise SystemExit("not enough room: nothing written")
    torch.set_num_threads(2)
    encode_fn = codec_encode_fn("cuda" if torch.cuda.is_available() else "cpu")
    spec = AtomSpec(new_latents=a.new_latents)
    build(val, "val", root / "val_dataset.pt", encode_fn, spec)
    build(train, "train", root / "train_dataset.pt", encode_fn, spec)


if __name__ == "__main__":
    main()
