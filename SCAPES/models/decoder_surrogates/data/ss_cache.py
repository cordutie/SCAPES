"""Training cache of the SpectroStream surrogate: 48 kHz stereo audio and its latents; an item is a window of latent
frames and one channel.

    python -m SCAPES.models.decoder_surrogates.data.ss_cache --cache-root DIR --clips DIR        (a manifest.csv set)
    python -m SCAPES.models.decoder_surrogates.data.ss_cache --cache-root DIR --corpus DIR       (split by time, 80/10/10)

Writes <cache-root>/<name>/{train,val}_dataset.pt, the audio and the latents in raw files beside them."""
import argparse
import csv
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio

from ..ss_surrogate import SS_HOP, SS_LATENCY, SS_LATENT_DIM, SS_SAMPLE_RATE
from .splits import split_regions

WARMUP, OUTPUT = 26, 16            # latent frames of an item: before the loss, and under it
VAL_CLIPS = 600


def read_48k(path):
    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    x = torch.from_numpy(data.T.copy())
    if x.shape[0] == 1:
        x = x.repeat(2, 1)
    x = x[:2]
    return x if sr == SS_SAMPLE_RATE else torchaudio.functional.resample(x, sr, SS_SAMPLE_RATE)


# encoder of the stock codec: [2, N] -> [256, N // 1920]
def stock_encoder(device):
    from SCAPES.codecs import get_codec
    codec = get_codec("spectrostream", device)

    def encode(x):
        n = x.shape[1] // SS_HOP * SS_HOP
        return codec.encode(x[None, :, :n], SS_SAMPLE_RATE).z[0].cpu()

    return encode


# pieces: [(name, audio [2, N] float32)] -> the cache file `out`; the item windows never leave their piece
def build(pieces, out, encode, split):
    if out.exists():
        print(f"{out} exists, skipped", flush=True)
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    audio_path, latent_path = out.with_suffix(".audio.bin"), out.with_suffix(".latent.bin")
    streams, z_at, a_at, stream_of, channel_of = [], [], [], [], []
    offset = frames = k = 0
    T = WARMUP + OUTPUT
    with open(audio_path, "wb") as audio, open(latent_path, "wb") as latent:
        for name, x in pieces:
            n = x.shape[1] // SS_HOP
            if n < T:
                continue
            z = encode(x[:, :n * SS_HOP]).half()                             # [256, n]
            assert z.shape == (SS_LATENT_DIM, n), z.shape
            latent.write(z.T.contiguous().numpy().tobytes())                 # frame by frame: [n, 256]
            audio.write(x[:, :n * SS_HOP].half().contiguous().numpy().tobytes())    # left, then right
            starts = torch.arange(0, n - T + 1, OUTPUT)
            for c in range(2):
                streams.append({"file": str(name), "channel": c, "offset": offset, "length": n * SS_HOP})
                z_at.append(frames + starts)
                # the first target sample: the loss region of the output, moved back by the latency
                a_at.append(offset + (starts + WARMUP) * SS_HOP - SS_LATENCY)
                stream_of.append(torch.full((len(starts),), len(streams) - 1))
                channel_of.append(torch.full((len(starts),), c))
                offset += n * SS_HOP
            frames += n
            k += 1
            if k % 500 == 0:
                print(f"  {split}: {k} files", flush=True)
    data = {"kind": "spectrostream", "audio": {"file": audio_path.name, "shape": [offset]},
            "latent": {"file": latent_path.name, "shape": [frames, SS_LATENT_DIM]},
            "z_at": torch.cat(z_at), "starts": torch.cat(a_at), "stream": torch.cat(stream_of),
            "channel": torch.cat(channel_of), "streams": streams, "warmup": WARMUP, "output": OUTPUT,
            "split": split, "dataset": out.parent.name}
    tmp = out.with_name(out.name + ".tmp")
    torch.save(data, tmp)
    tmp.rename(out)
    print(f"{out}: {k} files, {len(data['starts'])} items, {offset / 2 / SS_SAMPLE_RATE / 3600:.2f} h", flush=True)


def load_all(paths):
    for p in paths:
        try:
            yield p, read_48k(p)
        except Exception as exc:
            print(f"  skipped {p}: {type(exc).__name__}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cache-root", required=True, type=Path)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--clips", type=Path)
    g.add_argument("--corpus", type=Path)
    a = p.parse_args()
    encode = stock_encoder("cuda" if torch.cuda.is_available() else "cpu")
    if a.clips:
        rows = list(csv.DictReader(open(a.clips / "manifest.csv")))
        val = [a.clips / r["file"] for r in rows if r["split"] == "val"]
        if len(val) > VAL_CLIPS:
            val = [val[int(i)] for i in np.linspace(0, len(val) - 1, VAL_CLIPS)]
        root = a.cache_root / a.clips.name
        build(load_all(val), root / "val_dataset.pt", encode, "val")
        build(load_all([a.clips / r["file"] for r in rows if r["split"] == "train"]), root / "train_dataset.pt", encode,
              "train")
    else:
        root = a.cache_root / a.corpus.name
        files = sorted(q for q in a.corpus.rglob("*") if q.suffix.lower() in (".wav", ".flac", ".mp3", ".ogg"))
        for split in ("val", "train"):
            def region(split=split):
                for q, x in load_all(files):
                    lo, hi = split_regions(x.shape[1])[split]
                    yield q, x[:, lo:hi]
            build(region(), root / f"{split}_dataset.pt", encode, split)


if __name__ == "__main__":
    main()
