"""Latent cache: audio files -> 44.1 kHz streams -> one music2latent latent per channel-atom, one file per split."""
import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio

from ..geometry import AtomSpec, LATENT_DIM, SAMPLE_RATE
from .splits import atom_starts, split_files, split_regions

AUDIO_EXTENSIONS = (".wav", ".mp3", ".flac", ".ogg")
CODEC_NAME = "music2latent"
ENCODE_CHUNK = 256      # atoms per group of segments held in memory


# audio files under data_dir (recursive), as relative posix names in sorted order
def find_audio(data_dir) -> list:
    root = Path(data_dir)
    names = [p.relative_to(root).as_posix() for p in root.rglob("*")
             if p.is_file() and p.suffix.lower() in AUDIO_EXTENSIONS]
    return sorted(names)


# one audio file as float32 [channels, N] at 44100 Hz; the whole file is resampled before any cut
def read_audio(path) -> torch.Tensor:
    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    x = torch.from_numpy(data.T.copy())
    if sr != SAMPLE_RATE:
        x = torchaudio.functional.resample(x, sr, SAMPLE_RATE)
    return x


# the file names one split uses: whole files (split_by files) or every file (split_by time), without the excluded basenames
def split_names(data_dir, split, split_by, exclude=(), limit_files=None) -> list:
    names = find_audio(data_dir)
    if split_by == "files":
        names = split_files(names, exclude=exclude)[split]
    elif split_by == "time":
        names = [n for n in names if Path(n).name not in set(exclude)]
    else:
        raise ValueError(f"split_by must be files or time, not {split_by!r}")
    if limit_files:
        names = names[:limit_files]
    return names


# encode_fn(x [B, 2, C]) -> z [B, 128, A]. Consecutive segments are the two channels of one item; an odd last one is
# duplicated. The channels are encoded independently, so the packing does not change a latent.
def encode_atoms(encode_fn, segments, batch=64) -> torch.Tensor:
    n = segments.shape[0]
    pairs = (n + 1) // 2
    out = []
    for p0 in range(0, pairs, batch):
        p1 = min(pairs, p0 + batch)
        idx = torch.arange(2 * p0, 2 * p1).clamp(max=n - 1)     # the last index repeats when n is odd
        x = segments[idx].reshape(p1 - p0, 2, -1)
        with torch.no_grad():
            z = encode_fn(x)
        out.append(z.reshape(2 * (p1 - p0), LATENT_DIM, -1))
    return torch.cat(out)[:n]


# encode_fn of the SCAPES music2latent wrapper (the codec of the stock decoder), on device
def codec_encode_fn(device):
    from SCAPES.codecs import get_codec
    codec = get_codec(CODEC_NAME, device)

    def encode_fn(x):
        return codec.encode(x, SAMPLE_RATE).z

    return encode_fn


# latents of the atoms of one file: x [ch, N] float32, starts in samples -> float16 [ch, len(starts), 64, A]
def encode_file_atoms(x, starts, spec, encode_fn) -> torch.Tensor:
    C, A, ch = spec.atom_samples, spec.atom_latents, x.shape[0]
    out = torch.zeros(ch, len(starts), LATENT_DIM, A, dtype=torch.float16)
    for k0 in range(0, len(starts), ENCODE_CHUNK):
        ks = range(k0, min(k0 + ENCODE_CHUNK, len(starts)))
        # segments in the order (atom, channel), so the two channels of one atom are consecutive
        segs = torch.stack([x[c, starts[k]:starts[k] + C] for k in ks for c in range(ch)])
        z = encode_atoms(encode_fn, segs, batch=32).cpu()
        z = z.reshape(len(ks), ch, LATENT_DIM, A).permute(1, 0, 2, 3)
        out[:, k0:k0 + len(ks)] = z.half()
    return out


# cache of one split and mode: <cache_root>/<dataset>/<split>_<mode>.pt; an existing file is kept
def build_cache(data_dir, dataset, split, mode, cache_root, split_by, encode_fn=None, spec=AtomSpec(),
                limit_files=None, exclude=()) -> Path:
    out = Path(cache_root) / dataset / f"{split}_{mode}.pt"
    if out.exists():
        return out
    names = split_names(data_dir, split, split_by, exclude, limit_files)
    if encode_fn is None:
        encode_fn = codec_encode_fn("cuda" if torch.cuda.is_available() else "cpu")
    A = spec.atom_latents
    streams, audio_parts, latent_parts, start_parts, stream_parts = [], [], [], [], []
    offset = 0
    for name in names:
        x = read_audio(Path(data_dir) / name)
        ch, N = x.shape
        # the used region of the file: the whole file for FSDE, the split's share of it for time splits
        lo, hi = (0, N) if split_by == "files" else split_regions(N)[split]
        rel = [int(s) for s in atom_starts(lo, hi, spec, mode, seed=0)]
        first = len(streams)
        for c in range(ch):
            streams.append({"file": name, "channel": c, "offset": offset, "length": hi - lo})
            audio_parts.append(x[c, lo:hi].half())
            offset += hi - lo
        latent_parts.append(encode_file_atoms(x, rel, spec, encode_fn).reshape(-1, LATENT_DIM, A))
        for c in range(ch):
            # absolute index into the cache audio: the stream offset plus the position inside the used region
            start_parts.append(torch.tensor([streams[first + c]["offset"] + s - lo for s in rel], dtype=torch.int64))
            stream_parts.append(torch.full((len(rel),), first + c, dtype=torch.int64))
        print(f"  {name}: {ch} channel(s), {len(rel)} atoms per channel", flush=True)
    audio = torch.cat(audio_parts) if audio_parts else torch.zeros(0, dtype=torch.float16)
    latent = torch.cat(latent_parts) if latent_parts else torch.zeros(0, LATENT_DIM, A, dtype=torch.float16)
    starts = torch.cat(start_parts) if start_parts else torch.zeros(0, dtype=torch.int64)
    stream = torch.cat(stream_parts) if stream_parts else torch.zeros(0, dtype=torch.int64)
    data = {"audio": audio, "starts": starts, "stream": stream, "latent": latent, "streams": streams,
            "spec": {"new_latents": spec.new_latents}, "dataset": dataset, "split": split, "mode": mode,
            "codec_weights": CODEC_NAME}
    # written under a temporary name, then renamed, so that an interrupted build leaves no half file
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    torch.save(data, tmp)
    tmp.rename(out)
    return out


# one cache file: audio and latents on device; items are the channel-atoms, ordered by stream, then start
class AtomCache:
    def __init__(self, path, device="cpu"):
        self.device = torch.device(device)
        # a cache that stays on the host is memory mapped: only what is read takes memory
        d = torch.load(path, map_location="cpu", weights_only=True, mmap=self.device.type == "cpu")
        self.spec = AtomSpec(**d["spec"])
        self.streams = d["streams"]
        # a large cache keeps its audio and latents in raw float16 files beside it (data/mini_cache.py): map them
        for key in ("audio", "latent"):
            if isinstance(d[key], dict):
                shape = d[key]["shape"]
                # read-only shared mapping: a private writable one this large is refused (it counts against the
                # memory the system promises); a stray write crashes instead of changing the file
                with warnings.catch_warnings():
                    warnings.filterwarnings("ignore", message=".*not writable.*")
                    d[key] = torch.from_numpy(np.memmap(Path(path).parent / d[key]["file"], dtype=np.float16,
                                                        mode="r", shape=tuple(shape)))
        self.audio = d["audio"].to(self.device)
        self.latent = d["latent"].to(self.device)
        self.stream = d["stream"].to(self.device)
        self.starts = d["starts"].to(self.device)
        # index of the first item of each stream, so channels_of can find the other channels of an atom
        counts = torch.bincount(d["stream"], minlength=len(self.streams)).tolist()
        # where the stream of each stream index ends in the audio
        self.ends = torch.tensor([s.get("offset", 0) + s.get("length", 0) for s in self.streams],
                                 dtype=torch.int64, device=self.device)
        self.first = [0]
        for n in counts[:-1]:
            self.first.append(self.first[-1] + n)

    def __len__(self) -> int:
        return self.latent.shape[0]

    # latents [B, 64, A] float32 and the audible target [B, M] float32 of the items
    def batch(self, items):
        items = torch.as_tensor(items, dtype=torch.long, device=self.device)
        C, M = self.spec.atom_samples, self.spec.audible_samples
        z = self.latent[items].float()
        idx = self.starts[items][:, None] + (C - M) + torch.arange(M, device=self.device)[None]
        y = self.audio[idx].float()
        return z, y

    # the items of the same file and the same start, one per channel, in channel order
    def channels_of(self, item: int) -> list:
        s = int(self.stream[item])
        k = int(item) - self.first[s]
        name = self.streams[s]["file"]
        return [self.first[t] + k for t, info in enumerate(self.streams) if info["file"] == name]

    # file name (relative path) of an item
    def file_of(self, item: int) -> str:
        return self.streams[int(self.stream[item])]["file"]


# the cache of a file, whichever codec it holds
def open_cache(path, device="cpu"):
    d = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if d.get("kind") == "spectrostream":
        from .ss_atoms import SSCache
        return SSCache(path, d, device)
    return AtomCache(path, device)


# names of the audio files found in these folders, as basenames (for the excluded list)
def basenames_in(folders) -> list:
    names = set()
    for folder in folders:
        names.update(Path(n).name for n in find_audio(folder))
    return sorted(names)


# writes the file lists of every split of a dataset to <cache_root>/splits.json (kept for the other datasets)
def record_splits(cache_root, data_dir, dataset, split_by, exclude, splits):
    path = Path(cache_root) / "splits.json"
    record = json.loads(path.read_text()) if path.exists() else {}
    names = find_audio(data_dir)
    if split_by == "files":
        lists = split_files(names, exclude=exclude)
    else:
        lists = {s: [n for n in names if Path(n).name not in set(exclude)] for s in splits}
    # keep the splits written by earlier calls for the same dataset (dataset, dense and random runs)
    entry = record.get(dataset, {"split_by": split_by, "excluded": sorted(exclude), "splits": {}})
    entry["split_by"], entry["excluded"] = split_by, sorted(exclude)
    entry["splits"].update({k: lists[k] for k in splits})
    record[dataset] = entry
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=1))


# prints items, streams and the latent mean and std of a cache file (to check the stop rules)
def report_cache(path):
    d = torch.load(path, map_location="cpu", weights_only=True)
    lat = d["latent"].float()
    finite = bool(torch.isfinite(lat).all())
    print(f"{Path(path).name}: items {len(d['starts'])}, streams {len(d['streams'])}, "
          f"latent mean {lat.mean():.4f} std {lat.std():.4f}, finite {finite}", flush=True)


def main():
    p = argparse.ArgumentParser(description="Build the latent caches of the surrogate.")
    p.add_argument("--data-dir", required=True)
    p.add_argument("--dataset", required=True)
    p.add_argument("--split-by", choices=["files", "time"], required=True)
    p.add_argument("--splits", nargs="+", required=True)
    p.add_argument("--mode", choices=["dataset", "dense", "random"], default="dataset")
    p.add_argument("--cache-root", required=True)
    p.add_argument("--limit-files", type=int, default=None)
    p.add_argument("--exclude-names-in", nargs="+", default=[])
    p.add_argument("--new-latents", type=int, default=AtomSpec().new_latents)
    args = p.parse_args()
    exclude = basenames_in(args.exclude_names_in)
    if exclude:
        print(f"excluded {len(exclude)} basenames: {', '.join(exclude)}", flush=True)
    encode_fn = codec_encode_fn("cuda" if torch.cuda.is_available() else "cpu")
    for split in args.splits:
        out = Path(args.cache_root) / args.dataset / f"{split}_{args.mode}.pt"
        if out.exists():
            print(f"{out} exists, skipped", flush=True)
            continue
        print(f"building {out}", flush=True)
        build_cache(args.data_dir, args.dataset, split, args.mode, args.cache_root, args.split_by,
                    encode_fn=encode_fn, spec=AtomSpec(new_latents=args.new_latents), limit_files=args.limit_files,
                    exclude=exclude)
        report_cache(out)
    record_splits(args.cache_root, args.data_dir, args.dataset, args.split_by, exclude, args.splits)
    if torch.cuda.is_available():
        print(f"peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.2f} GB", flush=True)


if __name__ == "__main__":
    main()
