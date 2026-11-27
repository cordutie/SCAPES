"""Teacher targets: the stock music2latent decoder's audio for the atoms of a cache (arm T, and the eval reference)."""
import argparse
from pathlib import Path

import torch

from ..data.cache import AtomCache
from ..data.splits import subset_items


# the audible part of the stock decode of each item: rows of its own channel of the stereo atom (a mono atom uses row 0),
# not clamped. decode_fn(z [B, 128, A], seed) -> [B, 2, C]. Returns float16 [len(items), M].
def teacher_targets(decode_fn, cache: AtomCache, items, seed=0, batch=8) -> torch.Tensor:
    items = [int(i) for i in items]
    M = cache.spec.audible_samples
    out = []
    for k in range(0, len(items), batch):
        chunk = items[k:k + batch]
        zs, rows = [], []
        for item in chunk:
            chs = cache.channels_of(item)
            if len(chs) > 1:
                pair = (chs[0], chs[1])
                rows.append(chs.index(item))
            else:
                pair = (chs[0], chs[0])
                rows.append(0)
            zs.append(torch.cat([cache.latent[pair[0]].float(), cache.latent[pair[1]].float()]))
        audio = decode_fn(torch.stack(zs), seed)
        out += [audio[b, row, -M:] for b, row in enumerate(rows)]
    return torch.stack(out).half().cpu() if out else torch.zeros(0, M, dtype=torch.float16)


# writes "<cache stem>_teacher<seed><tag>.pt" next to the cache: {"item", "audio", "seed"}
def save_teacher(cache_path, items, audio, seed, tag="") -> Path:
    cache_path = Path(cache_path)
    out = cache_path.with_name(f"{cache_path.stem}_teacher{seed}{tag}.pt")
    torch.save({"item": torch.as_tensor(items, dtype=torch.long), "audio": audio, "seed": seed}, out)
    return out


def main():
    p = argparse.ArgumentParser(description="Teacher targets of a cache split with the stock decoder.")
    p.add_argument("--cache-root", required=True)
    p.add_argument("--dataset", required=True)
    p.add_argument("--split", required=True)
    p.add_argument("--mode", default="dataset")
    p.add_argument("--subset", type=int, default=None)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    cache_path = Path(args.cache_root) / args.dataset / f"{args.split}_{args.mode}.pt"
    out = cache_path.with_name(f"{cache_path.stem}_teacher{args.seed}.pt")
    if out.exists():
        print(f"{out} exists, skipped", flush=True)
        return
    from SCAPES.codecs import get_codec
    device = "cuda" if torch.cuda.is_available() else "cpu"
    codec = get_codec("music2latent", device)
    cache = AtomCache(cache_path, device=device)
    items = torch.as_tensor(subset_items(len(cache), args.subset, 0))
    audio = teacher_targets(lambda z, seed: codec.decode(z, None, seed), cache, items.tolist(), seed=args.seed)
    print(f"wrote {save_teacher(cache_path, items, audio, args.seed)} ({len(items)} items)", flush=True)


if __name__ == "__main__":
    main()
