"""Join profile: the level of a rendered signal against the reference in each part of the hop (the 5 Hz join ripple)."""
import numpy as np
import torch


# rendered, reference [ch, N]: bin b holds the samples t with (t % hop) * bins // hop == b; the level of a bin is
# 10 log10 of the power ratio over the bin. Returns (level_db [bins], ripple_db = max - min of the levels).
def join_profile(rendered, reference, hop, bins=16):
    r = torch.as_tensor(rendered, dtype=torch.float64)
    ref = torch.as_tensor(reference, dtype=torch.float64)
    N = r.shape[-1]
    index = (torch.arange(N) % hop) * bins // hop
    num = torch.zeros(bins, dtype=torch.float64).index_add_(0, index, r.pow(2).sum(0))
    den = torch.zeros(bins, dtype=torch.float64).index_add_(0, index, ref.pow(2).sum(0))
    level = 10 * torch.log10(num / den)
    return level.numpy(), float(level.max() - level.min())


def _mean_profile(profiles):
    levels = np.mean([p[0] for p in profiles], axis=0)
    return levels, float(levels.max() - levels.min())


# per window (linear, equal_power) and stock: the join profile of the renders of the first atoms of each stream of the
# validation cache against the real audio; the chosen window is the one with the smaller ripple. Writes joins.json.
def run_joins(cache_root, dataset, model, out, device="cuda"):
    from pathlib import Path
    import json
    from ..data.cache import AtomCache
    from ..geometry import AtomSpec
    from .evaluate import StockDecoder, decode_items, eval_items, load_decoder, stream_renders
    from .evaluate import WINDOWS
    cache = AtomCache(Path(cache_root) / dataset / "val_dataset.pt", device="cpu")
    items = eval_items(cache, dataset, 32)
    spec = AtomSpec()
    streams = cache.stream.cpu().numpy()[items]
    result = {"dataset": dataset, "model": str(model), "hop": spec.hop_samples, "bins": 16, "windows": {}}
    for window in WINDOWS:
        dec = load_decoder(model, device, window)
        full, _ = decode_items(dec, cache, items)
        profiles = []
        for s in np.unique(streams):
            idx = np.where(streams == s)[0]
            render = stream_renders(full[idx], cache, items[idx], spec)[0][1][None]
            start = int(cache.starts[int(items[idx[0]])])
            ref = cache.audio[start:start + render.shape[1]].float().numpy()[None]
            profiles.append(join_profile(render, ref, spec.hop_samples))
        levels, ripple = _mean_profile(profiles)
        result["windows"][window] = {"level_db": levels.tolist(), "ripple_db": ripple}
    stock = StockDecoder(device)
    full, _ = decode_items(stock, cache, items)
    profiles = []
    for s in np.unique(streams):
        idx = np.where(streams == s)[0]
        render = stream_renders(full[idx], cache, items[idx], spec)[0][1][None]
        start = int(cache.starts[int(items[idx[0]])])
        ref = cache.audio[start:start + render.shape[1]].float().numpy()[None]
        profiles.append(join_profile(render, ref, spec.hop_samples))
    levels, ripple = _mean_profile(profiles)
    result["stock"] = {"level_db": levels.tolist(), "ripple_db": ripple}
    result["chosen"] = min(WINDOWS, key=lambda w: result["windows"][w]["ripple_db"])
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "joins.json").write_text(json.dumps(result, indent=1))
    return result


def main():
    import argparse
    import torch
    p = argparse.ArgumentParser(description="Join ripple of a decoder on the validation cache.")
    p.add_argument("--cache-root", required=True)
    p.add_argument("--dataset", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--split", default="val")
    p.add_argument("--out", required=True)
    args = p.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    r = run_joins(args.cache_root, args.dataset, args.model, args.out, device)
    print({k: round(v["ripple_db"], 3) for k, v in r["windows"].items()}, "stock", round(r["stock"]["ripple_db"], 3),
          "chosen", r["chosen"], flush=True)


if __name__ == "__main__":
    main()
