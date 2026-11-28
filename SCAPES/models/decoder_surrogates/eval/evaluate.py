"""Evaluation of decoders on one cache split: distances to the real audio and to the stock decoder (seed 0), the floor
(stock seed 1 against seed 0), the unrelated-atom ceiling, KAD of the renders (CLAP 2023), all with bootstrap
intervals over files. Writes metrics.json and table.md."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ..codec import SurrogateCodec
from ..data.cache import AtomCache
from ..data.teacher import save_teacher, teacher_targets
from ..export import is_surrogate_file
from ..geometry import AtomSpec, SAMPLE_RATE
from ..m2l_surrogate import build_model
from ..window import compensation
from .kad import mmd2
from .metrics import active_mask, block_bootstrap, log_mel_distance, mr_stft_distance, si_sdr

WINDOWS = ("linear", "equal_power")
FSDE = "FSDE"
KAD_WINDOW, KAD_HOP = 2 * SAMPLE_RATE, SAMPLE_RATE      # CLAP: 2 s windows, hop 1 s
KAD_CAP, KAD_BOOT = 1000, 200                            # windows per set (seeded subset), file bootstrap samples


class CheckpointDecoder:
    # a training checkpoint decoded like a decoder.pt (for evaluation before export); same maths as SurrogateCodec
    def __init__(self, path, device, window="linear"):
        ck = torch.load(path, map_location="cpu", weights_only=True)
        cfg = ck["config"]["model"] if "model" in ck["config"] else ck["config"]
        self.model = build_model(cfg).to(device)
        self.model.load_state_dict(ck["model"])
        self.model.eval()
        self.spec, self.device = self.model.spec, device
        self.window = compensation(self.spec, window).to(device)

    def decode(self, z, scale=None, seed=0):
        C, M = self.spec.atom_samples, self.spec.audible_samples
        with torch.inference_mode():
            y = torch.zeros(z.shape[0], 2, C, device=self.device)
            y[..., C - M:] = self.window * self.model.decode_stereo(z.to(self.device).float()).clamp(-1, 1)
        return y


class StockDecoder:
    # the music2latent wrapper of SCAPES, decode(z, None, seed)
    def __init__(self, device):
        from SCAPES.codecs import get_codec
        self.codec = get_codec("music2latent", device)
        self.spec = AtomSpec()

    def decode(self, z, scale=None, seed=0):
        return self.codec.decode(z, None, seed)


# the decoder of a path: a decoder.pt (SurrogateCodec) or a training checkpoint; window sets the join window
def load_decoder(path, device, window="linear"):
    if is_surrogate_file(path):
        dec = SurrogateCodec(path, device=device)
        dec.window = compensation(dec.spec, window).to(device)
        return dec
    return CheckpointDecoder(path, device, window)


# the items of an evaluation: all of them, or (FSDE) the first max_per_stream atoms of each stream
def eval_items(cache, dataset, max_per_stream=32):
    if dataset != FSDE:
        return np.arange(len(cache))
    items = []
    counts = np.bincount(cache.stream.cpu().numpy(), minlength=len(cache.streams))
    for s in range(len(cache.streams)):
        items += [cache.first[s] + j for j in range(min(max_per_stream, int(counts[s])))]
    return np.asarray(items, dtype=np.int64)


# the stereo latents of the items and the row of each item (a mono atom is on both rows; row 0 is used)
def rows_and_pairs(cache, items):
    pairs, rows = [], []
    for item in items:
        chs = cache.channels_of(int(item))
        if len(chs) > 1:
            pairs.append((chs[0], chs[1]))
            rows.append(chs.index(int(item)))
        else:
            pairs.append((chs[0], chs[0]))
            rows.append(0)
    return pairs, rows


# full atoms [N, C] (the item's own row of the stereo decode) and their audible parts [N, M]
@torch.no_grad()
def decode_items(decoder, cache, items, batch=32):
    pairs, rows = rows_and_pairs(cache, items)
    full = []
    for k in range(0, len(items), batch):
        z = torch.stack([torch.cat([cache.latent[a].float(), cache.latent[b].float()]) for a, b in pairs[k:k + batch]])
        y = decoder.decode(z, None, 0).float().cpu()
        full += [y[b, row] for b, row in enumerate(rows[k:k + batch])]
    full = torch.stack(full)
    return full, full[:, -cache.spec.audible_samples:]


# the stock teacher audio of the items for a seed, stored next to the cache (tag _eval for the evaluation)
def stock_targets(cache, cache_path, items, seed, device):
    cache_path = Path(cache_path)
    out = cache_path.with_name(f"{cache_path.stem}_teacher{seed}_eval.pt")
    if out.exists():
        d = torch.load(out, weights_only=True)
        if torch.equal(d["item"], torch.as_tensor(items, dtype=torch.long)):
            return d["audio"].float()
    stock = StockDecoder(device)
    audio = teacher_targets(lambda z, s: stock.decode(z, None, s), cache, items, seed=seed)
    save_teacher(cache_path, items, audio, seed, tag="_eval")
    return audio.float()


# per item distances [N] of pred against ref: multi-resolution STFT, log mel, SI-SDR
def item_distances(pred, ref):
    return {"d_mrstft": mr_stft_distance(pred, ref).numpy(), "d_logmel": log_mel_distance(pred, ref).numpy(),
            "si_sdr": si_sdr(pred, ref).numpy()}


# bootstrap over files of the active items: {"mean", "lo", "hi"}
def summarise(values, blocks, active):
    v, b = np.asarray(values)[active], np.asarray(blocks)[active]
    return block_bootstrap(v, b) if len(v) else {"mean": float("nan"), "lo": float("nan"), "hi": float("nan")}


# the renders of each stream of the items: consecutive atoms overlap-added with the SCAPES renderer; [(file, [N])]
def stream_renders(full, cache, items, spec):
    from SCAPES.inference.render import ola_render
    streams = cache.stream.cpu().numpy()[np.asarray(items)]
    out = []
    for s in np.unique(streams):
        idx = np.where(streams == s)[0]
        render = ola_render([full[i][None] for i in idx], spec)[0].numpy()
        out.append((cache.file_of(int(cache.first[s])), render))
    return out


# CLAP embeddings of the 2 s windows (hop 1 s) of the renders, per file: {file: [n, d]}
def clap_by_file(renders, clap):
    out = {}
    for file, render in renders:
        x = torch.as_tensor(np.asarray(render), dtype=torch.float32)
        starts = list(range(0, max(len(x) - KAD_WINDOW, 0) + 1, KAD_HOP))
        if not starts:
            continue
        win = torch.stack([x[s:s + KAD_WINDOW] for s in starts])[:, None, :]
        emb = clap.compute_embedding(win, og_sr=SAMPLE_RATE, random_extension=False)
        out.setdefault(file, []).append(torch.as_tensor(emb).detach().cpu().double().numpy())
    return {k: np.concatenate(v) for k, v in out.items()}


# the floor: windows of 2 s at hop 2 s, alternated within each file (even ones to A, odd ones to B) -> (A, B)
def clap_alternating(renders, clap):
    a, b = {}, {}
    for file, render in renders:
        x = torch.as_tensor(np.asarray(render), dtype=torch.float32)
        starts = list(range(0, max(len(x) - KAD_WINDOW, 0) + 1, 2 * KAD_HOP))
        if not starts:
            continue
        win = torch.stack([x[s:s + KAD_WINDOW] for s in starts])[:, None, :]
        emb = torch.as_tensor(clap.compute_embedding(win, og_sr=SAMPLE_RATE, random_extension=False)).detach().cpu()
        emb = emb.double().numpy()
        a.setdefault(file, []).append(emb[0::2])
        b.setdefault(file, []).append(emb[1::2])
    return ({k: np.concatenate(v) for k, v in a.items() if v}, {k: np.concatenate(v) for k, v in b.items() if v})


# the KAD of two sets of embeddings, each capped to KAD_CAP windows (seeded subset)
def kad_of(a, b, seed=0):
    rng = np.random.default_rng(seed)
    a = a[rng.choice(len(a), size=min(KAD_CAP, len(a)), replace=False)]
    b = b[rng.choice(len(b), size=min(KAD_CAP, len(b)), replace=False)]
    return 1000 * mmd2(a, b)


# KAD with a bootstrap over files (the same resampled files for both sets, so differences are paired)
def kad_interval(ref_by_file, gen_by_file, n_boot=KAD_BOOT, seed=0):
    files = sorted(set(ref_by_file) & set(gen_by_file))
    rng = np.random.default_rng(seed)
    point = kad_of(np.concatenate([ref_by_file[f] for f in files]), np.concatenate([gen_by_file[f] for f in files]))
    boots = []
    for _ in range(n_boot):
        pick = [files[i] for i in rng.integers(0, len(files), len(files))]
        a = np.concatenate([ref_by_file[f] for f in pick])
        b = np.concatenate([gen_by_file[f] for f in pick])
        boots.append(kad_of(a, b, seed=0))
    return {"mean": float(point), "lo": float(np.percentile(boots, 2.5)), "hi": float(np.percentile(boots, 97.5))}


# the level-matched noise for the ceiling: white noise with the RMS of each render
def noise_like(renders, seed=0):
    rng = np.random.default_rng(seed)
    return [rng.standard_normal(len(r)) * np.sqrt(np.mean(r ** 2) + 1e-12) for r in renders]


# the difference of KAD (model minus stock seed 0) to real, with the same resampled files for the three sets
def kad_diff(ref_by_file, gen_by_file, stock_by_file, n_boot=KAD_BOOT, seed=0):
    files = sorted(set(ref_by_file) & set(gen_by_file) & set(stock_by_file))
    rng = np.random.default_rng(seed)
    def value(pick, other):
        a = np.concatenate([ref_by_file[f] for f in pick])
        b = np.concatenate([other[f] for f in pick])
        return kad_of(a, b)
    point = value(files, gen_by_file) - value(files, stock_by_file)
    boots = []
    for _ in range(n_boot):
        pick = [files[i] for i in rng.integers(0, len(files), len(files))]
        boots.append(value(pick, gen_by_file) - value(pick, stock_by_file))
    return {"mean": float(point), "lo": float(np.percentile(boots, 2.5)), "hi": float(np.percentile(boots, 97.5))}


# evaluates the models of one split: writes metrics.json and table.md in out
def evaluate(cache_root, dataset, split, models, out, window="linear", max_per_stream=32, no_kad=False,
             device="cuda" if torch.cuda.is_available() else "cpu"):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    cache_path = Path(cache_root) / dataset / f"{split}_dataset.pt"
    cache = AtomCache(cache_path, device="cpu")
    items = eval_items(cache, dataset, max_per_stream)
    files = [cache.file_of(int(i)) for i in items]
    _, real = cache.batch(torch.as_tensor(items))
    real = real.float()
    active = active_mask(real).numpy()
    blocks = np.asarray(files)
    stock0 = stock_targets(cache, cache_path, items, 0, device)
    stock1 = stock_targets(cache, cache_path, items, 1, device)
    d_stock = item_distances(stock0, real)
    result = {"dataset": dataset, "split": split, "window": window, "items": int(len(items)), "active": int(active.sum()),
              "excluded_silent": int((~active).sum()), "systems": {}}
    result["stock"] = {k: summarise(v, blocks, active) for k, v in d_stock.items()}
    floor = item_distances(stock1, stock0)
    result["floor"] = {k: summarise(v, blocks, active) for k, v in floor.items()}
    rolled = torch.roll(real, len(real) // 2, dims=0)
    ceiling = item_distances(rolled, real)
    result["ceiling"] = {k: summarise(v, blocks, active) for k, v in ceiling.items()}

    renders_by_system = {}
    for name, path in models.items():
        dec = load_decoder(path, device, window)
        full, audible = decode_items(dec, cache, items)
        d = item_distances(audible, real)
        d_vs = item_distances(audible, stock0)
        paired = {k: np.asarray(d[k]) - np.asarray(d_stock[k]) for k in d}
        result["systems"][name] = {
            "vs_real": {k: summarise(v, blocks, active) for k, v in d.items()},
            "vs_stock0": {k: summarise(v, blocks, active) for k, v in d_vs.items()},
            "minus_stock_vs_real": {k: summarise(v, blocks, active) for k, v in paired.items()},
        }
        renders_by_system[name] = (full, dec.spec)
    if not no_kad:
        from SCAPES.auxiliar.clap_wrapper import CLAPWrapper
        clap = CLAPWrapper(version="2023", use_cuda=device == "cuda")
        atom = AtomSpec()
        real_full = torch.stack([cache.audio[int(cache.starts[i]):int(cache.starts[i]) + atom.atom_samples].float()
                                 for i in items])
        real_renders = stream_renders(real_full, cache, items, atom)
        stock_renders = stream_renders(decode_items(StockDecoder(device), cache, items)[0], cache, items, atom)
        sets = {"real": clap_by_file(real_renders, clap),
                "noise": clap_by_file([(f, n) for (f, _), n in zip(real_renders, noise_like(
                    [r for _, r in real_renders]))], clap),
                "stock0": clap_by_file(stock_renders, clap)}
        for name, (full, spec) in renders_by_system.items():
            sets[name] = clap_by_file(stream_renders(full, cache, items, spec), clap)
        even, odd = clap_alternating(real_renders, clap)
        result["kad"] = {"stock0_vs_real": kad_interval(sets["real"], sets["stock0"]), "noise_vs_real": kad_interval(
            sets["real"], sets["noise"]), "floor_even_vs_odd": kad_interval(even, odd)}
        for name in models:
            result["kad"][name] = {"vs_real": kad_interval(sets["real"], sets[name]),
                                   "minus_stock_vs_real": kad_diff(sets["real"], sets[name], sets["stock0"])}
    (out / "metrics.json").write_text(json.dumps(result, indent=1))
    write_table(out / "table.md", result)
    return result


# one line per system: distance to real and to stock with their intervals
def write_table(path, result):
    lines = [f"# {result['dataset']} {result['split']} (window {result['window']}, items {result['items']}, "
             f"active {result['active']}, silent excluded {result['excluded_silent']})", "",
             "| system | d_mrstft vs real | d_logmel vs real | si_sdr vs real | d_mrstft vs stock0 |", "|---|---|---|---|---|"]

    def cell(s):
        return f"{s['mean']:.3f} [{s['lo']:.3f}, {s['hi']:.3f}]"
    lines.append(f"| stock seed 1 (floor) | {cell(result['floor']['d_mrstft'])} | {cell(result['floor']['d_logmel'])} | "
                 f"{cell(result['floor']['si_sdr'])} | |")
    lines.append(f"| unrelated atom (ceiling) | {cell(result['ceiling']['d_mrstft'])} | {cell(result['ceiling']['d_logmel'])} | "
                 f"{cell(result['ceiling']['si_sdr'])} | |")
    lines.append(f"| stock seed 0 | {cell(result['stock']['d_mrstft'])} | {cell(result['stock']['d_logmel'])} | "
                 f"{cell(result['stock']['si_sdr'])} | 0 |")
    for name, r in result["systems"].items():
        lines.append(f"| {name} | {cell(r['vs_real']['d_mrstft'])} | {cell(r['vs_real']['d_logmel'])} | "
                     f"{cell(r['vs_real']['si_sdr'])} | {cell(r['vs_stock0']['d_mrstft'])} |")
    path.write_text("\n".join(lines) + "\n")


def main():
    p = argparse.ArgumentParser(description="Evaluate decoders on one split.")
    p.add_argument("--cache-root", required=True)
    p.add_argument("--dataset", required=True)
    p.add_argument("--split", choices=["val", "test", "reserve"], required=True)
    p.add_argument("--models", nargs="+", required=True, help="name=path (decoder.pt or checkpoint)")
    p.add_argument("--out", required=True)
    p.add_argument("--window", choices=WINDOWS, default="linear")
    p.add_argument("--max-atoms-per-stream", type=int, default=32)
    p.add_argument("--no-kad", action="store_true")
    args = p.parse_args()
    models = dict(m.split("=", 1) for m in args.models)
    evaluate(args.cache_root, args.dataset, args.split, models, args.out, window=args.window,
             max_per_stream=args.max_atoms_per_stream, no_kad=args.no_kad)


if __name__ == "__main__":
    main()
