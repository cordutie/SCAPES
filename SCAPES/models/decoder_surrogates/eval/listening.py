"""Listening sets: 1 to 5 from test files (about 6 s: surrogate, stock, real), 6 to 10 from flow sequences of seed 0
(surrogate, stock). Each set is a folder with A.wav, B.wav, C.wav in a seeded random order; key.json (one folder up)
says which is which. No loudness change."""
import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from ..data.cache import AtomCache
from ..geometry import AtomSpec, SAMPLE_RATE
from .evaluate import StockDecoder, decode_items, load_decoder

SECONDS = 6
N_TEST, N_FLOW = 5, 5
LETTERS = ("A", "B", "C")


# the render of consecutive full atoms [2, C] (ola with the SCAPES renderer), [2, N]. ola_render takes each atom as
# [channels, C]: the atoms must be 2-D, or it allocates channels x N samples and runs out of memory
def render(full, spec):
    from SCAPES.inference.render import ola_render
    atoms = [f.reshape(2, -1) if f.dim() == 2 else f[None].expand(2, -1) for f in full]
    return ola_render(atoms, spec).cpu().numpy()


# writes one set: the systems' renders as A/B/C in a seeded order; returns {letter: system}
def write_set(folder, systems, rng):
    folder.mkdir(parents=True, exist_ok=True)
    order = rng.permutation(len(systems))
    key = {}
    for letter, idx in zip(LETTERS, order):
        name, audio = systems[idx]
        sf.write(str(folder / f"{letter}.wav"), audio.T.astype(np.float32), SAMPLE_RATE, subtype="FLOAT")
        key[letter] = name
    return key


# the test sets: one stream per set, its first atoms, real audio of the same length
def test_sets(models, cache_root, out, seed, device):
    spec = AtomSpec()
    n_atoms = int(np.ceil((SECONDS * SAMPLE_RATE - spec.atom_samples) / spec.hop_samples)) + 1
    keys = {}
    rng = np.random.default_rng(seed)
    names = list(models)
    for k in range(N_TEST):
        dataset = names[k % len(names)]
        cache = AtomCache(Path(cache_root) / dataset / "test_dataset.pt", device="cpu")
        stream = k // len(names)
        first = cache.first[stream]
        items = np.arange(first, first + n_atoms)
        starts = cache.starts[items].numpy()
        length = (n_atoms - 1) * spec.hop_samples + spec.atom_samples
        seg = cache.audio[int(starts[0]):int(starts[0]) + length].float().numpy()
        real = np.repeat(seg[None], 2, axis=0)                      # the stream is one channel: on both channels
        systems = [("real", real)]
        for label, path in (("surrogate", models[dataset]), ("stock", None)):
            dec = load_decoder(path, device) if path else StockDecoder(device)
            full, _ = decode_items(dec, cache, items)
            systems.append((label, render(full, spec)[:, :length]))
        keys[f"set_{k + 1}"] = write_set(Path(out) / f"set_{k + 1}", systems, rng)
    return keys


# the flow sets: sequence k of the flow file, decoded by the surrogate and by the stock decoder
def flow_sets(flow_files, flow_models, out, seed, device):
    spec = AtomSpec()
    keys = {}
    rng = np.random.default_rng(seed + 1)
    for k in range(N_FLOW):
        name, path = flow_files[k % len(flow_files)]
        latent = torch.load(path, weights_only=True)["latent"][k // len(flow_files)].float()    # [50, 128, 8]
        decoders = {"surrogate": load_decoder(flow_models[name], device), "stock": StockDecoder(device)}
        systems = []
        for label, dec in decoders.items():
            z = latent.to(device)
            full = torch.stack([dec.decode(z[t:t + 1], None, 0)[0] for t in range(len(z))])
            systems.append((label, render(full, spec)))
        keys[f"set_{N_TEST + k + 1}"] = write_set(Path(out) / f"set_{N_TEST + k + 1}", systems, rng)
    return keys


def main():
    p = argparse.ArgumentParser(description="Listening sets: test atoms and flow sequences.")
    p.add_argument("--models", nargs="+", required=True, help="dataset=decoder path")
    p.add_argument("--cache-root", required=True)
    p.add_argument("--flow", nargs="*", default=[], help="name=flow file (seed 0), with name=model path in --flow-models")
    p.add_argument("--flow-models", nargs="*", default=[], help="name=decoder path for the flow files")
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    models = dict(m.split("=", 1) for m in args.models)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    keys = test_sets(models, args.cache_root, out, args.seed, device)
    if args.flow:
        flow_files = [tuple(f.split("=", 1)) for f in args.flow]
        flow_models = dict(m.split("=", 1) for m in args.flow_models)
        keys.update(flow_sets(flow_files, flow_models, out, args.seed, device))
    (out.parent / "key.json").write_text(json.dumps(keys, indent=1))
    print(f"wrote {len(keys)} sets to {out}", flush=True)


if __name__ == "__main__":
    main()
