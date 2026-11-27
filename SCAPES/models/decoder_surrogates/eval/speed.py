"""Speed of one atom decode: the surrogate on 4, 2 and 1 CPU threads (pinned with taskset) and on CUDA, and the stock
codec on 4 threads. Each setting runs in its own process. Writes speed.json."""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

from ..data.cache import AtomCache
from ..data.splits import subset_items

CPU_SETTINGS = ((4, "0,2,4,6"), (2, "0,2"), (1, "0"))     # threads, cores for taskset
WARMUP = 5                                                 # decodes before the measured ones


# latents of atoms of a cache as [K, 128, A] (the two channels of an atom, a mono atom on both rows)
def stereo_latents(cache, items):
    out = []
    for item in items:
        chs = cache.channels_of(int(item))
        first = chs[0]
        second = chs[1] if len(chs) > 1 else chs[0]
        out.append(torch.cat([cache.latent[first].float(), cache.latent[second].float()]))
    return torch.stack(out).cpu()


# worker, one process per setting: times one-atom decodes and prints a json line
def worker(args):
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    if args.kind == "surrogate":
        from ..codec import SurrogateCodec
        codec = SurrogateCodec(args.decoder, device=device)
    else:
        from SCAPES.codecs import get_codec
        codec = get_codec("music2latent", device)
    z = torch.load(args.atoms, weights_only=True)[:args.count + WARMUP]
    times = []
    with torch.inference_mode():
        for k in range(len(z)):
            x = z[k:k + 1].to(device)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            codec.decode(x, None, 0)
            if device.type == "cuda":
                torch.cuda.synchronize()
            if k >= WARMUP:
                times.append((time.perf_counter() - t0) * 1000)
    result = {"median_ms": float(np.median(times)), "p90_ms": float(np.percentile(times, 90)), "n": len(times),
              "threads": args.threads, "device": args.device, "kind": args.kind}
    print(json.dumps(result), flush=True)


# runs one worker in its own process and returns its json line
def run_worker(atoms, decoder, kind, threads, device, count, cores=None):
    cmd = [sys.executable, "-m", "SCAPES.models.decoder_surrogates.eval.speed", "--worker", "--atoms", str(atoms),
           "--decoder", str(decoder), "--kind", kind, "--threads", str(threads), "--device", device,
           "--count", str(count)]
    if cores:
        cmd = ["taskset", "-c", cores] + cmd
    run = subprocess.run(cmd, capture_output=True, text=True)
    if run.returncode != 0:
        raise RuntimeError(f"{kind} {device} {threads} threads failed: {run.stderr[-1500:]}")
    return json.loads(run.stdout.strip().splitlines()[-1])


# the speed of the decoder (a decoder.pt or a checkpoint) for the atoms of the validation caches of the datasets
def main():
    p = argparse.ArgumentParser(description="Speed of one atom decode.")
    p.add_argument("--worker", action="store_true")
    p.add_argument("--atoms", default=None)
    p.add_argument("--kind", default="surrogate")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--device", default="cpu")
    p.add_argument("--count", type=int, default=200)
    p.add_argument("--decoder", default=None)
    p.add_argument("--cache-root", default=None)
    p.add_argument("--datasets", nargs="+", default=["microtex", "glitchi"])
    p.add_argument("--atoms-total", type=int, default=200)
    p.add_argument("--out", default=None)
    args = p.parse_args()
    if args.worker:
        worker(args)
        return
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    # atoms split between the datasets, from their validation caches
    parts = []
    per = max(1, (args.atoms_total + WARMUP) // len(args.datasets))
    for ds in args.datasets:
        cache = AtomCache(Path(args.cache_root) / ds / "val_dataset.pt", device="cpu")
        items = subset_items(len(cache), per, 0)
        parts.append(stereo_latents(cache, items))
    atoms_path = out / "atoms.pt"
    torch.save(torch.cat(parts), atoms_path)
    n = len(torch.load(atoms_path, weights_only=True))
    result = {"decoder": str(args.decoder), "atoms": n, "datasets": args.datasets, "warmup": WARMUP}
    for threads, cores in CPU_SETTINGS:
        result[f"surrogate_cpu_{threads}"] = run_worker(atoms_path, args.decoder, "surrogate", threads, "cpu",
                                                        args.atoms_total, cores)
    result["surrogate_cuda"] = run_worker(atoms_path, args.decoder, "surrogate", 4, "cuda", args.atoms_total)
    result["stock_cpu_4"] = run_worker(atoms_path, args.decoder, "stock", 4, "cpu", 20, "0,2,4,6")
    (out / "speed.json").write_text(json.dumps(result, indent=1))
    for key, value in result.items():
        if isinstance(value, dict):
            print(f"{key}: median {value['median_ms']:.2f} ms, p90 {value['p90_ms']:.2f} ms over {value['n']} atoms",
                  flush=True)


if __name__ == "__main__":
    main()
