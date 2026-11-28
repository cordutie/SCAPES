"""Distillation: the surrogate gets the latents and the stock decoder's start noise, and learns the stock decoder's output
for that pair. The teacher's outputs are computed once, data.seeds noises per training item, and kept next to the cache;
a noise is rebuilt from its seed.

    python -m SCAPES.models.decoder_surrogates.training.distill --config configs/distill.json --out DIR [--set a.b=v ...]

Loss: the spectral loss plus complex_weight times the L1 distance of the compressed complex STFTs (this one sees phase).
The run ends by patience on the validation loss (training/stopping.py), counted after the freeze of a hybrid; best.pt is
the lowest validation loss. Writes val.csv, history.csv, best.pt, last.pt and done.json like the trainer; --resume goes
on from last.pt; a file called STOP in DIR ends the run."""
import argparse
import json
import math
import time
from pathlib import Path

import torch

from ..data.cache import AtomCache
from ..data.splits import subset_items
from ..eval.metrics import mr_stft_distance
from ..heads.istft_head import stft_same
from ..losses.spectral import SpectralLoss
from ..m2l_surrogate import build_model
from .stopping import Patience
from .teacher_online import OnlineTeacher, noise_for
from .train import append_row, save_torch

VAL_FIELDS = ["step", "wall_s", "val_loss", "val_mrstft", "val_logmel", "val_complex"]
HISTORY_FIELDS = ["step", "wall_s", "loss", "sc", "logmag", "mel", "complex", "lr", "grad_norm"]
VAL_SEED = 10 ** 9
NEW_PARTS = ("refiner.", "head2d.")                          # what a hybrid adds to a ConvNeXt


# the weights of a checkpoint; a hybrid may start from a plain ConvNeXt (its new parts stay fresh, an unused head goes)
def load_initial(model, state):
    missing, unexpected = model.load_state_dict(state, strict=False)
    bad = [k for k in missing if not k.startswith(NEW_PARTS)] + [k for k in unexpected if not k.startswith("head.")]
    if bad or (missing and len(missing) != sum(k.startswith(NEW_PARTS) for k in model.state_dict())):
        raise ValueError(f"the start checkpoint does not fit this model: {bad[:5] or missing[:5]}")


# |X| ** 0.65 * 0.34 with the phase of X, real and imaginary parts [..., 2]
def compressed(y):
    X = stft_same(y, 2048, 512)
    mag = torch.sqrt(X.real ** 2 + X.imag ** 2 + 1e-9)
    return torch.view_as_real(X * (0.34 * mag ** -0.35))


def losses_of(spectral, pred, target, weight):
    out = spectral(pred, target)
    out["complex"] = (compressed(pred) - compressed(target)).abs().mean()
    out["total"] = out["total"] + weight * out["complex"]
    return out


# inputs of a batch: latents and the noise of each seed
def inputs_of(cache, items, seeds, device):
    z, _ = cache.batch(items.to(cache.device))
    z = z.to(device)
    return z, noise_for(seeds, 8 * z.shape[-1], device)


# the teacher's audible samples for pairs (items[i], seeds[i]) -> float16 [n, M] on the CPU
def teacher_audio(cache, teacher, items, seeds, batch=32):
    M = cache.spec.audible_samples
    out = torch.empty(len(items), M, dtype=torch.float16)
    for k in range(0, len(items), batch):
        z, noise = inputs_of(cache, items[k:k + batch], seeds[k:k + batch], teacher.device)
        out[k:k + batch] = teacher(z, noise)[:, -M:].half().cpu()
        if k % (batch * 200) == 0:
            print(f"teacher {k} / {len(items)}", flush=True)
    return out


# the training pairs; pair p has the noise of seed p. Either every item with n_seeds noises (item p // n_seeds), or, for a
# large cache, `pairs` pairs over the items in a fixed random order. -> (items [P] on the CPU, teacher audio [P, M])
# The audio is computed once and kept next to the cache.
def train_pairs(root, cache, da, device):
    n_seeds, pairs = da.get("seeds"), da.get("pairs")
    if pairs:
        order = torch.randperm(len(cache), generator=torch.Generator().manual_seed(0))
        items = order[torch.arange(pairs) % len(cache)]
        path = root / f"train_dataset_distill_p{pairs}.pt"
    else:
        items = torch.arange(len(cache) * n_seeds) // n_seeds
        path = root / f"train_dataset_distill{n_seeds}.pt"
    if not path.exists():
        audio = teacher_audio(cache, OnlineTeacher(device), items, list(range(len(items))))
        save_torch(path, {"audio": audio, "items": len(cache), "pairs": len(items)})
    d = torch.load(path, map_location="cpu", weights_only=True, mmap=cache.device.type == "cpu")
    if d["items"] != len(cache) or len(d["audio"]) != len(items):
        raise ValueError(f"{path} was made for another cache")
    return items, d["audio"].to(cache.device)


@torch.no_grad()
def validate(model, spectral, fixed, weight, batch=32):
    model.eval()
    z, noise, y = fixed
    sums = {"val_loss": 0.0, "val_mrstft": 0.0, "val_logmel": 0.0, "val_complex": 0.0}
    for k in range(0, len(z), batch):
        pred = model(z[k:k + batch], noise=noise[k:k + batch].to(z.device))
        l = losses_of(spectral, pred, y[k:k + batch], weight)
        n = len(pred)
        sums["val_loss"] += float(l["total"]) * n
        sums["val_mrstft"] += float(mr_stft_distance(pred, y[k:k + batch]).sum())
        sums["val_logmel"] += float(l["mel"]) * n
        sums["val_complex"] += float(l["complex"]) * n
    model.train()
    return {k: v / len(z) for k, v in sums.items()}


def distill(config, out_dir, init=None, resume=False):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "val.csv").exists() and not resume:
        raise FileExistsError(f"{out} already holds a run")
    tr, da = config["train"], config["data"]
    (out / "config.json").write_text(json.dumps(config, indent=1))
    ck = torch.load(out / "last.pt", map_location="cpu", weights_only=True) if resume else None
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(tr["seed"])
    gen = torch.Generator().manual_seed(tr["seed"])
    root = Path(da["cache_root"]) / da["dataset"]
    # a large training cache stays in host memory (data.cache_device "cpu") and is moved batch by batch
    train_cache = AtomCache(root / "train_dataset.pt", da.get("cache_device") or device)
    val_cache = AtomCache(root / "val_dataset.pt", device)
    val_items = torch.as_tensor(subset_items(len(val_cache), da["val_items"], 0))
    pair_items, targets = train_pairs(root, train_cache, da, device)

    model = build_model(config["model"]).to(device)
    if ck is not None:
        model.load_state_dict(ck["model"])
    elif init is not None:
        load_initial(model, torch.load(init, map_location="cpu", weights_only=True)["model"])
    else:
        z = train_cache.latent[::max(1, len(train_cache) // 100000)].float()
        model.set_normalisation(z.mean((0, 2)), z.std((0, 2)).clamp(min=1e-6))
    # a hybrid: the new 2-D layers learn first (the rest frozen for freeze_minutes), then all, the rest more slowly
    new = [p for n, p in model.named_parameters() if n.startswith(NEW_PARTS)]
    old = [p for n, p in model.named_parameters() if not n.startswith(NEW_PARTS)]
    groups = [{"params": old, "scale": tr.get("backbone_lr_scale", 1.0) if new else 1.0}]
    if new:
        groups.append({"params": new, "scale": 1.0})
    opt = torch.optim.AdamW(groups, lr=tr["lr"], betas=tuple(tr["betas"]))
    freeze = tr.get("freeze_steps", 0) if new else 0
    spectral = SpectralLoss().to(device)
    # fixed validation pairs
    val_seeds = [VAL_SEED + int(i) for i in val_items]
    y_val = teacher_audio(val_cache, OnlineTeacher(device), val_items, val_seeds).float().to(device)
    parts = [inputs_of(val_cache, val_items[k:k + 32], val_seeds[k:k + 32], device) for k in range(0, len(val_items), 32)]
    fixed = (torch.cat([p[0] for p in parts]), torch.cat([p[1].cpu() for p in parts]), y_val)
    torch.cuda.empty_cache()

    stop = Patience(tr, None if ck is None else ck["patience"])
    t0, step, reason = time.time(), 0 if ck is None else ck["step"], None
    if ck is not None:
        opt.load_state_dict(ck["optimizer"])
        gen.manual_seed(tr["seed"] + step)
    max_s = 60 * tr["max_minutes"]

    def check(step_now):
        v = validate(model, spectral, fixed, tr["complex_weight"])
        append_row(out / "val.csv", VAL_FIELDS, {"step": step_now, "wall_s": round(time.time() - t0, 1), **v})
        payload = {"config": config, "model": model.state_dict(), "step": step_now, "val_loss": v["val_loss"]}
        better = stop.update(v["val_loss"], counting=step_now > freeze)
        if better:
            save_torch(out / "best.pt", payload)
        save_torch(out / "last.pt", {**payload, "optimizer": opt.state_dict(), "patience": stop.state})

    if ck is None:
        check(0)
    while reason is None:
        lr = stop.lr()
        warm = min(1.0, (step + 1) / 200)
        for g in opt.param_groups:
            g["lr"] = lr * warm * g["scale"]
        for p in old:
            p.requires_grad_(step >= freeze)                    # AdamW skips parameters without a gradient
        pick = torch.randint(len(targets), (tr["batch"],), generator=gen)       # a pair is its own seed
        z, noise = inputs_of(train_cache, pair_items[pick], pick.tolist(), device)
        y = targets[pick.to(targets.device)].to(device).float()
        l = losses_of(spectral, model(z, noise=noise), y, tr["complex_weight"])
        opt.zero_grad(set_to_none=True)
        l["total"].backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), tr["clip"])
        opt.step()
        step += 1
        value = float(l["total"].detach())
        if not math.isfinite(value):
            reason = "nan"
            break
        if step % 100 == 0 or step == 10:
            append_row(out / "history.csv", HISTORY_FIELDS,
                       {"step": step, "wall_s": round(time.time() - t0, 1), "loss": value, "sc": float(l["sc"]),
                        "logmag": float(l["logmag"]), "mel": float(l["mel"]), "complex": float(l["complex"]),
                        "lr": lr * warm, "grad_norm": float(gn)})
        if step >= tr["max_steps"]:
            reason = "max_steps"
        elif time.time() - t0 >= max_s:
            reason = "max_minutes"
        elif (out / "STOP").exists():
            reason = "stopped"
        if step % tr["eval_every"] == 0 or reason:
            check(step)
            if reason is None and stop.out_of_patience():
                reason = "patience"
    done = {"reason": reason, "step": step, "best_val": stop.state["best"], "minutes": (time.time() - t0) / 60,
            "peak_gb": torch.cuda.max_memory_allocated() / 2 ** 30 if device.type == "cuda" else 0.0}
    (out / "done.json").write_text(json.dumps(done, indent=1))
    return done


def main():
    p = argparse.ArgumentParser(description="Distil the stock decoder into a surrogate with a noise input.")
    p.add_argument("--config", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--init")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--set", nargs="*", default=[])
    args = p.parse_args()
    config = json.loads(Path(args.config).read_text())
    for item in args.set:
        key, value = item.split("=", 1)
        part, name = key.split(".", 1)
        try:
            config[part][name] = json.loads(value)
        except ValueError:
            config[part][name] = value
    print(distill(config, args.out, init=args.init, resume=args.resume), flush=True)


if __name__ == "__main__":
    main()
