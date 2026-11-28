"""Consistency training of m2lsmall on real audio, the way music2latent's decoder was trained (Pasini et al. 2024),
with the stock encoder frozen: the latents of the cache condition the decoder, the clean representation of the same
atom is the data. No teacher takes part in the training.

    python -m SCAPES.models.decoder_surrogates.training.consistency --config configs/consistency.json --out DIR
        [--init CKPT] [--set a.b=v ...]

Stop: train.schedule_steps steps take the step between the levels to its final size; from then on patience applies
(training/stopping.py) and best.pt is the lowest validation loss after that point. --resume goes on from last.pt.

Loss: pseudo-Huber distance between the outputs at two neighbouring noise levels (the lower one without gradient), the
same noise at both, weighted by 1 / (their difference). The upper level is lognormal; the step between the two shrinks
exponentially over the schedule (train.progress_start sets where a continued run begins). RAdam, an
average of the weights (EMA) that is what gets saved and validated. Validation: one step from fixed noise; distances to
the real audio (val_loss is the multi-resolution STFT one) and to the stock decoder's output for the same noise.
Writes val.csv, history.csv, best.pt, last.pt and done.json; a file called STOP in DIR ends the run."""
import argparse
import copy
import json
import math
import time
from pathlib import Path

import torch

from ..blocks.m2l_small import SIGMA_MAX, SIGMA_MIN
from ..data.cache import AtomCache
from ..data.splits import subset_items
from ..eval.metrics import mr_stft_distance
from ..heads.compressed_head import wave_to_representation
from ..losses.spectral import SpectralLoss
from ..m2l_surrogate import build_model
from .distill import VAL_SEED, compressed, inputs_of, teacher_audio
from .stopping import Patience
from .teacher_online import OnlineTeacher
from .train import append_row, save_torch

VAL_FIELDS = ["step", "wall_s", "val_loss", "val_logmel", "teacher_mrstft", "teacher_complex"]
HISTORY_FIELDS = ["step", "wall_s", "loss", "delta", "lr", "grad_norm"]
RHO = 7.0
TAIL = 1536                                      # samples after the atom that its last frames reach into


# noise level of a position t in [0, 1] (Karras spacing) and back
def sigma_of(t):
    a, b = SIGMA_MIN ** (1 / RHO), SIGMA_MAX ** (1 / RHO)
    return (a + t * (b - a)) ** RHO


def position_of(sigma):
    a, b = SIGMA_MIN ** (1 / RHO), SIGMA_MAX ** (1 / RHO)
    return (sigma ** (1 / RHO) - a) / (b - a)


# latents [B, 64, A] and the clean representation [B, 2, 1024, 8A] of the items; audio past the file's end is zero
def clean_batch(cache, items, device):
    items = items.to(cache.device)
    C = cache.spec.atom_samples
    stream = cache.stream[items]
    ends = torch.tensor([s["offset"] + s["length"] for s in cache.streams], device=cache.device)[stream]
    idx = cache.starts[items][:, None] + torch.arange(C + TAIL, device=cache.device)[None]
    y = cache.audio[idx.clamp(max=len(cache.audio) - 1)].float() * (idx < ends[:, None])
    z = cache.latent[items].float().to(device)
    rep = wave_to_representation(y.to(device))[..., :C // 512]
    return z, rep.contiguous(memory_format=torch.channels_last)


def consistency_loss(net, z, x, delta, tr, gen):
    B, device = len(x), x.device
    sigma = torch.exp(tr["p_mean"] + tr["p_std"] * torch.randn(B, generator=gen)).clamp(SIGMA_MIN, SIGMA_MAX)
    t_high = position_of(sigma).clamp(min=min(delta, 1.0))         # at least one step above the lowest level
    high, low = sigma_of(t_high).to(device), sigma_of((t_high - delta).clamp(min=0)).to(device)
    e = torch.randn_like(x)
    with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
        pyramid = net.decoder(z)
        out = net(z, x + high[:, None, None, None] * e, high, pyramid)
        with torch.no_grad():
            target = net(z, x + low[:, None, None, None] * e, low, [None if p is None else p.detach() for p in pyramid])
    diff = (out.float() - target.float()).flatten(1)
    c = tr["huber"] * math.sqrt(diff.shape[1])
    distance = torch.sqrt(diff.square().sum(1) + c * c) - c
    return (distance / (high - low)).mean()


@torch.no_grad()
def validate(model, spectral, fixed, batch=16):
    z, noise, real, teacher = fixed
    sums = {k: 0.0 for k in VAL_FIELDS[2:]}
    for k in range(0, len(z), batch):
        pred = model(z[k:k + batch], noise=noise[k:k + batch].to(z.device)).clamp(-1, 1)
        y, t = real[k:k + batch], teacher[k:k + batch]
        sums["val_loss"] += float(mr_stft_distance(pred, y).sum())
        sums["val_logmel"] += float(spectral(pred, y)["mel"]) * len(pred)
        sums["teacher_mrstft"] += float(mr_stft_distance(pred, t).sum())
        sums["teacher_complex"] += float((compressed(pred) - compressed(t)).abs().mean()) * len(pred)
    return {k: v / len(z) for k, v in sums.items()}


def train(config, out_dir, init=None, resume=False):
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
    train_cache = AtomCache(root / "train_dataset.pt", da.get("cache_device") or device)
    val_cache = AtomCache(root / "val_dataset.pt", device)

    model = build_model(config["model"]).to(device)
    if ck is not None:
        model.load_state_dict(ck["raw"])
    elif init is not None:
        model.load_state_dict(torch.load(init, map_location="cpu", weights_only=True)["model"])
    else:
        z = train_cache.latent[::max(1, len(train_cache) // 100000)].float()
        model.set_normalisation(z.mean((0, 2)), z.std((0, 2)).clamp(min=1e-6))
    average = copy.deepcopy(model).eval().requires_grad_(False)
    if ck is not None:
        average.load_state_dict(ck["model"])
    opt = torch.optim.RAdam(model.parameters(), lr=tr["lr"], betas=tuple(tr["betas"]))
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    spectral = SpectralLoss().to(device)
    # fixed validation items, their noise, the real audio and the stock decoder's output
    val_items = torch.as_tensor(subset_items(len(val_cache), da["val_items"], 0))
    seeds = [VAL_SEED + int(i) for i in val_items]
    teacher = teacher_audio(val_cache, OnlineTeacher(device), val_items, seeds).float().to(device)
    parts = [inputs_of(val_cache, val_items[k:k + 32], seeds[k:k + 32], device) for k in range(0, len(val_items), 32)]
    real = torch.cat([val_cache.batch(val_items[k:k + 32].to(val_cache.device))[1] for k in range(0, len(val_items), 32)])
    fixed = (torch.cat([p[0] for p in parts]), torch.cat([p[1].cpu() for p in parts]), real.to(device), teacher)
    torch.cuda.empty_cache()

    def normalised(z):                                              # the network sees standardised latents
        return (z - model.mean[None, :, None]) / model.std[None, :, None]

    stop = Patience(tr, None if ck is None else ck["patience"])
    t0, step, reason, bad = time.time(), 0 if ck is None else ck["step"], None, 0
    if ck is not None:
        opt.load_state_dict(ck["optimizer"])
        scaler.load_state_dict(ck["scaler"])
        gen.manual_seed(tr["seed"] + step)
    max_s = 60 * tr["max_minutes"]

    def progress_at(step_now):
        return min(1.0, tr["progress_start"] + (1 - tr["progress_start"]) * step_now / tr["schedule_steps"])

    def check(step_now):
        v = validate(average, spectral, fixed)
        append_row(out / "val.csv", VAL_FIELDS, {"step": step_now, "wall_s": round(time.time() - t0, 1), **v})
        payload = {"config": config, "model": average.state_dict(), "step": step_now, "val_loss": v["val_loss"]}
        counting = progress_at(step_now) >= 1.0               # best and patience only with the final step size
        if counting and stop.update(v["val_loss"]):
            save_torch(out / "best.pt", payload)
        save_torch(out / "last.pt", {**payload, "raw": model.state_dict(), "optimizer": opt.state_dict(),
                                     "scaler": scaler.state_dict(), "patience": stop.state})

    if ck is None:
        check(0)
    while reason is None:
        delta = tr["delta0"] ** (progress_at(step) * (tr["e_k"] - 1) + 1)
        for g in opt.param_groups:
            g["lr"] = stop.lr() * min(1.0, (step + 1) / 500)
        pick = torch.randint(len(train_cache), (tr["batch"],), generator=gen)
        z, x = clean_batch(train_cache, pick, device)
        loss = consistency_loss(model.net, normalised(z), x, delta, tr, gen)
        opt.zero_grad(set_to_none=True)
        value = float(loss.detach())
        if math.isfinite(value):
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), tr["clip"])
            scaler.step(opt)
            scaler.update()
            bad = 0
        else:
            bad += 1
        step += 1
        keep = min(tr["ema"], (1 + step) / (10 + step))
        with torch.no_grad():
            torch._foreach_lerp_(list(average.parameters()), [p.detach() for p in model.parameters()], 1 - keep)
        if step % 100 == 0 or step == 10:
            append_row(out / "history.csv", HISTORY_FIELDS,
                       {"step": step, "wall_s": round(time.time() - t0, 1), "loss": value, "delta": delta,
                        "lr": opt.param_groups[0]["lr"], "grad_norm": float(gn) if math.isfinite(value) else math.nan})
        if bad >= 50:
            reason = "nan"
            break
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
    best = stop.state["best"] if math.isfinite(stop.state["best"]) else None
    done = {"reason": reason, "step": step, "best_val": best, "minutes": (time.time() - t0) / 60,
            "peak_gb": torch.cuda.max_memory_allocated() / 2 ** 30 if device.type == "cuda" else 0.0}
    (out / "done.json").write_text(json.dumps(done, indent=1))
    return done


def main():
    p = argparse.ArgumentParser(description="Consistency training of the small music2latent decoder.")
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
    print(train(config, args.out, init=args.init, resume=args.resume), flush=True)


if __name__ == "__main__":
    main()
