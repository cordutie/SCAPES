"""Trainer of the surrogate, spectral stage: batches from the cache, validation, checkpoints, resume and stop rules."""
import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import torch

from ..data.cache import AtomCache
from ..data.splits import subset_items
from ..eval.metrics import active_mask, log_mel_distance, mr_stft_distance
from ..export import git_commit
from ..losses.spectral import SpectralLoss
from ..m2l_surrogate import build_model

HISTORY_FIELDS = ["step", "wall_s", "loss", "sc", "logmag", "mel", "phase", "g_adv", "g_fm", "d_loss",
                  "grad_norm", "grad_norm_d", "lr", "gpu_peak_gb"]
VAL_FIELDS = ["step", "wall_s", "val_loss", "val_mrstft", "val_logmel", "n_active"]
VAL_FILE_FIELDS = ["step", "file", "val_mrstft"]
VAL_CHUNK = 64          # validation items per batch, for the loss


# appends one row to a csv file, with the header when the file is new
def append_row(path, fields, row):
    new = not path.exists()
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        if new:
            writer.writeheader()
        writer.writerow(row)


# saves a checkpoint under a temporary name, then renames it
def save_torch(path, obj):
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


# teacher audio of a split: rows of the items (-1 where missing), and the audio of the rows
def load_teacher(path, n_items, device):
    d = torch.load(path, map_location="cpu", weights_only=True)
    rows = torch.full((n_items,), -1, dtype=torch.long)
    rows[d["item"].long()] = torch.arange(len(d["item"]))
    return rows.to(device), d["audio"].to(device)


# the teacher audio of some items (float32 [B, M]); an item without teacher audio is an error
def teacher_batch(teacher, items):
    rows, audio = teacher
    r = rows[items]
    if bool((r < 0).any()):
        raise ValueError("teacher audio is missing for some items")
    return audio[r].float()


# the learning rate of this step (plateau and constant keep the state, cosine goes from lr to 0 over max_steps)
def lr_at(tr, state, step):
    if tr["schedule"] == "cosine":
        return tr["lr"] * 0.5 * (1 + math.cos(math.pi * step / tr["max_steps"]))
    return state["lr"]


# validation on the items: val_loss against the arm's target, distances against the real audio on the active items
@torch.no_grad()
def validate(model, loss_fn, cache, items, teacher=None):
    model.eval()
    batch_losses, mr, lm, files = [], [], [], []
    for k in range(0, len(items), VAL_CHUNK):
        chunk = items[k:k + VAL_CHUNK]
        z, y = cache.batch(chunk)
        pred = model(z)
        target = y if teacher is None else teacher_batch(teacher, chunk)
        batch_losses.append(float(loss_fn(pred, target)["total"]))
        active = active_mask(y)
        if bool(active.any()):
            mr.append(mr_stft_distance(pred[active], y[active]))
            lm.append(log_mel_distance(pred[active], y[active]))
            for item in chunk[active].tolist():
                files.append(cache.file_of(item))
    model.train()
    mr = torch.cat(mr).tolist() if mr else []
    lm = torch.cat(lm).tolist() if lm else []
    per_file = {}
    for name, d in zip(files, mr):
        per_file.setdefault(name, []).append(d)
    return {"val_loss": sum(batch_losses) / max(len(batch_losses), 1),
            "val_mrstft": sum(mr) / len(mr) if mr else float("nan"),
            "val_logmel": sum(lm) / len(lm) if lm else float("nan"),
            "n_active": len(mr),
            "per_file": {k: sum(v) / len(v) for k, v in per_file.items()}}


# the training run: config, out_dir, init (a checkpoint for the weights only), resume (from last.pt). Returns done.json
def train(config: dict, out_dir, init=None, resume=False) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tr, da = config["train"], config["data"]
    if tr["stage"] != "spectral":
        raise NotImplementedError("the gan stage is built in phase 7")
    if tr["phase_weight"] != 0:
        raise NotImplementedError("the phase loss is built in phase 13")
    if not (out / "config.json").exists():
        (out / "config.json").write_text(json.dumps(config, indent=1))
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if tr["device"] == "auto" else tr["device"])
    torch.manual_seed(tr["seed"])
    gen = torch.Generator().manual_seed(tr["seed"])
    env = {"torch": torch.__version__, "cuda": torch.cuda.is_available(), "device": str(device),
           "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
           "git_commit": git_commit(), "python": sys.version.split()[0]}
    (out / "env.json").write_text(json.dumps(env, indent=1))

    # caches and item sets: validation is always the dataset-mode val cache
    root, mode, ds = Path(da["cache_root"]), da["mode"], da["dataset"]
    train_cache = AtomCache(root / ds / f"train_{mode}.pt", device)
    val_cache = AtomCache(root / ds / "val_dataset.pt", device)
    train_items = torch.as_tensor(subset_items(len(train_cache), da["subset"], 0), device=device)
    val_items = torch.as_tensor(subset_items(len(val_cache), da["val_items"], 0), device=device)
    teacher_tr = teacher_va = None
    if da["target"] != "real":
        teacher_tr = load_teacher(root / ds / f"train_{mode}_teacher0.pt", len(train_cache), device)
        if da["target"] == "teacher":
            teacher_va = load_teacher(root / ds / f"val_{mode}_teacher0.pt", len(val_cache), device)
    if da["target"] == "teacher_then_real" and da["switch_step"] is None:
        raise ValueError("teacher_then_real needs data.switch_step")

    # model, optimiser and the state of the schedule and the patience
    model = build_model(config["model"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=tr["lr"], betas=tuple(tr["betas"]))
    state = {"lr": tr["lr"], "best": math.inf, "best_step": -1, "wait": 0, "lr_wait": 0}
    step = 0
    if resume:
        ck = torch.load(out / "last.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        state, step = ck["state"], ck["step"]
    elif init is not None:
        ck = torch.load(init, map_location="cpu", weights_only=True)
        model.load_state_dict(ck["model"])
    else:
        # per latent channel over the training items
        z = train_cache.latent[train_items].float()
        model.set_normalisation(z.mean((0, 2)), z.std((0, 2)).clamp(min=1e-6))
    loss_fn = SpectralLoss().to(device)

    t0 = time.time()
    done_reason, last_val_step = None, -1
    peak = lambda: torch.cuda.max_memory_allocated() / 2 ** 30 if device.type == "cuda" else 0.0

    # validation (before the first step of a fresh run, and then every eval_every steps and at the end)
    def run_validation(step_now):
        nonlocal last_val_step
        v = validate(model, loss_fn, val_cache, val_items, teacher_va)
        last_val_step = step_now
        append_row(out / "val.csv", VAL_FIELDS, {"step": step_now, "wall_s": round(time.time() - t0, 1),
                                                 "val_loss": v["val_loss"], "val_mrstft": v["val_mrstft"],
                                                 "val_logmel": v["val_logmel"], "n_active": v["n_active"]})
        for name, d in sorted(v["per_file"].items()):
            append_row(out / "val_files.csv", VAL_FILE_FIELDS, {"step": step_now, "file": name, "val_mrstft": d})
        # best.pt holds the lowest validation loss so far (the caller updates state["best"] after this)
        if v["val_loss"] < state["best"]:
            save_torch(out / "best.pt", {"config": config, "model": model.state_dict(), "step": step_now,
                                         "val_loss": v["val_loss"]})
        return v

    def save_last(step_now, val_loss):
        save_torch(out / "last.pt", {"config": config, "model": model.state_dict(), "optimizer": opt.state_dict(),
                                     "state": state, "step": step_now, "val_loss": val_loss})

    def finish(reason):
        best = state["best"] if math.isfinite(state["best"]) else None
        done = {"reason": reason, "step": step, "best_val": best, "best_step": state["best_step"],
                "minutes": (time.time() - t0) / 60, "peak_gb": peak()}
        (out / "done.json").write_text(json.dumps(done, indent=1))
        return done

    if (out / "STOP").exists():
        return finish("stop_file")
    if not resume:
        v = run_validation(step)
        state["best"], state["best_step"] = v["val_loss"], 0
        save_last(step, v["val_loss"])

    # the training loop
    while True:
        if step >= tr["max_steps"]:
            done_reason = "max_steps"
            break
        if (time.time() - t0) / 60 >= tr["max_minutes"]:
            done_reason = "max_minutes"
            break
        # one spectral step on a batch drawn uniformly from the training items
        pick = train_items[torch.randint(len(train_items), (tr["batch"],), generator=gen).to(device)]
        z, y = train_cache.batch(pick)
        if da["latent_noise"] > 0:
            z = z + da["latent_noise"] * model.std[None, :, None] * torch.randn_like(z)
        use_teacher = da["target"] == "teacher" or (da["target"] == "teacher_then_real" and step < da["switch_step"])
        target = teacher_batch(teacher_tr, pick) if use_teacher else y
        for g in opt.param_groups:
            g["lr"] = lr_at(tr, state, step)
        losses = loss_fn(model(z), target)
        opt.zero_grad(set_to_none=True)
        losses["total"].backward()
        losses = {k: v.detach() for k, v in losses.items()}
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), float("inf"))
        opt.step()
        step += 1
        loss_value = float(losses["total"])
        if not math.isfinite(loss_value):
            done_reason = "nan"
            break
        if step % tr["log_every"] == 0 or step == tr["max_steps"]:
            append_row(out / "history.csv", HISTORY_FIELDS, {
                "step": step, "wall_s": round(time.time() - t0, 1), "loss": loss_value,
                "sc": float(losses["sc"]), "logmag": float(losses["logmag"]), "mel": float(losses["mel"]),
                "grad_norm": float(grad_norm), "lr": opt.param_groups[0]["lr"], "gpu_peak_gb": peak()})
            if (out / "STOP").exists():
                save_last(step, state["best"])
                done_reason = "stop_file"
                break
        if step % tr["eval_every"] == 0 or step == tr["max_steps"]:
            v = run_validation(step)
            # plateau: an improvement is a loss below the best by more than min_delta (relative)
            if v["val_loss"] < state["best"] * (1 - tr["min_delta"]):
                state["wait"], state["lr_wait"] = 0, 0
            else:
                state["wait"] += 1
                state["lr_wait"] += 1
            if v["val_loss"] < state["best"]:
                state["best"], state["best_step"] = v["val_loss"], step
            if tr["schedule"] == "plateau" and state["lr_wait"] >= tr["lr_patience"]:
                state["lr"] = max(state["lr"] * tr["lr_factor"], tr["min_lr"])
                state["lr_wait"] = 0
            save_last(step, v["val_loss"])
            if tr["schedule"] == "plateau" and state["wait"] >= tr["patience"]:
                done_reason = "patience"
                break

    # a final validation when the last one is not at the final step (not after a nan loss)
    if done_reason != "nan" and last_val_step != step:
        v = run_validation(step)
        save_last(step, v["val_loss"])
    return finish(done_reason)


# --set a.b=v: v is parsed as JSON, otherwise it is a string
def set_value(config, assignment):
    key, value = assignment.split("=", 1)
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError:
        parsed = value
    section, name = key.split(".", 1)
    config[section][name] = parsed


def main():
    p = argparse.ArgumentParser(description="Train the surrogate (spectral stage).")
    p.add_argument("--config", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--init", default=None)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--set", nargs="*", default=[])
    args = p.parse_args()
    config = json.loads(Path(args.config).read_text())
    for assignment in args.set:
        set_value(config, assignment)
    if args.smoke:
        config["train"]["max_steps"], config["train"]["eval_every"] = 20, 10
    done = train(config, args.out, init=args.init, resume=args.resume)
    print(json.dumps(done), flush=True)


if __name__ == "__main__":
    main()
