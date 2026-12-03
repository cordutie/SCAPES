"""Trainer of the surrogate: spectral stage (stage 1) and adversarial stage (stage 2), with validation, checkpoints,
resume and the stop rules."""
import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import torch

from ..data.cache import open_cache
from ..data.splits import subset_items
from ..geometry import AtomSpec
from ..discriminators.mpd import MultiPeriodDiscriminator
from ..discriminators.mrd import MultiResolutionDiscriminator
from ..eval.metrics import active_mask, log_mel_distance, mr_stft_distance
from ..export import git_commit
from ..losses.adversarial import (discriminator_adv, discriminator_total, feature_matching, generator_adv,
                                  generator_total)
from ..losses.spectral import SpectralLoss
from ..losses.phase import phase_loss
from ..heads.istft_head import stft_same
from ..m2l_surrogate import SEQUENCE, build_model

HISTORY_FIELDS = ["step", "wall_s", "loss", "sc", "logmag", "mel", "phase", "g_adv", "g_fm", "d_loss",
                  "grad_norm", "grad_norm_d", "lr", "gpu_peak_gb"]
VAL_FIELDS = ["step", "wall_s", "val_loss", "val_mrstft", "val_logmel", "n_active"]
VAL_FILE_FIELDS = ["step", "file", "val_mrstft"]
VAL_CHUNK = 64          # validation items per batch, for the loss
ABORT_MRSTFT = 1.5      # abort: val_mrstft above this times its step-0 value ...
ABORT_COUNT = 5         # ... at this many validations in a row, or ...
ABORT_D_LOSS = 0.05     # ... the mean d_loss of the last ABORT_COUNT validation intervals below this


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


# the prediction and, when the phase loss is on, its value (iSTFT families only: they can return their spectrum)
def predict(model, z, target, phase_weight):
    if phase_weight == 0:
        return model(z), None
    pred, S = model(z, return_spec=True)
    return pred, phase_loss(S, stft_same(target, model.cfg.n_fft, model.cfg.hop))


# one spectral step: loss against the target, update of the model
def spectral_step(model, opt, loss_fn, z, target, phase_weight=0.0):
    pred, phase = predict(model, z, target, phase_weight)
    losses = loss_fn(pred, target)
    if phase is not None:
        losses["total"] = losses["total"] + phase_weight * phase
        losses["phase"] = phase
    opt.zero_grad(set_to_none=True)
    losses["total"].backward()
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), float("inf"))
    opt.step()
    out = {k: v.detach() for k, v in losses.items()}
    out["loss"], out["grad_norm"] = out.pop("total"), grad_norm
    return out


# the discriminators: a multi-period and a multi-resolution one, as a pair
def make_discriminators(device, state=None):
    mpd = MultiPeriodDiscriminator().to(device)
    mrd = MultiResolutionDiscriminator().to(device)
    if state is not None:
        mpd.load_state_dict(state["mpd"])
        mrd.load_state_dict(state["mrd"])
    return mpd, mrd


# the state of the discriminators, for a checkpoint
def disc_state(nets):
    mpd, mrd = nets
    return {"mpd": mpd.state_dict(), "mrd": mrd.state_dict()}


# one adversarial step: a discriminator step on the target and the generated audio, then a generator step
def gan_step(model, nets, opt_g, opt_d, loss_fn, z, target, device, phase_weight=0.0):
    mpd, mrd = nets
    d_params = list(mpd.parameters()) + list(mrd.parameters())
    # bfloat16 only for the multi-period discriminators, and only on CUDA; everything else float32
    amp = torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda")
    with torch.no_grad():
        fake = model(z)
    with amp:
        r_mpd, _ = mpd(target)
        f_mpd, _ = mpd(fake)
    r_mpd = [x.float() for x in r_mpd]
    f_mpd = [x.float() for x in f_mpd]
    r_mrd, _ = mrd(target)
    f_mrd, _ = mrd(fake)
    d_loss = discriminator_total(discriminator_adv(r_mpd, f_mpd), discriminator_adv(r_mrd, f_mrd))
    opt_d.zero_grad(set_to_none=True)
    d_loss.backward()
    grad_norm_d = torch.nn.utils.clip_grad_norm_(d_params, float("inf"))
    opt_d.step()

    # generator: spectral loss, adversarial hinge and feature matching against the real features (no gradient)
    pred, phase = predict(model, z, target, phase_weight)
    losses = loss_fn(pred, target)
    with torch.no_grad():
        with amp:
            _, r_mpd_feats = mpd(target)
        _, r_mrd_feats = mrd(target)
    with amp:
        f_mpd_logits, f_mpd_feats = mpd(pred)
    f_mrd_logits, f_mrd_feats = mrd(pred)
    mpd_adv = generator_adv([x.float() for x in f_mpd_logits])
    mrd_adv = generator_adv(f_mrd_logits)
    mpd_fm = feature_matching([[x.float() for x in f] for f in r_mpd_feats],
                              [[x.float() for x in f] for f in f_mpd_feats])
    mrd_fm = feature_matching(r_mrd_feats, f_mrd_feats)
    g_total = generator_total(losses["mel"], losses["sc"] + losses["logmag"], mpd_adv, mrd_adv, mpd_fm, mrd_fm)
    if phase is not None:
        g_total = g_total + phase_weight * phase
    opt_g.zero_grad(set_to_none=True)
    g_total.backward()
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), float("inf"))
    opt_g.step()
    extra = {} if phase is None else {"phase": phase.detach()}
    return {**extra, "loss": g_total.detach(), "sc": losses["sc"].detach(), "logmag": losses["logmag"].detach(),
            "mel": losses["mel"].detach(), "g_adv": (mpd_adv + 0.1 * mrd_adv).detach(),
            "g_fm": (mpd_fm + 0.1 * mrd_fm).detach(), "d_loss": d_loss.detach(), "grad_norm": grad_norm,
            "grad_norm_d": grad_norm_d}


# the training run: config, out_dir, init (a checkpoint for the weights; the discriminators too in stage gan),
# resume (from last.pt). Returns the done.json content.
def train(config: dict, out_dir, init=None, resume=False) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tr, da = config["train"], config["data"]
    gan = tr["stage"] == "gan"
    if tr["stage"] not in ("spectral", "gan"):
        raise ValueError(f"stage must be spectral or gan, not {tr['stage']!r}")
    if tr["phase_weight"] != 0 and config["model"].get("family", "convnext") not in SEQUENCE:
        raise ValueError("the phase loss needs a family with an inverse STFT head")
    if gan and init is None and not resume:
        raise ValueError("the gan stage starts from a checkpoint: give init")
    if not (out / "config.json").exists():
        (out / "config.json").write_text(json.dumps(config, indent=1))
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if tr["device"] == "auto" else tr["device"])
    torch.manual_seed(tr["seed"])
    gen = torch.Generator().manual_seed(tr["seed"])
    if gan and device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    env = {"torch": torch.__version__, "cuda": torch.cuda.is_available(), "device": str(device),
           "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
           "git_commit": git_commit(), "python": sys.version.split()[0]}
    (out / "env.json").write_text(json.dumps(env, indent=1))

    # caches and item sets: validation is always the dataset-mode val cache
    root, mode, ds = Path(da["cache_root"]), da["mode"], da["dataset"]
    # a large training cache stays in host memory (data.cache_device "cpu") and is moved batch by batch
    train_cache = open_cache(root / ds / f"train_{mode}.pt", da.get("cache_device") or device)
    val_cache = open_cache(root / ds / "val_dataset.pt", device)
    train_items = torch.as_tensor(subset_items(len(train_cache), da["subset"], 0), device=train_cache.device)
    val_items = torch.as_tensor(subset_items(len(val_cache), da["val_items"], 0), device=device)
    # data.extras: atoms of other lengths (another new_latents each, caches under their own cache_root) trained and validated
    # together with the main ones, so that one decoder serves several conditioning rates; real audio only
    extras = da.get("extras") or []
    if extras and da["target"] != "real":
        raise ValueError("data.extras needs data.target real")
    extra_train, extra_val, extra_specs = [], [], []
    for e in extras:
        tc = open_cache(Path(e["cache_root"]) / ds / f"train_{mode}.pt", da.get("cache_device") or device)
        vc = open_cache(Path(e["cache_root"]) / ds / "val_dataset.pt", device)
        extra_train.append((tc, torch.as_tensor(subset_items(len(tc), da["subset"], 0), device=tc.device)))
        extra_val.append((vc, torch.as_tensor(subset_items(len(vc), da["val_items"], 0), device=device)))
        extra_specs.append(AtomSpec(new_latents=e["new_latents"]))
    lengths = [(train_cache, train_items)] + extra_train
    teacher_tr = teacher_va = None
    if da["target"] != "real":
        teacher_tr = load_teacher(root / ds / f"train_{mode}_teacher0.pt", len(train_cache), device)
        if da["target"] == "teacher":
            teacher_va = load_teacher(root / ds / f"val_{mode}_teacher0.pt", len(val_cache), device)
    if da["target"] == "teacher_then_real" and da["switch_step"] is None:
        raise ValueError("teacher_then_real needs data.switch_step")

    # model, optimisers and the state of the schedule and the patience
    model = build_model(config["model"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=tr["lr"], betas=tuple(tr["betas"]))
    nets, opt_d = None, None
    state = {"lr": tr["lr"], "best": math.inf, "best_step": -1, "wait": 0, "lr_wait": 0,
             "mrstft0": None, "mrstft_high": 0, "d_intervals": [], "d_sum": 0.0, "d_count": 0}
    step = 0
    if resume:
        ck = torch.load(out / "last.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        state, step = ck["state"], ck["step"]
        if gan:
            nets = make_discriminators(device, ck["discriminators"])
            opt_d = torch.optim.AdamW([p for n in nets for p in n.parameters()], lr=tr["lr"],
                                      betas=tuple(tr["betas"]))
            opt_d.load_state_dict(ck["optimizer_d"])
    elif init is not None:
        ck = torch.load(init, map_location="cpu", weights_only=True)
        model.load_state_dict(ck["model"])
        if gan:
            if "discriminators" not in ck and not tr["new_discriminators"]:
                raise ValueError(f"{init} has no discriminators: set train.new_discriminators to start new ones")
            nets = make_discriminators(device, None if tr["new_discriminators"] else ck["discriminators"])
    else:
        # per latent channel over the training items
        z = train_cache.latent[train_items[::max(1, len(train_items) // 100000)]].float()     # a spread of them
        model.set_normalisation(z.mean((0, 2)), z.std((0, 2)).clamp(min=1e-6))
    if gan and nets is None:
        nets = make_discriminators(device)
    if gan and opt_d is None:
        opt_d = torch.optim.AdamW([p for n in nets for p in n.parameters()], lr=tr["lr"],
                                  betas=tuple(tr["betas"]))
    loss_fn = SpectralLoss().to(device)
    # train.select "kad": the best checkpoint and the patience follow KAD on the validation renders, not the loss
    selector = None
    if tr.get("select", "val_loss") == "kad":
        if getattr(model, "codec", "music2latent") == "spectrostream":
            from ..eval.ss_kad_select import SSKadSelector
            selector = SSKadSelector(val_cache, device)
        else:
            from ..eval.kad_select import KadSelector
            selectors = [KadSelector(val_cache, model.spec, device)] + [KadSelector(c, sp, device) for (c, _), sp
                                                                          in zip(extra_val, extra_specs)]
            selector = lambda m: sum(f(m) for f in selectors) / len(selectors)       # the mean over the atom lengths

    t0 = time.time()
    done_reason, last_val_step = None, -1
    peak = lambda: torch.cuda.max_memory_allocated() / 2 ** 30 if device.type == "cuda" else 0.0

    # validation (also at step 0 of a fresh run; then every eval_every steps and at the end)
    def run_validation(step_now):
        nonlocal last_val_step
        v = validate(model, loss_fn, val_cache, val_items, teacher_va)
        for c, it in extra_val:                                    # the mean over the atom lengths
            w = validate(model, loss_fn, c, it)
            for key in ("val_loss", "val_mrstft", "val_logmel"):
                v[key] += w[key]
            v["n_active"] += w["n_active"]
        for key in ("val_loss", "val_mrstft", "val_logmel"):
            v[key] /= 1 + len(extra_val)
        last_val_step = step_now
        append_row(out / "val.csv", VAL_FIELDS, {"step": step_now, "wall_s": round(time.time() - t0, 1),
                                                 "val_loss": v["val_loss"], "val_mrstft": v["val_mrstft"],
                                                 "val_logmel": v["val_logmel"], "n_active": v["n_active"]})
        for name, d in sorted(v["per_file"].items()):
            append_row(out / "val_files.csv", VAL_FILE_FIELDS, {"step": step_now, "file": name, "val_mrstft": d})
        v["select"] = v["val_loss"] if selector is None else selector(model)
        if selector is not None:
            append_row(out / "select.csv", ["step", "kad"], {"step": step_now, "kad": v["select"]})
        # best.pt holds the lowest selection value so far; in stage gan only after step 0
        if v["select"] < state["best"] and (not gan or step_now > 0):
            payload = {"config": config, "model": model.state_dict(), "step": step_now, "val_loss": v["val_loss"],
                       "select": v["select"]}
            if gan:
                payload["discriminators"] = disc_state(nets)
            save_torch(out / "best.pt", payload)
        return v

    def save_last(step_now, val_loss):
        payload = {"config": config, "model": model.state_dict(), "optimizer": opt.state_dict(),
                   "state": state, "step": step_now, "val_loss": val_loss}
        if gan:
            payload["discriminators"] = disc_state(nets)
            payload["optimizer_d"] = opt_d.state_dict()
        save_torch(out / "last.pt", payload)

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
        state["mrstft0"] = v["val_mrstft"]
        if not gan:
            state["best"], state["best_step"] = v["select"], 0
        save_last(step, v["val_loss"])

    # the training loop
    while True:
        if step >= tr["max_steps"]:
            done_reason = "max_steps"
            break
        if (time.time() - t0) / 60 >= tr["max_minutes"]:
            done_reason = "max_minutes"
            break
        # one step on a batch drawn uniformly from the training items
        which = int(torch.randint(len(lengths), (1,), generator=gen)) if extras else 0      # one atom length per step
        cache_k, items_k = lengths[which]
        pick = items_k[torch.randint(len(items_k), (tr["batch"],), generator=gen).to(cache_k.device)]
        z, y = cache_k.batch(pick)
        z, y = z.to(device), y.to(device)
        if da["latent_noise"] > 0:
            z = z + da["latent_noise"] * model.std[None, :, None] * torch.randn_like(z)
        use_teacher = da["target"] == "teacher" or (da["target"] == "teacher_then_real" and step < da["switch_step"])
        target = teacher_batch(teacher_tr, pick) if use_teacher else y
        for g in opt.param_groups:
            g["lr"] = lr_at(tr, state, step)
        if gan:
            for g in opt_d.param_groups:
                g["lr"] = lr_at(tr, state, step)
            out_step = gan_step(model, nets, opt, opt_d, loss_fn, z, target, device, tr["phase_weight"])
        else:
            out_step = spectral_step(model, opt, loss_fn, z, target, tr["phase_weight"])
        step += 1
        loss_value = float(out_step["loss"])
        if not math.isfinite(loss_value):
            done_reason = "nan"
            break
        if gan:
            state["d_sum"] += float(out_step["d_loss"])
            state["d_count"] += 1
        if step % tr["log_every"] == 0 or step == tr["max_steps"]:
            row = {"step": step, "wall_s": round(time.time() - t0, 1), "loss": loss_value,
                   "sc": float(out_step["sc"]), "logmag": float(out_step["logmag"]), "mel": float(out_step["mel"]),
                   "grad_norm": float(out_step["grad_norm"]), "lr": opt.param_groups[0]["lr"],
                   "gpu_peak_gb": peak()}
            if gan:
                row.update({"g_adv": float(out_step["g_adv"]), "g_fm": float(out_step["g_fm"]),
                            "d_loss": float(out_step["d_loss"]), "grad_norm_d": float(out_step["grad_norm_d"])})
            append_row(out / "history.csv", HISTORY_FIELDS, row)
            if (out / "STOP").exists():
                save_last(step, state["best"])
                done_reason = "stop_file"
                break
        if step % tr["eval_every"] == 0 or step == tr["max_steps"]:
            v = run_validation(step)
            # plateau: an improvement is a loss below the best by more than min_delta (relative)
            if v["select"] < state["best"] * (1 - tr["min_delta"]):
                state["wait"], state["lr_wait"] = 0, 0
            else:
                state["wait"] += 1
                state["lr_wait"] += 1
            if v["select"] < state["best"]:
                state["best"], state["best_step"] = v["select"], step
            if tr["schedule"] == "plateau" and state["lr_wait"] >= tr["lr_patience"]:
                state["lr"] = max(state["lr"] * tr["lr_factor"], tr["min_lr"])
                state["lr_wait"] = 0
            save_last(step, v["val_loss"])
            if gan and abort_rule(state, v):
                done_reason = "abort"
                break
            if (tr["schedule"] == "plateau" or selector is not None) and state["wait"] >= tr["patience"] \
                    and (not gan or selector is not None):
                done_reason = "patience"
                break

    # a final validation when the last one is not at the final step (not after a nan loss)
    if done_reason != "nan" and last_val_step != step:
        v = run_validation(step)
        save_last(step, v["val_loss"])
    return finish(done_reason)


# the abort rule of stage gan, checked at each validation: val_mrstft too high 5 times in a row, or the mean d_loss
# of the last 5 validation intervals too low. Returns True to abort.
def abort_rule(state, v):
    if state["mrstft0"] is not None and v["val_mrstft"] > ABORT_MRSTFT * state["mrstft0"]:
        state["mrstft_high"] += 1
    else:
        state["mrstft_high"] = 0
    interval = state["d_sum"] / max(state["d_count"], 1)
    state["d_intervals"] = (state["d_intervals"] + [interval])[-ABORT_COUNT:]
    state["d_sum"], state["d_count"] = 0.0, 0
    d_low = len(state["d_intervals"]) == ABORT_COUNT and sum(state["d_intervals"]) / ABORT_COUNT < ABORT_D_LOSS
    return state["mrstft_high"] >= ABORT_COUNT or d_low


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
    p = argparse.ArgumentParser(description="Train the surrogate (spectral or adversarial stage).")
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
