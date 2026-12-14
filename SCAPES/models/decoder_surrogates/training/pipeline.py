"""Trains every decoder of configs/decoders.json: first all of them on mtgjamhq-mini (phase base), then each one, from its base,
on microtex and, independently, on glitchi.

    python -m SCAPES.models.decoder_surrogates.training.pipeline --runs DIR --cache-root DIR --store DIR
        [--data-root DIR] [--phase base microtex glitchi] [--only NAME ...] [--plan] [--check]

Every stage ends by patience. Which checkpoint is kept, per stage (the lowest value on that corpus's validation split):
    spectral      the spectral loss against the real audio
    gan           KAD against the real audio (eval/kad_select.py)
    copy          the loss against the original decoder's output for the same noise
    consistency   the multi-resolution STFT distance of one step to the real audio, once the schedule is complete
The last stage's best checkpoint goes to the store as <store>/<phase>/m2l_decsur_<name>.pt with its card (.json, with a
sha256); a base is also exported to the repository's weights folder. last.pt only lives while a stage runs.
Run it again after an interruption: finished stages are skipped, an unfinished one resumes.
--plan prints the commands. --check runs every stage for a few steps (give it scratch folders)."""
import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[1]
REPOSITORY = PACKAGE.parents[2]
MODULE = "SCAPES.models.decoder_surrogates"
BASE_SET = "mtgjamhq-mini"
PHASES = ("base", "microtex", "glitchi")
FINISHED = ("patience", "abort")      # abort: only the adversarial stage; its best.pt is complete
CHECK = {"train.max_steps": 6, "train.eval_every": 3, "train.batch": 2, "data.val_items": 8}
CHECK_EXTRA = {"train": {"train.log_every": 2}, "distill": {"train.freeze_steps": 2},
               "consistency": {"train.schedule_steps": 4}}


def file_name(name):
    # names that begin with "ss_" are SpectroStream surrogates
    return f"ss_decsur_{name[3:]}.pt" if name.startswith("ss_") else f"m2l_decsur_{name}.pt"


def stage_command(a, name, phase, stage, out, finished_stages):
    sets = {"data.cache_root": str(a.cache_root), "data.dataset": a.base_set if phase == "base" else phase, **stage["set"]}
    if a.check:
        sets.update(CHECK)
        sets.update(CHECK_EXTRA[stage["trainer"]])
        if "data.pairs" in sets:
            sets["data.pairs"] = 8
        elif stage["trainer"] == "distill":
            sets["data.seeds"] = 1
    cmd = [sys.executable, "-m", f"{MODULE}.training.{stage['trainer']}", "--config",
           str(PACKAGE / "configs" / stage["config"]), "--out", str(out)]
    init = stage.get("init")
    if init == "base":
        cmd += ["--init", str(a.store / "base" / file_name(name))]
    elif init and init.startswith("base:"):
        cmd += ["--init", str(a.store / "base" / file_name(init[5:]))]
    elif init:
        cmd += ["--init", str(finished_stages[init] / "best.pt")]
    if (out / "last.pt").exists():
        cmd += ["--resume"]
    return cmd + ["--set"] + [f"{k}={json.dumps(v)}" for k, v in sets.items()]


# the new latents per atom of the decoders of the registry (they share the corpus caches)
def decoders_new_latents(a):
    values = {s.get("set", {}).get("model.new_latents", 2) for d in json.loads(a.registry.read_text()).values()
              for key in ("base", "finetune") for s in d[key]}
    if len(values) != 1:
        raise SystemExit(f"the decoders of {a.registry} use different atom lengths: {sorted(values)}")
    return values.pop()


# the latent caches of a fine-tuning corpus (the base set is built beforehand, by data/mini_cache.py)
def prepare_corpus(a, corpus):
    if (a.cache_root / corpus / "val_dataset.pt").exists():
        return
    if all(n.startswith("ss_") for n in json.loads(a.registry.read_text())):
        cmd = [sys.executable, "-m", f"{MODULE}.data.ss_cache", "--corpus", str(a.data_root / corpus), "--cache-root",
               str(a.cache_root)]
    else:
        cmd = [sys.executable, "-m", f"{MODULE}.data.cache", "--new-latents", str(decoders_new_latents(a)), "--data-dir",
               str(a.data_root / corpus), "--dataset", corpus, "--split-by", "time", "--splits", "train", "val", "test",
               "--cache-root", str(a.cache_root)]
    print(" ".join(cmd), flush=True)
    if not a.plan:
        subprocess.run(cmd, check=True, cwd=REPOSITORY)


# the best checkpoint of a decoder's last stage -> the store (and, for a base, the repository's weights)
def keep(a, name, phase, stage, out):
    target = a.store / phase / file_name(name)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".tmp")
    shutil.copyfile(out / "best.pt", tmp)
    tmp.replace(target)
    done = json.loads((out / "done.json").read_text())
    card = {"decoder": name, "phase": phase, "stage": stage["stage"], "reason": done["reason"], "steps": done["step"],
            "selection_value": done["best_val"], "sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
            "commit": subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPOSITORY, capture_output=True,
                                     text=True).stdout.strip()}
    target.with_suffix(".json").write_text(json.dumps(card, indent=1))
    if phase == "base" and not a.check:
        from ..export import export_decoder
        a.weights.mkdir(parents=True, exist_ok=True)
        export_decoder(out / "best.pt", a.weights / file_name(name))


# one decoder in one phase -> True when it is in the store
def run_decoder(a, name, spec, phase):
    if (a.store / phase / file_name(name)).exists():
        print(f"{phase}/{name}: already in the store", flush=True)
        return True
    stages = spec["base" if phase == "base" else "finetune"]
    finished = {}
    for stage in stages:
        out = a.runs / phase / name / stage["stage"]
        done = out / "done.json"
        if not done.exists():
            cmd = stage_command(a, name, phase, stage, out, finished)
            if a.plan:
                print(" ".join(cmd), flush=True)
                finished[stage["stage"]] = out
                continue
            needed = cmd[cmd.index("--init") + 1] if "--init" in cmd and "--resume" not in cmd else None
            if needed and not Path(needed).exists():
                print(f"{phase}/{name}: waits for {needed}, not run", flush=True)
                return False
            out.mkdir(parents=True, exist_ok=True)
            with open(out / "train.log", "a") as log:
                code = subprocess.run(cmd, cwd=REPOSITORY, stdout=log, stderr=subprocess.STDOUT).returncode
            if code != 0 or not done.exists():
                print(f"{phase}/{name}/{stage['stage']}: FAILED (exit {code}), see {out / 'train.log'}", flush=True)
                return False
        reason = json.loads(done.read_text())["reason"]
        if reason not in (("max_steps",) if a.check else FINISHED + tuple(stage.get("also_finished", ()))) or not (out / "best.pt").exists():
            print(f"{phase}/{name}/{stage['stage']}: ended with '{reason}', not kept; look at {out}", flush=True)
            return False
        (out / "last.pt").unlink(missing_ok=True)
        finished[stage["stage"]] = out
        print(f"{phase}/{name}/{stage['stage']}: ok ({reason})", flush=True)
    if not a.plan:
        try:
            keep(a, name, phase, stages[-1], finished[stages[-1]["stage"]])
        except Exception as exc:                          # the store being away stops one decoder, not the others
            print(f"{phase}/{name}: NOT stored ({type(exc).__name__}: {exc})", flush=True)
            return False
    return True


def main():
    p = argparse.ArgumentParser(description="Train and fine-tune every surrogate decoder.")
    p.add_argument("--runs", required=True, type=Path)
    p.add_argument("--cache-root", required=True, type=Path)
    p.add_argument("--store", required=True, type=Path)
    p.add_argument("--data-root", type=Path, default=REPOSITORY.parent / "data" / "datasets")
    p.add_argument("--weights", type=Path, default=PACKAGE / "weights")
    p.add_argument("--phase", nargs="+", default=list(PHASES), help="base, or the name of a corpus folder under --data-root")
    p.add_argument("--only", nargs="+")
    p.add_argument("--registry", type=Path, default=PACKAGE / "configs" / "decoders.json")
    p.add_argument("--base-set", default=BASE_SET)
    p.add_argument("--plan", action="store_true")
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    for key in ("runs", "cache_root", "store", "data_root", "weights"):
        setattr(a, key, getattr(a, key).resolve())
    decoders = json.loads(a.registry.read_text())
    names = a.only or list(decoders)
    failed = []
    for phase in a.phase:
        if phase != "base":
            prepare_corpus(a, phase)
        elif not a.plan and not (a.cache_root / a.base_set / "train_dataset.pt").exists():
            raise SystemExit(f"no {a.base_set} cache under {a.cache_root}: build it first (data/mini_cache.py)")
        failed += [f"{phase}/{n}" for n in names if not run_decoder(a, n, decoders[n], phase)]
    print("all done" if not failed else f"not finished: {', '.join(failed)}", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
