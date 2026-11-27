"""The trainer (files, resume, stop, normalisation, targets, silent atoms, overfit) and the run queue. CPU."""
import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from SCAPES.models.decoder_surrogates.data.cache import AtomCache
from SCAPES.models.decoder_surrogates.eval.metrics import mr_stft_distance
from SCAPES.models.decoder_surrogates.m2l_surrogate import build_model
from SCAPES.models.decoder_surrogates.training.train import train

REPO = Path(__file__).resolve().parents[2]


def rows(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def steps(path):
    return [int(float(r["step"])) for r in rows(path)]


def test_run_files_resume_and_normalisation(tmp_path, tiny_cache, tiny_config):
    root, out = tiny_cache(tmp_path), tmp_path / "run"
    done = train(tiny_config(root), out)
    assert done["reason"] == "max_steps" and done["step"] == 30
    assert json.loads((out / "done.json").read_text())["step"] == 30
    for name in ("config.json", "env.json", "history.csv", "val.csv", "val_files.csv", "best.pt", "last.pt"):
        assert (out / name).exists(), name
    h = steps(out / "history.csv")
    assert h == sorted(set(h)) and h[-1] == 30
    assert {"step", "wall_s", "loss", "sc", "logmag", "mel", "grad_norm", "lr", "gpu_peak_gb"} <= set(rows(out / "history.csv")[0])
    v = rows(out / "val.csv")
    assert {0, 10, 20, 30} <= set(steps(out / "val.csv"))
    assert {"val_loss", "val_mrstft", "val_logmel", "n_active"} <= set(v[0])
    best = torch.load(out / "best.pt", map_location="cpu", weights_only=False)
    assert {"config", "model", "step", "val_loss"} <= set(best)
    assert best["val_loss"] == pytest.approx(min(float(r["val_loss"]) for r in v), rel=1e-5)

    lat = torch.load(root / "toy" / "train_dataset.pt", weights_only=True)["latent"].float()
    torch.testing.assert_close(best["model"]["mean"], lat.mean((0, 2)), atol=1e-4, rtol=0)
    torch.testing.assert_close(best["model"]["std"], lat.std((0, 2)), rtol=0.05, atol=1e-6)

    done = train(tiny_config(root, max_steps=40), out, resume=True)
    assert done["reason"] == "max_steps" and done["step"] == 40
    h2 = steps(out / "history.csv")
    assert h2 == sorted(set(h2)) and h2[:len(h)] == h and h2[-1] == 40
    assert max(steps(out / "val.csv")) == 40


def test_stop_file(tmp_path, tiny_cache, tiny_config):
    out = tmp_path / "run"
    out.mkdir()
    (out / "STOP").touch()
    done = train(tiny_config(tiny_cache(tmp_path)), out)
    assert done["reason"] == "stop_file" and done["step"] < 30
    assert json.loads((out / "done.json").read_text())["reason"] == "stop_file"


def test_teacher_target(tmp_path, tiny_cache, tiny_config):
    root = tiny_cache(tmp_path)
    config = tiny_config(root, max_steps=2, eval_every=2, log_every=1, lr=0.0)
    train(config, tmp_path / "real")
    config["data"]["target"] = "teacher"
    with pytest.raises(Exception):                                   # no teacher files yet
        train(config, tmp_path / "missing")
    for split in ("train", "val"):
        cache = AtomCache(root / "toy" / f"{split}_dataset.pt")
        items = torch.arange(len(cache))
        _, y = cache.batch(items)
        torch.save({"item": items, "audio": (0.25 * y).half(), "seed": 0},
                   root / "toy" / f"{split}_dataset_teacher0.pt")
    train(config, tmp_path / "teacher")
    a, b = rows(tmp_path / "real" / "val.csv")[0], rows(tmp_path / "teacher" / "val.csv")[0]
    assert float(a["val_mrstft"]) == pytest.approx(float(b["val_mrstft"]), rel=1e-5)     # always against real audio
    assert abs(float(a["val_loss"]) - float(b["val_loss"])) > 0.05                       # against the arm's target


def test_validation_skips_silent_atoms(tmp_path, tiny_cache, tiny_config):
    root, out = tiny_cache(tmp_path, silent=True), tmp_path / "run"
    config = tiny_config(root, max_steps=10, eval_every=10, lr=0.0)
    train(config, out)
    cache = AtomCache(root / "toy" / "val_dataset.pt")
    z, y = cache.batch(torch.arange(len(cache)))
    active = y.pow(2).mean(-1).sqrt() >= 1e-3
    assert 0 < int(active.sum()) < len(cache)
    last = rows(out / "val.csv")[-1]
    assert int(float(last["n_active"])) == int(active.sum())
    assert {Path(r["file"]).name for r in rows(out / "val_files.csv")} == {"a.wav", "b.wav"}
    ckpt = torch.load(out / "last.pt", map_location="cpu", weights_only=False)
    model = build_model(ckpt["config"]["model"]).eval()
    model.load_state_dict(ckpt["model"])
    with torch.no_grad():
        want = mr_stft_distance(model(z[active]), y[active]).mean().item()
    assert float(last["val_mrstft"]) == pytest.approx(want, rel=1e-3)


def test_overfits_four_items(tmp_path, tiny_cache, tiny_config):
    config = tiny_config(tiny_cache(tmp_path), max_steps=300, eval_every=300, log_every=1, lr=1e-2)
    config["data"]["subset"] = 4
    train(config, tmp_path / "run")
    loss = [float(r["loss"]) for r in rows(tmp_path / "run" / "history.csv")]
    assert np.mean(loss[-10:]) < 0.5 * loss[0]


def test_queue(tmp_path):
    q, log = tmp_path / "queue.txt", tmp_path / "log.txt"
    lines = [f'{sys.executable} -c "import sys; sys.exit(3)"',
             f"echo two >> {log} && echo 'echo three >> {log}' >> {q}"]            # appends a line while running
    q.write_text("# a comment\n\n" + "\n".join(lines) + "\n")
    cmd = [sys.executable, "-m", "SCAPES.models.decoder_surrogates.training.queue", "--file", str(q)]
    subprocess.run(cmd, cwd=REPO, check=True, timeout=120)
    assert log.read_text().split() == ["two", "three"]
    status = rows(str(q) + ".status.csv")
    assert [int(r["returncode"]) for r in status] == [3, 0, 0]
    assert [r["command"] for r in status] == lines + [f"echo three >> {log}"]
    subprocess.run(cmd, cwd=REPO, check=True, timeout=120)                         # finished lines are not run again
    assert log.read_text().split() == ["two", "three"] and len(rows(str(q) + ".status.csv")) == 3
