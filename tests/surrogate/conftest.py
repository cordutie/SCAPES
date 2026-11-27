"""Shared pieces of the surrogate tests: synthetic audio, a fake encoder, a tiny cache and a tiny training config.
CPU, no codec weights. Run from the repository root: python -m pytest tests/surrogate -q"""
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

SR = 44100


# encode_fn(x [B, 2, C]) -> [B, 128, A]: every latent row of channel c at time t holds the mean of block t of that
# channel, so a wrong pairing, channel order or offset shows in the values
def _fake_encode(x):
    B, two, C = x.shape
    assert two == 2 and C % 4096 == 0
    A = C // 4096
    means = x.float().reshape(B, 2, A, 4096).mean(-1)
    return means[:, :, None, :].expand(B, 2, 64, A).reshape(B, 128, A).contiguous()


# audio [channels, N] written as float wav
def _write_wav(path, audio, sr=SR):
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), np.asarray(audio, dtype=np.float32).T, sr, subtype="FLOAT")


# noise on top of a level that jumps every 1500 samples: block means differ from place to place
def _steps(channels, n, seed):
    rng = np.random.default_rng(seed)
    level = np.repeat(rng.uniform(-0.4, 0.4, (channels, n // 1500 + 1)), 1500, axis=1)[:, :n]
    return (level + 0.05 * rng.standard_normal((channels, n))).astype(np.float32)


# a stationary tone with a constant offset (the offset tells the streams apart in the fake latents) and a little noise
def _tone(freq, offset, n):
    t = np.arange(n) / SR
    noise = 0.02 * np.random.default_rng(int(freq)).standard_normal(n)
    return (0.2 * np.sin(2 * np.pi * freq * t) + offset + noise).astype(np.float32)


# cache_root with dataset "toy": a.wav (stereo), b.wav (mono) and, if silent, s.wav (zeros); 10 s each, split in time
def _tiny_cache(tmp_path, silent=False):
    from SCAPES.models.decoder_surrogates.data.cache import build_cache
    data, root, n = tmp_path / "audio", tmp_path / "cache", 10 * SR
    _write_wav(data / "a.wav", np.stack([_tone(220, 0.1, n), _tone(330, -0.1, n)]))
    _write_wav(data / "b.wav", _tone(550, 0.25, n)[None])
    if silent:
        _write_wav(data / "s.wav", np.zeros((1, n), dtype=np.float32))
    for split in ("train", "val"):
        build_cache(data, "toy", split, "dataset", root, split_by="time", encode_fn=_fake_encode)
    return root


def _tiny_config(cache_root, **train):
    base = {"stage": "spectral", "batch": 4, "lr": 2e-3, "betas": [0.8, 0.9], "schedule": "constant", "max_steps": 30,
            "max_minutes": 10, "eval_every": 10, "patience": 100, "lr_patience": 100, "lr_factor": 0.5,
            "min_delta": 0.003, "min_lr": 3e-5, "phase_weight": 0.0, "new_discriminators": False, "seed": 0,
            "log_every": 10, "device": "cpu"}
    base.update(train)
    return {"model": {"family": "convnext", "dim": 32, "depth": 2, "n_fft": 2048, "hop": 512, "context": True,
                      "new_latents": 2},
            "data": {"cache_root": str(cache_root), "dataset": "toy", "mode": "dataset", "target": "real",
                     "subset": None, "switch_step": None, "latent_noise": 0.0, "val_items": 2048},
            "train": base}


# A decoder.pt of an untrained tiny model; returns (path of decoder.pt, the model, path of the checkpoint)
def _tiny_decoder(folder, window="linear"):
    from SCAPES.models.decoder_surrogates.export import export_decoder
    from SCAPES.models.decoder_surrogates.m2l_surrogate import build_model
    torch.manual_seed(0)
    config = _tiny_config("unused")
    model = build_model(config["model"]).eval()
    folder.mkdir(parents=True, exist_ok=True)
    ckpt = folder / "ckpt.pt"
    torch.save({"config": config, "model": model.state_dict(), "step": 5, "val_loss": 1.0}, ckpt)
    out = export_decoder(ckpt, folder / "decoder.pt", window=window, extra_meta={"trained_on": "toy"})
    return Path(out), model, ckpt


@pytest.fixture
def fake_encode():
    return _fake_encode


@pytest.fixture
def write_wav():
    return _write_wav


@pytest.fixture
def steps_audio():
    return _steps


@pytest.fixture
def tiny_cache():
    return _tiny_cache


@pytest.fixture
def tiny_config():
    return _tiny_config


@pytest.fixture
def tiny_decoder():
    return _tiny_decoder
