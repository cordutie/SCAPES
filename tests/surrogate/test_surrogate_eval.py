"""Metrics against known values and a reference implementation; teacher targets on the right rows."""
import math

import numpy as np
import pytest
import torch

from SCAPES.models.decoder_surrogates.data.cache import AtomCache
from SCAPES.models.decoder_surrogates.data.teacher import save_teacher, teacher_targets
from SCAPES.models.decoder_surrogates.eval.joins import join_profile
from SCAPES.models.decoder_surrogates.eval.kad import kad, mmd2
from SCAPES.models.decoder_surrogates.eval.metrics import (active_mask, block_bootstrap, log_mel_distance,
                                                           mr_stft_distance, si_sdr)


def noise(*shape, seed=0):
    return torch.randn(*shape, generator=torch.Generator().manual_seed(seed))


def test_spectral_distances():
    y = 0.2 * noise(5, 16384)
    torch.testing.assert_close(mr_stft_distance(y, y), torch.zeros(5), atol=1e-6, rtol=0)
    torch.testing.assert_close(log_mel_distance(y, y), torch.zeros(5), atol=1e-6, rtol=0)
    torch.testing.assert_close(mr_stft_distance(2 * y, y), torch.full((5,), 1 + math.log(2)), rtol=1e-3, atol=0)
    torch.testing.assert_close(mr_stft_distance(y, 2 * y), torch.full((5,), 0.5 + math.log(2)), rtol=1e-3, atol=0)
    torch.testing.assert_close(log_mel_distance(2 * y, y), torch.full((5,), math.log(2)), rtol=1e-3, atol=0)


def test_si_sdr_and_active_mask():
    ref = noise(3, 16384)
    ref = ref - ref.mean(-1, keepdim=True)
    e = noise(3, 16384, seed=1)
    e = e - e.mean(-1, keepdim=True)
    e = e - (e * ref).sum(-1, keepdim=True) / ref.pow(2).sum(-1, keepdim=True) * ref       # orthogonal to ref
    e = e * (0.1 * ref.pow(2).sum(-1, keepdim=True) / e.pow(2).sum(-1, keepdim=True)).sqrt()
    torch.testing.assert_close(si_sdr(ref + e, ref), torch.full((3,), 10.0), atol=0.05, rtol=0)
    torch.testing.assert_close(si_sdr(3 * (ref + e) + 0.5, ref), torch.full((3,), 10.0), atol=0.05, rtol=0)
    assert (si_sdr(2 * ref, ref) > 60).all()
    x = torch.stack([0.2 * noise(16384), torch.zeros(16384), torch.full((16384,), 5e-4), torch.full((16384,), 2e-3)])
    assert active_mask(x).tolist() == [True, False, False, True]


def test_block_bootstrap():
    c = block_bootstrap(np.full(20, 3.0), np.arange(20) % 4)
    assert (c["mean"], c["lo"], c["hi"]) == pytest.approx((3.0, 3.0, 3.0))
    # two files, all of one 0 and all of the other 1: resampling files (not items) spans the whole range
    r = block_bootstrap(np.repeat([0.0, 1.0], 50), np.repeat([0, 1], 50))
    assert r["mean"] == pytest.approx(0.5) and r["lo"] == pytest.approx(0.0) and r["hi"] == pytest.approx(1.0)


def loop_mmd2(x, y, s):
    def mean_k(a, b):
        return sum(math.exp(-float(((p - q) ** 2).sum()) / (2 * s * s)) for p in a for q in b) / (len(a) * len(b))
    return mean_k(x, x) + mean_k(y, y) - 2 * mean_k(x, y)


def test_mmd_and_kad():
    x = noise(7, 3).double()
    y = noise(9, 3, seed=1).double() + 0.5
    off = sorted(float((x[i] - x[j]).norm()) for i in range(7) for j in range(i + 1, 7))      # 21 distances
    median = off[10]
    assert mmd2(x, y) == pytest.approx(loop_mmd2(x, y, median), abs=1e-6)
    assert mmd2(x, y, bandwidth=2.0) == pytest.approx(loop_mmd2(x, y, 2.0), abs=1e-6)
    assert kad(x, y) == pytest.approx(1000 * mmd2(x, y), rel=1e-6)
    for m in (3, 7, 40):
        a = noise(m, 8, seed=m).double()
        assert mmd2(a, a.clone()) == pytest.approx(0.0, abs=1e-6)                   # identical sets
        assert mmd2(a, noise(m, 8, seed=m + 100).double()) >= -1e-9
    ref, same = noise(200, 8, seed=2).double(), noise(200, 8, seed=3).double()
    assert mmd2(ref, same + 2.0) > 10 * mmd2(ref, same)


def test_join_profile():
    hop = 8192
    ref = noise(2, 20 * hop)
    level, ripple = join_profile(ref, ref, hop, bins=16)
    assert len(level) == 16 and float(ripple) == pytest.approx(0.0, abs=1e-5)
    gain = torch.ones(hop)
    gain[:hop // 2] = math.sqrt(2)
    level, ripple = join_profile(ref * gain.repeat(20), ref, hop, bins=16)
    torch.testing.assert_close(torch.as_tensor(level).float(),
                               torch.tensor([10 * math.log10(2)] * 8 + [0.0] * 8), atol=1e-4, rtol=0)
    assert float(ripple) == pytest.approx(10 * math.log10(2), abs=1e-4)


def test_teacher_uses_the_stereo_rows(tmp_path, tiny_cache):
    root = tiny_cache(tmp_path)
    path = root / "toy" / "train_dataset.pt"
    cache = AtomCache(path)
    d = torch.load(path, weights_only=True)
    ramp = 2 * torch.arange(32768) / 32768
    seeds = []

    def decode_fn(z, seed):                      # marks the row, the latent on that row and the sample position
        seeds.append(seed)
        tag = torch.stack([z[:, 0, -1], z[:, 64, -1]], dim=1)
        return ramp + 10 * torch.arange(2.0)[None, :, None] + tag[:, :, None]

    per_stream = int((d["stream"] == 0).sum())
    right, mono, left = per_stream + 2, 2 * per_stream + 1, 4          # a.wav channel 1, b.wav, a.wav channel 0
    items = torch.tensor([right, mono, left])
    out = teacher_targets(decode_fn, cache, items, seed=0, batch=2)
    assert out.shape == (3, 16384) and out.dtype == torch.float16 and set(seeds) == {0}
    for got, item, row in zip(out.float(), items.tolist(), (1, 0, 0)):
        want = ramp[-16384:] + 10 * row + d["latent"][item, 0, -1].float()
        torch.testing.assert_close(got, want, atol=0.02, rtol=0)

    p = save_teacher(path, items, out, seed=0)
    q = save_teacher(path, items, out, seed=1, tag="_eval")
    assert (p.name, q.name) == ("train_dataset_teacher0.pt", "train_dataset_teacher1_eval.pt")
    t = torch.load(p, weights_only=True)
    assert torch.equal(t["item"], items) and torch.equal(t["audio"], out) and t["seed"] == 0
