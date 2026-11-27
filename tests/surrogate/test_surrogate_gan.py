"""The adversarial losses, the discriminators and the second training stage. CPU."""
import csv

import pytest
import torch

from SCAPES.models.decoder_surrogates.discriminators.mpd import MultiPeriodDiscriminator
from SCAPES.models.decoder_surrogates.discriminators.mrd import MultiResolutionDiscriminator
from SCAPES.models.decoder_surrogates.losses.adversarial import (discriminator_adv, discriminator_total,
                                                                 feature_matching, generator_adv, generator_total)
from SCAPES.models.decoder_surrogates.training.train import train


def test_hinge_and_weights():
    zeros = [torch.zeros(2, 7) for _ in range(3)]
    assert float(discriminator_adv(zeros, zeros)) == pytest.approx(2.0)
    assert float(generator_adv(zeros)) == pytest.approx(1.0)
    real, fake = [torch.full((2, 5), 2.0)] * 3, [torch.full((2, 5), -3.0)] * 3
    assert float(discriminator_adv(real, fake)) == pytest.approx(0.0)
    assert float(discriminator_adv(fake, real)) == pytest.approx(7.0)          # relu(1+3) + relu(1+2)
    assert float(generator_adv(fake)) == pytest.approx(4.0)
    a = [[torch.zeros(2, 3, 4) for _ in range(4)] for _ in range(3)]
    b = [[torch.full((2, 3, 4), 0.5) for _ in range(4)] for _ in range(3)]
    assert float(feature_matching(a, b)) == pytest.approx(2.0)                 # c * L, averaged over the K members
    assert float(discriminator_total(2.0, 3.0)) == pytest.approx(2.3)
    assert float(generator_total(1.0, 2.0, 3.0, 4.0, 5.0, 6.0)) == pytest.approx(56.0)


@pytest.mark.parametrize("cls, K", [(MultiPeriodDiscriminator, 5), (MultiResolutionDiscriminator, 3)])
def test_discriminators(cls, K):
    torch.manual_seed(0)
    y = (0.1 * torch.randn(2, 16384)).requires_grad_(True)
    logits, feats = cls()(y)
    assert len(logits) == K == len(feats) and all(len(f) >= 4 for f in feats)
    assert all(l.shape[0] == 2 and torch.isfinite(l).all() for l in logits)
    sum(l.mean() for l in logits).backward()
    assert torch.isfinite(y.grad).all() and y.grad.abs().sum() > 0


def tensors(obj, prefix=""):
    if torch.is_tensor(obj):
        return {prefix: obj}
    out = {}
    for k, v in obj.items():
        out.update(tensors(v, f"{prefix}.{k}"))
    return out


def test_adversarial_stage(tmp_path, tiny_cache, tiny_config):
    root = tiny_cache(tmp_path)
    train(tiny_config(root, max_steps=10), tmp_path / "spec")
    start = tmp_path / "spec" / "best.pt"
    gan = dict(stage="gan", batch=2, lr=2e-4, max_steps=3, eval_every=1, log_every=1)
    with pytest.raises(ValueError):                              # no discriminators in a spectral checkpoint
        train(tiny_config(root, **gan), tmp_path / "bad", init=start)
    done = train(tiny_config(root, new_discriminators=True, **gan), tmp_path / "gan", init=start)
    assert done["reason"] == "max_steps" and done["step"] == 3
    with open(tmp_path / "gan" / "history.csv") as f:
        history = list(csv.DictReader(f))
    assert all(float(r["d_loss"]) > 0 and float(r["g_adv"]) == float(r["g_adv"]) for r in history)
    last = torch.load(tmp_path / "gan" / "last.pt", map_location="cpu", weights_only=False)
    best = torch.load(tmp_path / "gan" / "best.pt", map_location="cpu", weights_only=False)
    assert "discriminators" in last and "discriminators" in best and best["step"] > 0

    gan.update(lr=0.0, max_steps=1)
    train(tiny_config(root, **gan), tmp_path / "next", init=tmp_path / "gan" / "last.pt")
    after = torch.load(tmp_path / "next" / "last.pt", map_location="cpu", weights_only=False)
    a, b = tensors(last["discriminators"]), tensors(after["discriminators"])
    assert a.keys() == b.keys() and len(a) > 0
    for k in a:                                                  # loaded, and with lr 0 unchanged
        torch.testing.assert_close(b[k], a[k], atol=1e-7, rtol=0)
