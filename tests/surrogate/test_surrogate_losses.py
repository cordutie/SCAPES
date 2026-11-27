"""The spectral loss against values that follow from its definition."""
import math

import pytest
import torch

from SCAPES.models.decoder_surrogates.losses.spectral import SpectralLoss


def test_exact_values():
    y = 0.3 * torch.randn(4, 16384, generator=torch.Generator().manual_seed(0))
    loss = SpectralLoss()
    same = loss(y, y)
    assert all(float(same[k]) == pytest.approx(0.0, abs=1e-6) for k in ("sc", "logmag", "mel", "total"))
    twice = loss(2 * y, y)                                     # (prediction, target)
    assert float(twice["sc"]) == pytest.approx(1.0, rel=1e-4)
    assert float(twice["logmag"]) == pytest.approx(math.log(2), rel=1e-4)
    assert float(twice["mel"]) == pytest.approx(math.log(2), rel=1e-4)
    assert float(twice["total"]) == pytest.approx(1 + 2 * math.log(2), rel=1e-4)
    assert float(loss(y, 2 * y)["sc"]) == pytest.approx(0.5, rel=1e-4)       # relative to the target
    assert float(SpectralLoss(mel_weight=0.0)(2 * y, y)["total"]) == pytest.approx(1 + math.log(2), rel=1e-4)


def test_gradient_is_finite_at_silence():
    pred = torch.zeros(2, 16384, requires_grad=True)
    target = 0.1 * torch.randn(2, 16384)
    SpectralLoss()(pred + 1e-3 * torch.randn(2, 16384), target)["total"].backward()
    assert torch.isfinite(pred.grad).all() and pred.grad.abs().sum() > 0
