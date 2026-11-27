"""The other architectures, the codec's own representation (alignment) and the phase loss."""
import math

import pytest
import torch

from SCAPES.models.decoder_surrogates.heads.compressed_head import representation_to_wave
from SCAPES.models.decoder_surrogates.losses.phase import phase_loss
from SCAPES.models.decoder_surrogates.m2l_surrogate import build_model


def test_codec_representation_has_no_shift():
    T = 4
    t = torch.arange(4096 * T + 1536) / 44100
    y = (0.3 * torch.sin(2 * math.pi * 440 * t) + 0.2 * torch.sin(2 * math.pi * 3170 * t + 1)
         + 0.1 * torch.sin(2 * math.pi * 9000 * t))[None]
    # the forward transform of the codec: frame f starts at 512 f, Nyquist dropped, 0.34 |X|^0.65 with the phase kept
    X = torch.stft(y, 2048, 512, 2048, torch.hann_window(2048), center=False, return_complex=True)[:, :1024]
    assert X.shape[-1] == 8 * T
    r = torch.polar(0.34 * X.abs() ** 0.65, X.angle())
    out = representation_to_wave(torch.stack([r.real, r.imag], dim=1))
    assert out.shape == (1, 4096 * T)
    torch.testing.assert_close(out[:, 2048:], y[:, 2048:4096 * T], atol=1e-3, rtol=0)


def test_codec_representation_gradient_at_zero():
    rep = torch.zeros(1, 2, 1024, 16, requires_grad=True)
    representation_to_wave(rep).sum().backward()
    assert torch.isfinite(rep.grad).all()


@pytest.mark.parametrize("cfg", [dict(family="resnet", dim=32, depth=3), dict(family="m2lmini", dim=8)])
@pytest.mark.parametrize("context", [True, False])
def test_families(cfg, context):
    torch.manual_seed(0)
    model = build_model(dict(cfg, context=context))
    y = model(torch.randn(2, 64, 8))
    assert y.shape == (2, 16384) and torch.isfinite(y).all()
    y.pow(2).mean().backward()
    for name, p in model.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name
    assert sum(p.grad.abs().sum() for p in model.parameters()) > 0
    with torch.no_grad():
        assert model.eval().decode_stereo(torch.randn(1, 128, 8)).shape == (1, 2, 16384)


def test_phase_loss():
    g = torch.Generator().manual_seed(0)
    S = torch.complex(torch.randn(2, 100, 20, generator=g), torch.randn(2, 100, 20, generator=g))
    assert float(phase_loss(S, S)) == pytest.approx(-3.0, abs=1e-5)
    assert float(phase_loss(-S, S)) == pytest.approx(-1.0, abs=1e-5)           # constant shift pi: only the phase term
    k = torch.arange(100.0)[None, :, None]
    ramp = torch.polar(torch.ones(2, 100, 20), math.pi * k.expand(2, 100, 20))
    assert float(phase_loss(S * ramp, S)) == pytest.approx(0.0, abs=1e-4)      # phase 0, frequency +1, time -1
