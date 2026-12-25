"""The model, its inverse STFT, the runtime decoder and the join window."""
import math

import pytest
import torch

from SCAPES.inference.render import ola_render
from SCAPES.models.decoder_surrogates.codec import SurrogateCodec
from SCAPES.models.decoder_surrogates.eval.standalone import check
from SCAPES.models.decoder_surrogates.export import export_decoder
from SCAPES.models.decoder_surrogates.geometry import AtomSpec
from SCAPES.models.decoder_surrogates.heads.istft_head import istft_same, stft_same
from SCAPES.models.decoder_surrogates.m2l_surrogate import SurrogateConfig, build_model
from SCAPES.models.decoder_surrogates.window import compensation

SMALL = {"dim": 32, "depth": 2}


def n_params(m):
    return sum(p.numel() for p in m.parameters())


@pytest.mark.parametrize("n_fft, hop", [(2048, 512), (1024, 256)])
def test_istft_round_trip(n_fft, hop):
    y = 0.1 * torch.randn(2, 32 * hop, generator=torch.Generator().manual_seed(0))
    S = stft_same(y, n_fft, hop)
    assert S.shape == (2, n_fft // 2 + 1, 32)
    pad = (n_fft - hop) // 2                                   # the convention itself, written out
    frames = torch.nn.functional.pad(y, (pad, pad)).unfold(-1, n_fft, hop)
    ref = torch.fft.rfft(frames * torch.hann_window(n_fft), dim=-1).transpose(1, 2)
    torch.testing.assert_close(S, ref, atol=1e-3, rtol=0)
    torch.testing.assert_close(istft_same(S, n_fft, hop), y, atol=1e-4, rtol=0)


@pytest.mark.parametrize("n", [1, 2, 5])
@pytest.mark.parametrize("context", [True, False])
def test_shapes(n, context):
    spec = AtomSpec(new_latents=n)
    model = build_model(dict(SMALL, new_latents=n, context=context)).eval()
    with torch.no_grad():
        y = model(torch.randn(3, 64, spec.atom_latents))
    assert y.shape == (3, spec.audible_samples) and y.dtype == torch.float32 and torch.isfinite(y).all()


def test_sizes_and_hop_256():
    assert 8e6 <= n_params(build_model(SurrogateConfig())) <= 12e6
    assert n_params(build_model(dict(dim=512, depth=10))) <= 21e6
    model = build_model(dict(SMALL, n_fft=1024, hop=256)).eval()
    with torch.no_grad():
        y, S = model(torch.randn(2, 64, 8), return_spec=True)
    assert y.shape == (2, 16384) and S.shape == (2, 513, 64)


def test_return_spec_and_normalisation():
    torch.manual_seed(0)
    model = build_model(SMALL).eval()
    z = torch.randn(2, 64, 8)
    with torch.no_grad():
        y = model(z)
        y2, S = model(z, return_spec=True)
        assert S.shape == (2, 1025, 32) and S.is_complex()
        torch.testing.assert_close(y2, y)
        mean, std = torch.linspace(-1, 1, 64), torch.linspace(0.5, 2, 64)
        model.set_normalisation(mean, std)
        shifted = model(z * std[None, :, None] + mean[None, :, None])
    torch.testing.assert_close(shifted, y, atol=1e-5, rtol=0)


def test_context_latents():
    torch.manual_seed(0)
    z = torch.randn(1, 64, 8)
    other = z.clone()
    other[..., :4] += 5 * torch.randn(1, 64, 4)                # only the zeroed latents change
    for context in (True, False):
        model = build_model(dict(SMALL, context=context)).eval()
        with torch.no_grad():
            diff = (model(z) - model(other)).abs().max().item()
        assert diff > 1e-6 if context else diff == 0.0


def test_channels_are_independent():
    torch.manual_seed(0)
    model = build_model(SMALL).eval()
    z = torch.randn(2, 128, 8)
    other = z.clone()
    other[:, 64:] = torch.randn(2, 64, 8)
    with torch.no_grad():
        y, y2 = model.decode_stereo(z), model.decode_stereo(other)
        assert y.shape == (2, 2, 16384)
        torch.testing.assert_close(y[:, 0], model(z[:, :64]), atol=1e-6, rtol=0)
        torch.testing.assert_close(y[:, 1], model(z[:, 64:]), atol=1e-6, rtol=0)
    torch.testing.assert_close(y2[:, 0], y[:, 0], atol=1e-6, rtol=0)
    assert (y2[:, 1] - y[:, 1]).abs().max() > 1e-5


def test_export_and_codec(tmp_path, tiny_decoder):
    path, model, ckpt = tiny_decoder(tmp_path)
    d = torch.load(path, map_location="cpu", weights_only=True)
    assert d["format"] == "scapes-surrogate-v1" and d["config"]["dim"] == 32
    meta = d["meta"]
    assert (meta["codec"], meta["sample_rate"], meta["new_latents"], meta["window"], meta["step"], meta["trained_on"]) \
        == ("music2latent", 44100, 2, "linear", 5, "toy")
    assert isinstance(meta["git_commit"], str)

    codec = SurrogateCodec(path, device="cpu")
    assert codec.spec == AtomSpec() and codec.meta["window"] == "linear"
    z = torch.randn(2, 128, 8)
    y = codec.decode(z, None, 0)
    assert y.shape == (2, 2, 32768) and y.dtype == torch.float32
    assert torch.count_nonzero(y[..., :16384]) == 0
    with torch.no_grad():
        want = compensation(AtomSpec(), "linear") * model.decode_stereo(z).clamp(-1, 1)
    torch.testing.assert_close(y[..., 16384:], want, atol=1e-6, rtol=0)
    assert torch.equal(codec.decode(z, scale=None, seed=7), y)
    other = codec.decode(torch.randn(1, 128, 6))                          # the shared families also decode the 10 Hz atom length
    assert other.shape[:2] == (1, 2) and torch.isfinite(other).all()
    with pytest.raises(ValueError):
        codec.decode(torch.randn(1, 128, 3))                              # a length that is not an atom length

    export_decoder(ckpt, path, window="equal_power")                     # our own file may be replaced
    assert SurrogateCodec(path).meta["window"] == "equal_power"
    foreign = tmp_path / "foreign.pt"
    torch.save({"weights": torch.ones(3)}, foreign)
    before = foreign.read_bytes()
    with pytest.raises(FileExistsError):
        export_decoder(ckpt, foreign)
    assert foreign.read_bytes() == before
    with pytest.raises(ValueError):
        SurrogateCodec(foreign)


@pytest.mark.parametrize("n", [1, 2, 5])
def test_join_windows(n):
    spec = AtomSpec(new_latents=n)
    C, H, X, M = spec.atom_samples, spec.hop_samples, spec.crossfade_samples, spec.audible_samples
    assert torch.equal(compensation(spec, "equal_power"), torch.ones(M))
    peaks = {}
    for window in ("linear", "equal_power"):
        atom = torch.zeros(2, C)
        atom[:, C - M:] = compensation(spec, window)
        out = ola_render([atom] * 3, spec)
        inner = out[:, C - M + X:2 * H + C - X]                 # past the first fade-in, before the last fade-out
        assert inner.shape[-1] > 0
        peaks[window] = inner.max().item()
        if window == "linear":
            torch.testing.assert_close(inner, torch.ones_like(inner), atol=1e-4, rtol=0)
    assert peaks["equal_power"] >= 1.40 and peaks["equal_power"] <= math.sqrt(2) + 1e-4


def test_standalone_without_codec_packages(tmp_path, tiny_decoder):
    path, _, _ = tiny_decoder(tmp_path)
    result = check(path)
    assert result["ok"] is True and result["forbidden_imported"] == []
