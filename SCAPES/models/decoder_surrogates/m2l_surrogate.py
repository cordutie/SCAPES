"""The surrogate network: music2latent latents of one atom in, the audible samples of one channel out.
Families: convnext and resnet (1-D blocks, inverse STFT head); m2lunet and m2lmini (2-D, the codec's representation);
hybrids of the ConvNeXt with 2-D layers that read the start noise: conv_unet (A, a small UNet corrects its output),
conv_flat (B, flat convolutions correct it) and conv_head2d (C, a 2-D head replaces the inverse STFT head);
m2lsmall, music2latent's own decoder narrowed down, a consistency model (training/consistency.py), and m2lthin, the same
with only light layers at the full resolution."""
from dataclasses import dataclass

import torch
import torch.nn as nn

from .blocks.convnext import ConvNeXtBlock
from .blocks.m2l_small import M2LSmall, SIGMA_MAX
from .blocks.m2l_thin import M2LThin
from .blocks.m2lmini import M2LMini
from .blocks.m2lunet import M2LUNet
from .blocks.refine_flat import RefineFlat
from .blocks.refine_unet import RefineUNet
from .blocks.resnet import ResBlock
from .geometry import AtomSpec, LATENT_DIM, LATENT_SAMPLES
from .heads.compressed_head import representation_to_wave, wave_to_representation
from .heads.istft_head import ISTFTHead
from .heads.spectral2d_head import Spectral2DHead
from .ss_surrogate import FAMILIES as SS_FAMILIES, SSConfig, SSSurrogate

SEQUENCE = {"convnext": lambda d, depth, i: ConvNeXtBlock(d, depth), "resnet": lambda d, depth, i: ResBlock(d, i)}
PICTURE = {"m2lunet": M2LUNet, "m2lmini": M2LMini, "m2lsmall": M2LSmall, "m2lthin": M2LThin}   # `dim` is the base width; depth, n_fft and hop are unused
REFINERS = {"conv_unet": RefineUNet, "conv_flat": RefineFlat}   # the ConvNeXt, then a correction in 2-D
CONSISTENCY = ("m2lsmall", "m2lthin")                           # take a noise level; one step from the largest
HYBRIDS = (*REFINERS, "conv_head2d")                            # `dim` and `depth` are the ConvNeXt's
TAIL_MARGIN = 8                                                 # frames before the audible ones that the 2-D layers see


@dataclass
class SurrogateConfig:
    family: str = "convnext"
    dim: int = 384
    depth: int = 8
    n_fft: int = 2048
    hop: int = 512
    context: bool = True
    new_latents: int = 2
    noise: bool = False                  # also reads the start noise of the stock decoder


NOISE_BINS = 1024                        # the noise: [B, 2, 1024, 8A] unit normal, one column per frame of hop 512


# weights: trunc-normal with std 0.02 for linear and conv layers, zero biases
def init_weights(module):
    if isinstance(module, (nn.Linear, nn.Conv1d)):
        nn.init.trunc_normal_(module.weight, std=0.02)
        if module.bias is not None:
            nn.init.zeros_(module.bias)


class M2LSurrogate(nn.Module):
    def __init__(self, cfg: SurrogateConfig):
        super().__init__()
        self.cfg = cfg
        self.spec = AtomSpec(new_latents=cfg.new_latents)
        self.register_buffer("mean", torch.zeros(LATENT_DIM))
        self.register_buffer("std", torch.ones(LATENT_DIM))
        d = cfg.dim
        if cfg.family in CONSISTENCY:
            if not cfg.noise:
                raise ValueError(f"{cfg.family} needs the noise input")
            self.net = PICTURE[cfg.family](d)
            return
        if cfg.family in PICTURE:
            self.net = PICTURE[cfg.family](d, noise=True) if cfg.noise else PICTURE[cfg.family](d)
            return
        hybrid = cfg.family in HYBRIDS
        if hybrid and not (cfg.noise and cfg.hop == 512):
            raise ValueError("a hybrid needs the noise input and hop 512")
        block = SEQUENCE["convnext" if hybrid else cfg.family]
        self.r = LATENT_SAMPLES // cfg.hop                                  # STFT frames per latent
        self.inp = nn.Conv1d(LATENT_DIM, d, kernel_size=7, padding=3)
        self.latent_block = block(d, cfg.depth, 0)
        self.up = nn.Linear(d, self.r * d)                                  # latent rate to frame rate
        self.up_norm = nn.LayerNorm(d)
        self.blocks = nn.ModuleList([block(d, cfg.depth, i) for i in range(cfg.depth)])
        if cfg.noise and not hybrid:
            if cfg.hop != 512:
                raise ValueError("the noise input needs hop 512")
            self.noise_in = nn.Conv1d(2 * NOISE_BINS, d, kernel_size=1)
        self.out_norm = nn.LayerNorm(d)
        if cfg.family != "conv_head2d":
            self.head = ISTFTHead(d, cfg.n_fft, cfg.hop)
        self.apply(init_weights)
        if cfg.family in REFINERS:                                          # after apply: keeps their own init
            self.refiner = REFINERS[cfg.family]()
        if cfg.family == "conv_head2d":
            self.head2d = Spectral2DHead(d)

    # latent statistics per channel, used to standardise the raw latents inside forward
    def set_normalisation(self, mean, std):
        self.mean.copy_(torch.as_tensor(mean, dtype=self.mean.dtype))
        self.std.copy_(torch.as_tensor(std, dtype=self.std.dtype))

    # z [B, 64, A] raw latents -> audible samples [B, M]; with return_spec also the audible frames of S
    # The atom may be longer or shorter than the one of the model's spec (another conditioning rate): every latent after
    # the 4 overlapped ones is audible.
    def forward(self, z, return_spec=False, noise=None):
        M = (z.shape[-1] - self.spec.overlapped_latents) * LATENT_SAMPLES
        x = (z - self.mean[None, :, None]) / self.std[None, :, None]
        if not self.cfg.context:
            x = x[..., 4:]                                                  # only the new latents (all audible)
        if self.cfg.family in CONSISTENCY:
            if noise is None or return_spec:
                raise ValueError(f"{self.cfg.family} needs the noise input and has no spectrum to return")
            start = noise[..., -8 * x.shape[-1]:] * SIGMA_MAX                 # one step from the largest noise level
            return representation_to_wave(self.net(x, start, start.new_full((len(x),), SIGMA_MAX)))[..., -M:]
        if self.cfg.family in PICTURE:
            if return_spec:
                raise ValueError(f"{self.cfg.family} has no spectrum to return")
            if not self.cfg.noise:
                return representation_to_wave(self.net(x))[..., -M:]
            if noise is None:
                raise ValueError("this model needs the noise input")
            return representation_to_wave(self.net(x, noise[..., -8 * x.shape[-1]:]))[..., -M:]
        h = self.latent_block(self.inp(x))                                  # [B, d, A]
        B, d, A = h.shape
        h = self.up(h.transpose(1, 2)).reshape(B, A * self.r, d)           # [B, F, d]
        h = self.up_norm(h).transpose(1, 2)                                 # [B, d, F]
        hybrid = self.cfg.family in HYBRIDS
        if hybrid and (noise is None or return_spec):
            raise ValueError("a hybrid needs the noise input and has no spectrum to return")
        if self.cfg.noise and not hybrid:
            if noise is None:
                raise ValueError("this model needs the noise input")
            n = noise.flatten(1, 2)                                         # [B, 2048, 8 * atom latents]
            h = h + self.noise_in(n[..., -h.shape[-1]:])
        for block in self.blocks:
            h = block(h)
        h = self.out_norm(h.transpose(1, 2)).transpose(1, 2)
        K = min(M // self.cfg.hop + TAIL_MARGIN, h.shape[-1])              # frames the 2-D layers work on
        if self.cfg.family == "conv_head2d":
            tail = noise[..., -h.shape[-1]:][..., -K:]
            return representation_to_wave(self.head2d(h[..., -K:], tail))[..., -M:]
        wave, S = self.head(h)
        if self.cfg.family in REFINERS:
            rough = wave_to_representation(wave[..., -K * self.cfg.hop:])
            tail = noise[..., -h.shape[-1]:][..., -K:]
            x = torch.cat([rough, tail], dim=1).contiguous(memory_format=torch.channels_last)
            return representation_to_wave(rough + self.refiner(x))[..., -M:]
        wave = wave[..., -M:]
        if return_spec:
            frames = M // self.cfg.hop
            return wave, S[..., -frames:]
        return wave

    # z [B, 128, A]: the two channels, each through the same network -> [B, 2, M]
    # noise (models with a noise input): [2B, 2, 1024, 8A], rows in the order left, right of item 0, then of item 1...
    def decode_stereo(self, z, noise=None):
        n = (None, None) if noise is None else (noise[0::2], noise[1::2])
        return torch.stack([self.forward(z[:, :LATENT_DIM], noise=n[0]),
                            self.forward(z[:, LATENT_DIM:], noise=n[1])], dim=1)


# a model from a SurrogateConfig or a dict (which may give only some of its fields)
def build_model(cfg) -> M2LSurrogate:
    family = cfg.get("family") if isinstance(cfg, dict) else cfg.family
    if family in SS_FAMILIES:                       # the SpectroStream surrogate (fields of a shared config are dropped)
        if isinstance(cfg, dict):
            cfg = SSConfig(**{k: v for k, v in cfg.items() if k in SSConfig.__dataclass_fields__})
        return SSSurrogate(cfg)
    if isinstance(cfg, dict):
        cfg = SurrogateConfig(**cfg)
    if cfg.noise and cfg.family == "m2lmini":
        raise ValueError(f"family {cfg.family!r} has no noise input")
    if cfg.family in PICTURE:
        return M2LSurrogate(cfg).to(memory_format=torch.channels_last)     # faster 2-D convolutions on a CPU
    if cfg.family not in SEQUENCE and cfg.family not in HYBRIDS:
        raise ValueError(f"unknown family {cfg.family!r}")
    return M2LSurrogate(cfg)
