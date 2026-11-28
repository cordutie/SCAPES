"""The surrogate network: music2latent latents of one atom in, the audible samples of one channel out.
Families: convnext and resnet (1-D blocks, inverse STFT head); m2lunet and m2lmini (2-D, the codec's representation)."""
from dataclasses import dataclass

import torch
import torch.nn as nn

from .blocks.convnext import ConvNeXtBlock
from .blocks.m2lmini import M2LMini
from .blocks.m2lunet import M2LUNet
from .blocks.resnet import ResBlock
from .geometry import AtomSpec, LATENT_DIM, LATENT_SAMPLES
from .heads.compressed_head import representation_to_wave
from .heads.istft_head import ISTFTHead

SEQUENCE = {"convnext": lambda d, depth, i: ConvNeXtBlock(d, depth), "resnet": lambda d, depth, i: ResBlock(d, i)}
PICTURE = {"m2lunet": M2LUNet, "m2lmini": M2LMini}        # `dim` is the base width; depth, n_fft and hop are unused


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
        if cfg.family in PICTURE:
            self.net = PICTURE[cfg.family](d, noise=True) if cfg.noise else PICTURE[cfg.family](d)
            return
        block = SEQUENCE[cfg.family]
        self.r = LATENT_SAMPLES // cfg.hop                                  # STFT frames per latent
        self.inp = nn.Conv1d(LATENT_DIM, d, kernel_size=7, padding=3)
        self.latent_block = block(d, cfg.depth, 0)
        self.up = nn.Linear(d, self.r * d)                                  # latent rate to frame rate
        self.up_norm = nn.LayerNorm(d)
        self.blocks = nn.ModuleList([block(d, cfg.depth, i) for i in range(cfg.depth)])
        if cfg.noise:
            if cfg.hop != 512:
                raise ValueError("the noise input needs hop 512")
            self.noise_in = nn.Conv1d(2 * NOISE_BINS, d, kernel_size=1)
        self.out_norm = nn.LayerNorm(d)
        self.head = ISTFTHead(d, cfg.n_fft, cfg.hop)
        self.apply(init_weights)

    # latent statistics per channel, used to standardise the raw latents inside forward
    def set_normalisation(self, mean, std):
        self.mean.copy_(torch.as_tensor(mean, dtype=self.mean.dtype))
        self.std.copy_(torch.as_tensor(std, dtype=self.std.dtype))

    # z [B, 64, A] raw latents -> audible samples [B, M]; with return_spec also the audible frames of S
    def forward(self, z, return_spec=False, noise=None):
        M = self.spec.audible_samples
        x = (z - self.mean[None, :, None]) / self.std[None, :, None]
        if not self.cfg.context:
            x = x[..., 4:]                                                  # only the new latents (all audible)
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
        if self.cfg.noise:
            if noise is None:
                raise ValueError("this model needs the noise input")
            n = noise.flatten(1, 2)                                         # [B, 2048, 8 * atom latents]
            h = h + self.noise_in(n[..., -h.shape[-1]:])
        for block in self.blocks:
            h = block(h)
        h = self.out_norm(h.transpose(1, 2)).transpose(1, 2)
        wave, S = self.head(h)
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
    if isinstance(cfg, dict):
        cfg = SurrogateConfig(**cfg)
    if cfg.noise and cfg.family == "m2lmini":
        raise ValueError(f"family {cfg.family!r} has no noise input")
    if cfg.family in PICTURE:
        return M2LSurrogate(cfg).to(memory_format=torch.channels_last)     # faster 2-D convolutions on a CPU
    if cfg.family not in SEQUENCE:
        raise ValueError(f"unknown family {cfg.family!r}")
    return M2LSurrogate(cfg)
