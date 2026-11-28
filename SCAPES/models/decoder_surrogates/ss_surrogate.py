"""The surrogate of the SpectroStream decoder: causal 1-D ConvNeXt on the latents (256 at 25 Hz), then a causal inverse
STFT, stereo, 48 kHz. Its output is delayed by one latent frame (1920 samples) like the codec's streaming decoder: the
sample at position p of its output stands for the audio at p - 1920."""
from dataclasses import dataclass

import torch
import torch.nn as nn

from .blocks.causal_convnext import KERNEL, CausalConvNeXtBlock
from .heads.causal_istft_head import CausalISTFTHead

SS_LATENT_DIM = 256
SS_SAMPLE_RATE = 48000
SS_HOP = 1920                      # samples of one latent frame
SS_LATENCY = 1920
STFT_HOP = 480                     # 4 STFT frames per latent
FAMILIES = ("ss_convnext",)
SIZES = {"S": (256, 6), "M": (384, 8), "L": (512, 10)}          # (dim, depth)


@dataclass
class SSConfig:
    family: str = "ss_convnext"
    dim: int = 384
    depth: int = 8
    n_fft: int = 1920
    warmup: int = 26               # training: latent frames before the ones the loss looks at (at least receptive_latents - 1)


@dataclass(frozen=True)
class SSSpec:
    new_latents: int = 0


class SSSurrogate(nn.Module):
    codec = "spectrostream"
    sample_rate = SS_SAMPLE_RATE

    def __init__(self, cfg: SSConfig):
        super().__init__()
        self.cfg, self.spec = cfg, SSSpec()
        self.register_buffer("mean", torch.zeros(SS_LATENT_DIM))
        self.register_buffer("std", torch.ones(SS_LATENT_DIM))
        d, self.r = cfg.dim, SS_HOP // STFT_HOP
        self.inp = nn.Conv1d(SS_LATENT_DIM, d, kernel_size=KERNEL)
        self.latent_block = CausalConvNeXtBlock(d, cfg.depth)
        self.up = nn.Linear(d, self.r * d)
        self.up_norm = nn.LayerNorm(d)
        self.blocks = nn.ModuleList([CausalConvNeXtBlock(d, cfg.depth) for _ in range(cfg.depth)])
        self.out_norm = nn.LayerNorm(d)
        self.head = CausalISTFTHead(d, cfg.n_fft, STFT_HOP)
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Conv1d)):
                nn.init.trunc_normal_(m.weight, std=0.02)
                nn.init.zeros_(m.bias)

    # latent frames the output of one frame depends on (itself included)
    @property
    def receptive_latents(self) -> int:
        k = KERNEL - 1
        frames = self.cfg.depth * k + self.cfg.n_fft // STFT_HOP - 1       # at the STFT frame rate
        return 1 + 2 * k + -(-frames // self.r)

    def set_normalisation(self, mean, std):
        self.mean.copy_(torch.as_tensor(mean, dtype=self.mean.dtype))
        self.std.copy_(torch.as_tensor(std, dtype=self.std.dtype))

    # z [B, 256, T] raw latents -> both channels [B, 2, T*1920], from silence (zero state)
    def render(self, z, channel=None):
        x = (z - self.mean[None, :, None]) / self.std[None, :, None]
        x = nn.functional.pad(x, (KERNEL - 1, 0))
        h = self.latent_block(self.inp(x))
        B, d, T = h.shape
        h = self.up(h.transpose(1, 2)).reshape(B, T * self.r, d)
        h = self.up_norm(h).transpose(1, 2)
        for block in self.blocks:
            h = block(h)
        h = self.out_norm(h.transpose(1, 2)).transpose(1, 2)
        return self.head(h, channel)

    # training items: z [B, 257, T], the last row holding the channel (0 or 1) -> that channel after the warm-up
    def forward(self, z):
        channel = z[:, SS_LATENT_DIM, 0].round().long()
        y = self.render(z[:, :SS_LATENT_DIM], channel)
        return y[:, self.cfg.warmup * SS_HOP:]
