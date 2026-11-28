"""A shrunken music2latent: conditioning decoder and 2-D UNet in one deterministic pass (no noise, no attention)."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .m2lmini import Pyramid, ResBlock, Up, output_conv

MULTIPLIERS = (1, 2, 6, 8, 12)             # width of levels 0..4, in units of the base width c


class Down(nn.Module):
    """One level down: from level l-1 to l. Stride 2 on both axes, except out of level 0: stride 4 in frequency only."""

    def __init__(self, a, b, from_level):
        super().__init__()
        self.conv = (nn.Conv2d(a, b, (5, 1), stride=(4, 1), padding=(2, 0)) if from_level == 0
                     else nn.Conv2d(a, b, 3, stride=2, padding=1))

    def forward(self, x):
        return self.conv(x)


class M2LUNet(nn.Module):
    """Latents [B, 64, T] -> representation [B, 2, 1024, 8T]."""

    def __init__(self, c, noise=False):
        super().__init__()
        ch = [c * m for m in MULTIPLIERS]
        self.pyramid = Pyramid(ch)
        self.pd = nn.ModuleList([nn.Conv2d(w, w, 1) for w in ch])
        self.pu = nn.ModuleList([nn.Conv2d(w, w, 1) for w in ch])
        self.down_blocks = nn.ModuleList([ResBlock(w) for w in ch])
        self.up_blocks = nn.ModuleList([ResBlock(w) for w in ch])
        self.downs = nn.ModuleList([Down(ch[l - 1], ch[l], l - 1) for l in range(1, 5)])
        self.ups = nn.ModuleList([Up(ch[l + 1], ch[l], l) for l in range(4)])
        self.norm = nn.GroupNorm(2, c)
        self.out = output_conv(c)
        # the stock decoder's start noise, bin for bin, into the first level (as the original gets it at its input)
        self.noise_in = nn.Conv2d(2, c, 3, padding=1) if noise else None

    # noise [B, 2, 1024, 8T] when the model was made with a noise input
    def forward(self, z, noise=None):
        p = self.pyramid(z)
        first = self.pd[0](p[0])
        if self.noise_in is not None:
            if noise is None:
                raise ValueError("this model needs the noise input")
            first = first + self.noise_in(noise.contiguous(memory_format=torch.channels_last))
        d = [self.down_blocks[0](first)]
        for l in range(1, 5):
            d.append(self.down_blocks[l]((self.downs[l - 1](d[-1]) + self.pd[l](p[l])) / math.sqrt(2)))
        u = self.up_blocks[4]((d[4] + self.pu[4](p[4])) / math.sqrt(2))
        for l in range(3, -1, -1):
            u = self.up_blocks[l]((self.ups[l](u) + d[l] + self.pu[l](p[l])) / math.sqrt(3))
        return self.out(F.silu(self.norm(u)))
