"""A shrunken music2latent conditioning decoder (latents -> pyramid of 2-D features), and the m2lmini family on top."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..geometry import LATENT_DIM

FREQS = (1024, 256, 128, 64, 32)           # frequency size of levels 0..4; level times are (8T, 8T, 4T, 2T, T)


# min(32, ch // 4) groups, lowered to the next number that divides ch
def norm_groups(ch):
    return next(g for g in range(max(1, min(32, ch // 4)), 0, -1) if ch % g == 0)


class ResBlock(nn.Module):
    """GroupNorm, SiLU, conv, twice, residual; dims = 1 for sequences, 2 for time-frequency maps."""

    def __init__(self, ch, dims=2):
        super().__init__()
        conv = nn.Conv1d if dims == 1 else nn.Conv2d
        groups = norm_groups(ch)
        self.norm1, self.norm2 = nn.GroupNorm(groups, ch), nn.GroupNorm(groups, ch)
        self.conv1, self.conv2 = conv(ch, ch, 3, padding=1), conv(ch, ch, 3, padding=1)

    def forward(self, x):
        h = self.conv1(F.silu(self.norm1(x)))
        return x + self.conv2(F.silu(self.norm2(h)))


class Up(nn.Module):
    """One level up: from level l to l-1. x2 on both axes, except into level 0: x4 in frequency only."""

    def __init__(self, a, b, to_level):
        super().__init__()
        self.scale = (4, 1) if to_level == 0 else (2, 2)
        self.conv = nn.Conv2d(a, b, (5, 1), padding=(2, 0)) if to_level == 0 else nn.Conv2d(a, b, 3, padding=1)

    def forward(self, x):
        return self.conv(F.interpolate(x, scale_factor=self.scale, mode="nearest"))


class Pyramid(nn.Module):
    """z [B, 64, T] -> [p0 .. p4], p_l [B, widths[l], FREQS[l], T_l]."""

    def __init__(self, widths):
        super().__init__()
        self.top = widths[4]
        self.inp = nn.Conv1d(LATENT_DIM, 128, 3, padding=1)
        self.pre = nn.Sequential(ResBlock(128, 1), ResBlock(128, 1))
        self.expand = nn.Conv1d(128, widths[4] * FREQS[4], 3, padding=1)
        self.blocks = nn.ModuleList([ResBlock(w) for w in widths])
        self.ups = nn.ModuleList([Up(widths[l], widths[l - 1], l - 1) for l in range(1, 5)])    # ups[l-1]: l -> l-1

    def forward(self, z):
        h = self.expand(self.pre(self.inp(z)))
        h = h.reshape(z.shape[0], self.top, FREQS[4], z.shape[-1]).contiguous(memory_format=torch.channels_last)
        out = [None] * 5
        for l in range(4, -1, -1):
            h = self.blocks[l](h)
            out[l] = h
            if l > 0:
                h = self.ups[l - 1](h)
        return out


def output_conv(ch):
    conv = nn.Conv2d(ch, 2, 3, padding=1)
    nn.init.normal_(conv.weight, std=1e-3)
    nn.init.zeros_(conv.bias)
    return conv


class M2LMini(nn.Module):
    """Conditioning decoder only: latents -> representation [B, 2, 1024, 8T]."""

    def __init__(self, c):
        super().__init__()
        self.pyramid = Pyramid((c, 2 * c, 4 * c, 4 * c, 4 * c))
        self.norm = nn.GroupNorm(norm_groups(c), c)
        self.out = output_conv(c)

    def forward(self, z):
        return self.out(F.silu(self.norm(self.pyramid(z)[0])))
