"""music2latent's decoder, narrower: the latent decoder (a pyramid of 2-D features) and the consistency UNet, with the
original's topology (5 levels, 2 blocks per UNet level and 1 per decoder level, frequency-wise attention on the 3
coarsest, noise-level embedding, learned frequency scaling, added skip and cross connections). The widths follow the
base width c as the original's follow 64. Written after music2latent/models.py (Pasini et al. 2024)."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..geometry import LATENT_DIM
from .m2lmini import norm_groups

MULTIPLIERS = (1, 2, 4, 4, 4)
UNET_LAYERS = 2
ATTENTION = (False, False, True, True, True)
HEADS = 4
BINS = 1024                                       # frequency bins of the representation
BOTTOM = 32                                       # frequency bins of the coarsest level
SIGMA_MIN, SIGMA_MAX, SIGMA_DATA = 0.002, 80.0, 0.5


# c_skip, c_out, c_in of the consistency parameterisation; at sigma = SIGMA_MIN the model is the identity
def scalings(sigma):
    s = sigma[:, None, None, None]
    c_skip = SIGMA_DATA ** 2 / ((s - SIGMA_MIN) ** 2 + SIGMA_DATA ** 2)
    c_out = SIGMA_DATA * (s - SIGMA_MIN) / torch.sqrt(SIGMA_DATA ** 2 + s ** 2)
    return c_skip, c_out, 1.0 / torch.sqrt(s ** 2 + SIGMA_DATA ** 2)


def zero(module):
    for p in module.parameters():
        nn.init.zeros_(p)
    return module


class FrequencyAttention(nn.Module):
    """Self-attention over the frequency bins, each time frame on its own."""

    def __init__(self, ch):
        super().__init__()
        self.norm = nn.GroupNorm(norm_groups(ch), ch)
        self.qkv = nn.Linear(ch, 3 * ch)
        self.out = zero(nn.Linear(ch, ch))

    def forward(self, x):
        B, C, F_, T = x.shape
        h = self.norm(x).permute(0, 3, 2, 1).reshape(B * T, F_, C)
        q, k, v = self.qkv(h).reshape(B * T, F_, 3, HEADS, C // HEADS).permute(2, 0, 3, 1, 4)
        h = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B * T, F_, C)
        return x + self.out(h).reshape(B, T, F_, C).permute(0, 3, 2, 1)


class Block(nn.Module):
    """GroupNorm, SiLU, conv, twice, residual; optionally the noise-level embedding and frequency attention."""

    def __init__(self, ch, emb=None, attention=False, dims=2):
        super().__init__()
        conv = nn.Conv2d if dims == 2 else nn.Conv1d
        self.norm1, self.norm2 = nn.GroupNorm(norm_groups(ch), ch), nn.GroupNorm(norm_groups(ch), ch)
        self.conv1 = conv(ch, ch, 3, padding=1)
        self.conv2 = zero(conv(ch, ch, 3, padding=1))
        self.emb = zero(nn.Linear(emb, ch)) if emb else None
        self.attention = FrequencyAttention(ch) if attention else None

    def forward(self, x, e=None):
        h = self.conv1(F.silu(self.norm1(x)))
        if self.emb is not None:
            h = h + self.emb(e)[:, :, None, None]
        x = x + self.conv2(F.silu(self.norm2(h)))
        return x if self.attention is None else self.attention(x)


class Up(nn.Module):
    """From level l to l-1: x2 on both axes, except into level 0: x4 in frequency only."""

    def __init__(self, a, b, to_level):
        super().__init__()
        self.scale = (4, 1) if to_level == 0 else (2, 2)
        self.conv = nn.Conv2d(a, b, (5, 1), padding=(2, 0)) if to_level == 0 else nn.Conv2d(a, b, 3, padding=1)

    def forward(self, x):
        return self.conv(F.interpolate(x, scale_factor=self.scale, mode="nearest"))


def down(a, b, from_level):
    if from_level == 0:
        return nn.Conv2d(a, b, (5, 1), stride=(4, 1), padding=(2, 0))
    return nn.Sequential(nn.AvgPool2d(2), nn.Conv2d(a, b, 3, padding=1))


class LatentDecoder(nn.Module):
    """z [B, 64, T] -> [p0 .. p4], p_l with widths[l] channels; level sizes 1024 x 8T, 256 x 8T, 128 x 4T, 64 x 2T, 32 x T."""

    def __init__(self, widths, hidden):
        super().__init__()
        self.top = widths[4]
        self.inp = nn.Conv1d(LATENT_DIM, hidden, 1)
        self.pre = nn.Sequential(*[Block(hidden, dims=1) for _ in range(4)])
        self.expand = nn.Conv1d(hidden, widths[4] * BOTTOM, 1)
        self.blocks = nn.ModuleList([Block(w, attention=ATTENTION[l]) for l, w in enumerate(widths)])
        self.ups = nn.ModuleList([Up(widths[l], widths[l - 1], l - 1) for l in range(1, 5)])

    def forward(self, z):
        h = self.expand(self.pre(self.inp(z)))
        h = h.reshape(z.shape[0], self.top, BOTTOM, z.shape[-1])
        out = [None] * 5
        for l in range(4, -1, -1):
            h = self.blocks[l](h)
            out[l] = h
            if l > 0:
                h = self.ups[l - 1](h)
        return out


class M2LSmall(nn.Module):
    """(latents [B, 64, T], noisy representation [B, 2, 1024, 8T], sigma [B]) -> clean representation."""

    def __init__(self, c=24):
        super().__init__()
        ch = [c * m for m in MULTIPLIERS]
        emb = 4 * c
        self.emb_dim = emb
        self.decoder = LatentDecoder(ch, 8 * c)
        self.embed = nn.Sequential(nn.Linear(emb, emb), nn.SiLU(), nn.Linear(emb, emb), nn.SiLU())
        self.scale_in, self.scale_out = [nn.Sequential(nn.Linear(emb, emb), nn.SiLU(), nn.Linear(emb, emb), nn.SiLU(),
                                                       zero(nn.Linear(emb, BINS))) for _ in range(2)]
        self.inp = nn.Conv2d(2, c, 3, padding=1)
        levels = range(5)
        self.down_cross = nn.ModuleList([nn.ModuleList([nn.Conv2d(ch[l], ch[l], 1) for _ in range(UNET_LAYERS)]) for l in levels])
        self.down_blocks = nn.ModuleList([nn.ModuleList([Block(ch[l], emb, ATTENTION[l]) for _ in range(UNET_LAYERS)])
                                          for l in levels])
        self.downs = nn.ModuleList([down(ch[l], ch[l + 1], l) for l in range(4)])
        self.up_cross = nn.ModuleList([nn.ModuleList([nn.Conv2d(ch[l], ch[l], 1) for _ in range(UNET_LAYERS)]) for l in levels])
        self.up_blocks = nn.ModuleList([nn.ModuleList([Block(ch[l], emb, ATTENTION[l]) for _ in range(UNET_LAYERS)])
                                        for l in levels])
        self.ups = nn.ModuleList([Up(ch[l + 1], ch[l], l) for l in range(4)])
        self.norm = nn.GroupNorm(norm_groups(c), c)
        self.out = zero(nn.Conv2d(c, 2, 3, padding=1))

    # sinusoidal embedding of log(sigma) / 4
    def positional(self, sigma):
        half = self.emb_dim // 2
        freqs = (1 / 10000.0) ** (torch.arange(half, device=sigma.device, dtype=torch.float32) / (half - 1))
        a = (torch.log(sigma.float()) / 4)[:, None] * freqs
        return torch.cat([torch.sin(a), torch.cos(a)], dim=1)

    # pyramid: the latent decoder's output, when it is already there
    def forward(self, z, x, sigma, pyramid=None):
        p = self.decoder(z) if pyramid is None else pyramid
        sigma = sigma.float().expand(x.shape[0])
        e0 = self.positional(sigma)
        e = self.embed(e0)
        c_skip, c_out, c_in = scalings(sigma)
        h = self.inp(c_in * x) * (1 + self.scale_in(e0)[:, None, :, None])
        skips = []
        for l in range(5):
            for k in range(UNET_LAYERS):
                h = self.down_blocks[l][k]((h + self.down_cross[l][k](p[l])) / math.sqrt(2), e)
                skips.append(h)
            if l < 4:
                h = self.downs[l](h)
        for l in range(4, -1, -1):
            for k in range(UNET_LAYERS):
                h = self.up_blocks[l][k]((h + skips.pop() + self.up_cross[l][k](p[l])) / math.sqrt(3), e)
            if l > 0:
                h = self.ups[l - 1](h)
        y = self.out(F.silu(self.norm(h))) * (1 + self.scale_out(e0)[:, None, :, None])
        return c_skip * x + c_out * y
