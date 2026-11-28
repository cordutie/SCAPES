"""m2lsmall with consistency where it is coarse and cheap layers where it is fine: the latent decoder and the UNet work
on the levels of 256 frequency bins and below (the noisy input folded 4 bins into the channels), and three light
convolutions bring the result to 1024 bins, next to the noisy input itself. Trained as one consistency model."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..geometry import LATENT_DIM
from .m2l_small import ATTENTION, BINS, BOTTOM, MULTIPLIERS, UNET_LAYERS, Block, Up, down, scalings, zero
from .m2lmini import norm_groups

LEVELS = (1, 2, 3, 4)                            # 256, 128, 64 and 32 frequency bins; time 8T, 4T, 2T, T
FOLD = 4                                         # frequency bins folded into the channels at the input


class CoarseDecoder(nn.Module):
    """z [B, 64, T] -> {l: p_l} for the levels 1 .. 4."""

    def __init__(self, widths, hidden):
        super().__init__()
        self.top = widths[4]
        self.inp = nn.Conv1d(LATENT_DIM, hidden, 1)
        self.pre = nn.Sequential(*[Block(hidden, dims=1) for _ in range(4)])
        self.expand = nn.Conv1d(hidden, widths[4] * BOTTOM, 1)
        self.blocks = nn.ModuleList([Block(widths[l], attention=ATTENTION[l]) for l in LEVELS])
        self.ups = nn.ModuleList([Up(widths[l], widths[l - 1], l - 1) for l in LEVELS[1:]])        # l -> l-1

    def forward(self, z):
        h = self.expand(self.pre(self.inp(z)))
        h = h.reshape(z.shape[0], self.top, BOTTOM, z.shape[-1])
        out = [None] * 5
        for l in reversed(LEVELS):
            h = self.blocks[l - 1](h)
            out[l] = h
            if l > 1:
                h = self.ups[l - 2](h)
        return out


class M2LThin(nn.Module):
    """(latents [B, 64, T], noisy representation [B, 2, 1024, 8T], sigma [B]) -> clean representation."""

    def __init__(self, c=16):
        super().__init__()
        ch = [c * m for m in MULTIPLIERS]
        emb = 4 * c
        self.emb_dim = emb
        self.decoder = CoarseDecoder(ch, 8 * c)
        self.embed = nn.Sequential(nn.Linear(emb, emb), nn.SiLU(), nn.Linear(emb, emb), nn.SiLU())
        self.scale_in, self.scale_out = [nn.Sequential(nn.Linear(emb, emb), nn.SiLU(), nn.Linear(emb, emb), nn.SiLU(),
                                                       zero(nn.Linear(emb, BINS))) for _ in range(2)]
        self.inp = nn.Conv2d(2 * FOLD, ch[1], 3, padding=1)
        self.down_cross = nn.ModuleList([nn.ModuleList([nn.Conv2d(ch[l], ch[l], 1) for _ in range(UNET_LAYERS)]) for l in LEVELS])
        self.down_blocks = nn.ModuleList([nn.ModuleList([Block(ch[l], emb, ATTENTION[l]) for _ in range(UNET_LAYERS)])
                                          for l in LEVELS])
        self.downs = nn.ModuleList([down(ch[l], ch[l + 1], l) for l in LEVELS[:-1]])
        self.up_cross = nn.ModuleList([nn.ModuleList([nn.Conv2d(ch[l], ch[l], 1) for _ in range(UNET_LAYERS)]) for l in LEVELS])
        self.up_blocks = nn.ModuleList([nn.ModuleList([Block(ch[l], emb, ATTENTION[l]) for _ in range(UNET_LAYERS)])
                                        for l in LEVELS])
        self.ups = nn.ModuleList([Up(ch[l + 1], ch[l], l) for l in LEVELS[:-1]])
        # the light layers at full resolution
        self.rise = Up(ch[1], c, 0)
        self.mix = nn.Conv2d(c + 2, c, 3, padding=1)
        self.level = zero(nn.Linear(emb, c))                                  # the noise level, at full resolution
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
        full = c_in * x * (1 + self.scale_in(e0)[:, None, :, None])
        B, C, F_, T = full.shape
        folded = full.reshape(B, C, F_ // FOLD, FOLD, T).permute(0, 1, 3, 2, 4).reshape(B, C * FOLD, F_ // FOLD, T)
        h = self.inp(folded)
        skips = []
        for i, l in enumerate(LEVELS):
            for k in range(UNET_LAYERS):
                h = self.down_blocks[i][k]((h + self.down_cross[i][k](p[l])) / math.sqrt(2), e)
                skips.append(h)
            if l < 4:
                h = self.downs[i](h)
        for i, l in reversed(list(enumerate(LEVELS))):
            for k in range(UNET_LAYERS):
                h = self.up_blocks[i][k]((h + skips.pop() + self.up_cross[i][k](p[l])) / math.sqrt(3), e)
            if i > 0:
                h = self.ups[i - 1](h)
        h = self.mix(torch.cat([self.rise(h), full], dim=1)) + self.level(e)[:, :, None, None]
        y = self.out(F.silu(self.norm(h))) * (1 + self.scale_out(e0)[:, None, :, None])
        return c_skip * x + c_out * y
