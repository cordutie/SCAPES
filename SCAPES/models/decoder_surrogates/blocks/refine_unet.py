"""Refiner of a hybrid (idea A): a small 2-D UNet that reads a rough representation and the start noise and returns a
correction. Levels: 1024 frequency bins, then 256 (same frames), then 128 at half the frames."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .m2lmini import ResBlock, output_conv


class RefineUNet(nn.Module):
    def __init__(self, c=8):
        super().__init__()
        a, b, d = c, 2 * c, 4 * c
        self.inp = nn.Conv2d(4, a, 3, padding=1)
        self.down1 = nn.Conv2d(a, b, (5, 1), stride=(4, 1), padding=(2, 0))
        self.down2 = nn.Conv2d(b, d, 3, stride=2, padding=1)
        self.d0, self.d1, self.mid = ResBlock(a), ResBlock(b), ResBlock(d)
        self.up2 = nn.Conv2d(d, b, 3, padding=1)
        self.up1 = nn.Conv2d(b, a, (5, 1), padding=(2, 0))
        self.u1, self.u0 = ResBlock(b), ResBlock(a)
        self.out = output_conv(a)
        nn.init.zeros_(self.out.weight)                      # starts as "no correction"

    # x [B, 4, 1024, F]: representation and noise -> correction [B, 2, 1024, F]; F even
    def forward(self, x):
        h0 = self.d0(self.inp(x))
        h1 = self.d1(self.down1(h0))
        h = self.mid(self.down2(h1))
        h1 = self.u1(h1 + self.up2(F.interpolate(h, size=h1.shape[-2:], mode="nearest")))
        h0 = self.u0(h0 + self.up1(F.interpolate(h1, size=h0.shape[-2:], mode="nearest")))
        return self.out(F.silu(h0))
