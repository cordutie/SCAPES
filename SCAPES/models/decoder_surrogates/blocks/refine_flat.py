"""Refiner of a hybrid (idea B): a few 3x3 convolutions at full resolution that read a rough representation and the
start noise and return a correction."""
import torch.nn as nn

from .m2lmini import output_conv


class RefineFlat(nn.Module):
    def __init__(self, c=16, depth=2):
        super().__init__()
        self.inp = nn.Conv2d(4, c, 3, padding=1)
        self.body = nn.Sequential(*[nn.Sequential(nn.SiLU(), nn.Conv2d(c, c, 3, padding=1)) for _ in range(depth)])
        self.out = nn.Sequential(nn.SiLU(), output_conv(c))
        nn.init.zeros_(self.out[1].weight)                   # starts as "no correction"

    # x [B, 4, 1024, F]: representation and noise -> correction [B, 2, 1024, F]
    def forward(self, x):
        return self.out(self.body(self.inp(x)))
