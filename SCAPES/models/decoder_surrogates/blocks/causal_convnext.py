"""ConvNeXt block that sees only the present and the past: the depthwise convolution is padded on the left."""
import torch
import torch.nn as nn
import torch.nn.functional as F

KERNEL = 7


class CausalConvNeXtBlock(nn.Module):
    def __init__(self, dim, depth):
        super().__init__()
        self.dw = nn.Conv1d(dim, dim, kernel_size=KERNEL, groups=dim)
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.pw1 = nn.Linear(dim, 3 * dim)
        self.pw2 = nn.Linear(3 * dim, dim)
        self.gamma = nn.Parameter(torch.full((dim,), 1.0 / depth))

    def forward(self, x):
        y = self.dw(F.pad(x, (KERNEL - 1, 0))).transpose(1, 2)              # [B, T, dim]
        y = self.pw2(F.gelu(self.pw1(self.norm(y))))
        return x + (self.gamma * y).transpose(1, 2)
