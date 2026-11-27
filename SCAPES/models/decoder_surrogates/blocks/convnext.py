"""ConvNeXt block for 1-D sequences [B, dim, T]: depthwise conv, LayerNorm, a 3x expansion, residual with layer scale."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvNeXtBlock(nn.Module):
    def __init__(self, dim, depth):
        super().__init__()
        self.dw = nn.Conv1d(dim, dim, kernel_size=7, padding=3, groups=dim)
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.pw1 = nn.Linear(dim, 3 * dim)
        self.pw2 = nn.Linear(3 * dim, dim)
        # layer scale starts at 1/depth, so that a deep stack starts close to the identity
        self.gamma = nn.Parameter(torch.full((dim,), 1.0 / depth))

    def forward(self, x):
        y = self.dw(x).transpose(1, 2)                                      # [B, T, dim]
        y = self.pw2(F.gelu(self.pw1(self.norm(y))))
        return x + (self.gamma * y).transpose(1, 2)
