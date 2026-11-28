"""2-D head of a hybrid (idea C): frame features become a coarse time-frequency map (64 bins), which is upsampled
x4 twice with the start noise joining at 256 and at 1024 bins; the result is the codec's representation."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..blocks.m2lmini import ResBlock, Up, output_conv

COARSE = 64


class Spectral2DHead(nn.Module):
    def __init__(self, dim, c=16):
        super().__init__()
        self.c = c
        self.proj = nn.Conv1d(dim, c * COARSE, kernel_size=1)
        self.block0 = ResBlock(c)
        self.up1 = Up(c, c, 0)                               # frequency x4: 64 -> 256
        self.noise1 = nn.Conv2d(8, c, 3, padding=1)          # the noise folded to 256 bins, 4 values per bin
        self.block1 = ResBlock(c)
        self.up2 = Up(c, c // 2, 0)                          # 256 -> 1024
        self.noise2 = nn.Conv2d(2, c // 2, 3, padding=1)
        self.block2 = ResBlock(c // 2)
        self.out = output_conv(c // 2)

    # h [B, dim, F], noise [B, 2, 1024, F] -> representation [B, 2, 1024, F]
    def forward(self, h, noise):
        B, _, T = h.shape
        x = self.proj(h).reshape(B, self.c, COARSE, T).contiguous(memory_format=torch.channels_last)
        x = self.up1(self.block0(x))
        folded = noise.reshape(B, 2, 256, 4, T).permute(0, 1, 3, 2, 4).reshape(B, 8, 256, T)
        x = self.block1(x + self.noise1(folded.contiguous(memory_format=torch.channels_last)))
        x = self.up2(x)
        x = self.block2(x + self.noise2(noise.contiguous(memory_format=torch.channels_last)))
        return self.out(F.silu(x))
