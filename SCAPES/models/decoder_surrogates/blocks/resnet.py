"""Dilated residual block for 1-D sequences [B, dim, T]: LeakyReLU, dilated conv, LeakyReLU, conv, residual."""
import torch.nn as nn
import torch.nn.functional as F

DILATIONS = (1, 2, 4)


class ResBlock(nn.Module):
    def __init__(self, dim, index=0):
        super().__init__()
        d = DILATIONS[index % len(DILATIONS)]
        self.conv1 = nn.Conv1d(dim, dim, kernel_size=3, padding=d, dilation=d)
        self.conv2 = nn.Conv1d(dim, dim, kernel_size=3, padding=1)

    def forward(self, x):
        return x + self.conv2(F.leaky_relu(self.conv1(F.leaky_relu(x, 0.1)), 0.1))
