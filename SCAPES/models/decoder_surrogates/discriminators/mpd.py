"""Multi-period discriminator: each period folds the waveform into a 2-D grid and convolves over it (Vocos layout)."""
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import Conv2d
from torch.nn.utils import weight_norm


class MultiPeriodDiscriminator(nn.Module):
    def __init__(self, periods=(2, 3, 5, 7, 11)):
        super().__init__()
        self.discriminators = nn.ModuleList([DiscriminatorP(period=p) for p in periods])

    # y [B, M] -> (logits: one tensor per period, feats: one list of feature maps per period)
    def forward(self, y):
        logits, feats = [], []
        for d in self.discriminators:
            x, fmap = d(y)
            logits.append(x)
            feats.append(fmap)
        return logits, feats


class DiscriminatorP(nn.Module):
    def __init__(self, period, kernel_size=5, stride=3, lrelu_slope=0.1):
        super().__init__()
        self.period = period
        self.convs = nn.ModuleList([
            weight_norm(Conv2d(1, 32, (kernel_size, 1), (stride, 1), padding=(kernel_size // 2, 0))),
            weight_norm(Conv2d(32, 128, (kernel_size, 1), (stride, 1), padding=(kernel_size // 2, 0))),
            weight_norm(Conv2d(128, 512, (kernel_size, 1), (stride, 1), padding=(kernel_size // 2, 0))),
            weight_norm(Conv2d(512, 1024, (kernel_size, 1), (stride, 1), padding=(kernel_size // 2, 0))),
            weight_norm(Conv2d(1024, 1024, (kernel_size, 1), (1, 1), padding=(kernel_size // 2, 0))),
        ])
        self.conv_post = weight_norm(Conv2d(1024, 1, (3, 1), 1, padding=(1, 0)))
        self.lrelu_slope = lrelu_slope

    # x [B, T] -> (logits [B, n], feature maps of the layers after the first and of the output)
    def forward(self, x):
        x = x.unsqueeze(1)
        fmap = []
        b, c, t = x.shape
        if t % self.period != 0:                                  # pad first, so the length is a multiple of the period
            n_pad = self.period - (t % self.period)
            x = F.pad(x, (0, n_pad), "reflect")
            t = t + n_pad
        x = x.view(b, c, t // self.period, self.period)
        for i, layer in enumerate(self.convs):
            x = F.leaky_relu(layer(x), self.lrelu_slope)
            if i > 0:
                fmap.append(x)
        x = self.conv_post(x)
        fmap.append(x)
        return x.flatten(1, -1), fmap
