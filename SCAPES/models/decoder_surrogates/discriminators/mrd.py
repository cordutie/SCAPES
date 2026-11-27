"""Multi-resolution discriminator: a 2-D convolution over the spectrogram, split into bands (Vocos layout)."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from torch.nn import Conv2d
from torch.nn.utils import weight_norm
from torchaudio.transforms import Spectrogram

BANDS = ((0.0, 0.1), (0.1, 0.25), (0.25, 0.5), (0.5, 0.75), (0.75, 1.0))


class MultiResolutionDiscriminator(nn.Module):
    def __init__(self, windows=(2048, 1024, 512)):
        super().__init__()
        self.discriminators = nn.ModuleList([DiscriminatorR(window_length=w) for w in windows])

    # y [B, M] -> (logits: one tensor per window, feats: one list of feature maps per window)
    def forward(self, y):
        logits, feats = [], []
        for d in self.discriminators:
            x, fmap = d(y)
            logits.append(x)
            feats.append(fmap)
        return logits, feats


class DiscriminatorR(nn.Module):
    def __init__(self, window_length, channels=32, hop_factor=0.25):
        super().__init__()
        self.window_length = window_length
        self.spec_fn = Spectrogram(n_fft=window_length, hop_length=int(window_length * hop_factor),
                                   win_length=window_length, power=None)
        n_fft = window_length // 2 + 1
        self.bands = [(int(b[0] * n_fft), int(b[1] * n_fft)) for b in BANDS]
        self.band_convs = nn.ModuleList([nn.ModuleList([
            weight_norm(nn.Conv2d(2, channels, (3, 9), (1, 1), padding=(1, 4))),
            weight_norm(nn.Conv2d(channels, channels, (3, 9), (1, 2), padding=(1, 4))),
            weight_norm(nn.Conv2d(channels, channels, (3, 9), (1, 2), padding=(1, 4))),
            weight_norm(nn.Conv2d(channels, channels, (3, 9), (1, 2), padding=(1, 4))),
            weight_norm(nn.Conv2d(channels, channels, (3, 3), (1, 1), padding=(1, 1))),
        ]) for _ in self.bands])
        self.conv_post = weight_norm(nn.Conv2d(channels, 1, (3, 3), (1, 1), padding=(1, 1)))

    # x [B, T] -> real and imaginary parts as [B, 2, frames, freq], cut into the bands
    def spectrogram(self, x):
        x = x - x.mean(dim=-1, keepdims=True)                     # remove the DC offset
        x = 0.8 * x / (x.abs().max(dim=-1, keepdim=True)[0] + 1e-9)
        x = torch.view_as_real(self.spec_fn(x))
        x = rearrange(x, "b f t c -> b c t f")
        return [x[..., lo:hi] for lo, hi in self.bands]

    def forward(self, x):
        fmap, outs = [], []
        for band, stack in zip(self.spectrogram(x), self.band_convs):
            for i, layer in enumerate(stack):
                band = F.leaky_relu(layer(band), 0.1)
                if i > 0:
                    fmap.append(band)
            outs.append(band)
        x = self.conv_post(torch.cat(outs, dim=-1))
        fmap.append(x)
        return x.flatten(1, -1), fmap
