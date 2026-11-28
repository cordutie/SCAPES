"""Causal inverse STFT head, stereo: frame j adds its window of n_fft samples starting at sample j * hop, so sample q is
complete once frame q // hop is there. The overlap-add is divided by the constant sum of the squared windows."""
import torch
import torch.nn as nn
import torch.nn.functional as F

CHANNELS = 2


class CausalISTFTHead(nn.Module):
    def __init__(self, dim, n_fft, hop):
        super().__init__()
        if n_fft % hop:
            raise ValueError("n_fft must be a multiple of the hop")
        self.n_fft, self.hop, self.bins = n_fft, hop, n_fft // 2 + 1
        self.proj = nn.Linear(dim, CHANNELS * 2 * self.bins)
        self.register_buffer("window", torch.hann_window(n_fft), persistent=False)
        # sum of the squared periodic Hann windows over the n_fft / hop frames that cover a sample (hop <= n_fft / 3)
        self.norm = 0.375 * n_fft / hop

    # frames [B, dim, F] -> one channel per item of `channel` [B] (0 left, 1 right), or both: [B, F*hop] / [B, 2, F*hop]
    def forward(self, x, channel=None):
        B, _, T = x.shape
        h = self.proj(x.transpose(1, 2)).reshape(B, T, CHANNELS, 2, self.bins)
        if channel is not None:                                            # only the wanted channel is transformed
            h = h[torch.arange(B, device=x.device), :, channel.long()][:, :, None]
        C = h.shape[2]
        h = h.permute(0, 2, 1, 3, 4).reshape(B * C, T, 2, self.bins).float()
        mag = torch.exp(h[:, :, 0]).clamp(max=100.0)
        S = torch.polar(mag, h[:, :, 1])
        frames = torch.fft.irfft(S, n=self.n_fft, dim=-1) * self.window     # [B*C, T, n_fft]
        total = (T - 1) * self.hop + self.n_fft
        y = F.fold(frames.transpose(1, 2), output_size=(1, total), kernel_size=(1, self.n_fft), stride=(1, self.hop))
        y = y.reshape(B, C, total)[..., :T * self.hop] / self.norm
        return y[:, 0] if channel is not None else y
