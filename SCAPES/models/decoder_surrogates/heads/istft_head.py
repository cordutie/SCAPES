"""Inverse STFT head: complex spectra frame by frame to a waveform, with the time alignment of the surrogate."""
import torch
import torch.nn as nn
import torch.nn.functional as F


# complex STFT of y [B, T*hop]: zero-pad (n_fft-hop)//2 per side, periodic Hann, no centring; frame t starts at hop*t
def stft_same(y, n_fft, hop) -> torch.Tensor:
    pad = (n_fft - hop) // 2
    frames = F.pad(y, (pad, pad)).unfold(-1, n_fft, hop)                 # [B, T, n_fft]
    window = torch.hann_window(n_fft, device=y.device, dtype=y.dtype)
    return torch.fft.rfft(frames * window, dim=-1).transpose(1, 2)       # [B, n_fft//2+1, T]


# inverse of stft_same: window-squared normalised overlap-add, then the padding is cut off -> [B, T*hop]
def istft_same(S, n_fft, hop) -> torch.Tensor:
    B, bins, T = S.shape
    pad = (n_fft - hop) // 2
    window = torch.hann_window(n_fft, device=S.device)
    frames = torch.fft.irfft(S.transpose(1, 2), n=n_fft, dim=-1) * window   # [B, T, n_fft]
    total = (T - 1) * hop + n_fft                                           # = T*hop + 2*pad
    y = F.fold(frames.transpose(1, 2), output_size=(1, total), kernel_size=(1, n_fft), stride=(1, hop))
    w2 = (window ** 2)[None, :, None].expand(1, n_fft, T)
    norm = F.fold(w2, output_size=(1, total), kernel_size=(1, n_fft), stride=(1, hop))
    y = y.reshape(B, total) / norm.reshape(1, total).clamp(min=1e-8)
    return y[:, pad:pad + T * hop]


# frames [B, dim, F] -> (wave [B, F*hop], S complex [B, n_fft//2+1, F]); magnitude exp(m) clipped at 100, phase as is
class ISTFTHead(nn.Module):
    def __init__(self, dim, n_fft, hop):
        super().__init__()
        self.n_fft, self.hop = n_fft, hop
        self.bins = n_fft // 2 + 1
        self.proj = nn.Linear(dim, n_fft + 2)

    def forward(self, x):
        h = self.proj(x.transpose(1, 2))                                    # [B, F, n_fft+2]
        mag = torch.exp(h[..., :self.bins]).clamp(max=100.0)
        S = torch.polar(mag, h[..., self.bins:]).transpose(1, 2)            # [B, bins, F]
        return istft_same(S, self.n_fft, self.hop), S
