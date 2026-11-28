"""The codec's own representation (compressed complex STFT) to a waveform, for the music2latent-like families."""
import torch
import torch.nn.functional as F

N_FFT, HOP = 2048, 512
ALPHA, BETA = 0.65, 0.34                       # the codec stores BETA * |X|**ALPHA with the phase of X


# rep [B, 2, 1024, 8T] (real and imaginary channel, Nyquist row dropped) -> [B, 4096*T]; frame f starts at sample 512 f
def representation_to_wave(rep) -> torch.Tensor:
    re, im = rep[:, 0].float(), rep[:, 1].float()
    mag = torch.sqrt(re * re + im * im + 1e-12)                       # the floor keeps the gradient finite at zero
    scale = (mag / BETA) ** (1 / ALPHA) / mag                         # |X| = (|r|/BETA)**(1/ALPHA), phase kept
    S = torch.complex(re * scale, im * scale)
    S = F.pad(torch.view_as_real(S), (0, 0, 0, 0, 0, 1))              # a zero Nyquist row
    S = torch.view_as_complex(S.contiguous())                         # [B, 1025, 8T]
    B, _, T = S.shape
    window = torch.hann_window(N_FFT, device=S.device)
    frames = torch.fft.irfft(S.transpose(1, 2), n=N_FFT, dim=-1) * window
    total = (T - 1) * HOP + N_FFT
    y = F.fold(frames.transpose(1, 2), output_size=(1, total), kernel_size=(1, N_FFT), stride=(1, HOP))
    w2 = (window ** 2)[None, :, None].expand(1, N_FFT, T)
    norm = F.fold(w2, output_size=(1, total), kernel_size=(1, N_FFT), stride=(1, HOP))
    y = y.reshape(B, total) / norm.reshape(1, total).clamp(min=1e-8)
    return y[:, :T * HOP]


# the inverse convention: wave [B, T*HOP] -> rep [B, 2, 1024, T]; frame f starts at sample HOP f, zeros past the end
def wave_to_representation(y) -> torch.Tensor:
    frames = F.pad(y.float(), (0, N_FFT - HOP)).unfold(-1, N_FFT, HOP)                 # [B, T, N_FFT]
    S = torch.fft.rfft(frames * torch.hann_window(N_FFT, device=y.device), dim=-1)[..., :-1].transpose(1, 2)
    mag = torch.sqrt(S.real ** 2 + S.imag ** 2 + 1e-9)
    S = S * (BETA * mag ** (ALPHA - 1))
    return torch.stack([S.real, S.imag], dim=1)                                          # [B, 2, 1024, T]
