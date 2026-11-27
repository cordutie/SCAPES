"""Distances between a decoded atom and the real one, per item: multi-resolution STFT, log mel, and the silence mask."""
import torch
import torchaudio

MAG_FLOOR = 1e-5
# (n_fft, window, hop) of the evaluation STFT, in samples at 44.1 kHz
RESOLUTIONS = ((1024, 441, 88), (2048, 1102, 220), (4096, 2205, 441))

_MEL = {}


# the mel transform of SpectralLoss, one per device
def _mel(device):
    if device not in _MEL:
        _MEL[device] = torchaudio.transforms.MelSpectrogram(sample_rate=44100, n_fft=2048, hop_length=512,
                                                            n_mels=128, power=1.0).to(device)
    return _MEL[device]


# clamped STFT magnitude [N, bins, frames] of x [N, M] at one resolution
def _magnitude(x, n_fft, win, hop):
    window = torch.hann_window(win, device=x.device)
    S = torch.stft(x, n_fft=n_fft, hop_length=hop, win_length=win, window=window, return_complex=True)
    return S.abs().clamp(min=MAG_FLOOR)


# per item: ||A(ref)-A(pred)||_F / ||A(ref)||_F + mean |log A(ref) - log A(pred)|, averaged over the resolutions -> [N]
def mr_stft_distance(pred, ref) -> torch.Tensor:
    total = 0.0
    for n_fft, win, hop in RESOLUTIONS:
        ap, ar = _magnitude(pred, n_fft, win, hop), _magnitude(ref, n_fft, win, hop)
        sc = torch.linalg.norm(ar - ap, dim=(1, 2)) / torch.linalg.norm(ar, dim=(1, 2))
        logmag = (torch.log(ar) - torch.log(ap)).abs().mean(dim=(1, 2))
        total = total + sc + logmag
    return total / len(RESOLUTIONS)


# per item: mean |log mel(ref) - log mel(pred)| with the mel of SpectralLoss -> [N]
def log_mel_distance(pred, ref) -> torch.Tensor:
    mel = _mel(pred.device)
    lp = torch.log(mel(pred).clamp(min=MAG_FLOOR))
    lr = torch.log(mel(ref).clamp(min=MAG_FLOOR))
    return (lp - lr).abs().mean(dim=(1, 2))


# True for the items whose RMS is at least thresh (silent items are left out of the validation) -> bool [N]
def active_mask(ref, thresh=1e-3) -> torch.Tensor:
    return ref.pow(2).mean(-1).sqrt() >= thresh
