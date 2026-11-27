"""Spectral loss: multi-resolution spectral convergence and log magnitude, plus a log mel distance."""
import torch
import torch.nn as nn
import torchaudio

MAG_FLOOR = 1e-5


# magnitude of the STFT of x [B, M] at one resolution: window n_fft, hop n_fft/4, periodic Hann, clamped
def _magnitude(x, n_fft):
    window = torch.hann_window(n_fft, device=x.device)
    S = torch.stft(x, n_fft=n_fft, hop_length=n_fft // 4, window=window, return_complex=True)
    return S.abs().clamp(min=MAG_FLOOR)


class SpectralLoss(nn.Module):
    def __init__(self, mel_weight=1.0, resolutions=(512, 1024, 2048, 4096)):
        super().__init__()
        self.mel_weight = mel_weight
        self.resolutions = tuple(resolutions)
        self.mel = torchaudio.transforms.MelSpectrogram(sample_rate=44100, n_fft=2048, hop_length=512,
                                                        n_mels=128, power=1.0)

    # pred, target [B, M] -> dict of scalars; sc is relative to the target (Frobenius norm over the whole batch)
    def forward(self, pred, target):
        sc, logmag = 0.0, 0.0
        for n in self.resolutions:
            ap, at = _magnitude(pred, n), _magnitude(target, n)
            sc = sc + torch.linalg.vector_norm(ap - at) / torch.linalg.vector_norm(at)
            logmag = logmag + (torch.log(ap) - torch.log(at)).abs().mean()
        sc = sc / len(self.resolutions)
        logmag = logmag / len(self.resolutions)
        mel_p = torch.log(self.mel(pred).clamp(min=MAG_FLOOR))
        mel_t = torch.log(self.mel(target).clamp(min=MAG_FLOOR))
        mel = (mel_p - mel_t).abs().mean()
        total = sc + logmag + self.mel_weight * mel
        return {"sc": sc, "logmag": logmag, "mel": mel, "total": total}
