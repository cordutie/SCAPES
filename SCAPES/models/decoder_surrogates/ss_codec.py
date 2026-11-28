"""Runtime of the SpectroStream surrogate, used like the stock decoder: a streaming decoder with the contract of
audio_codec_wrappers (push, flush, reset, latency_samples) and a one-shot decode."""
import torch

from .ss_surrogate import SS_HOP, SS_LATENCY, SS_LATENT_DIM


class SSStreamingDecoder:
    """Keeps the last latent frames the network still looks at and runs it again over them with the new ones: the same
    samples as one pass over the whole sequence."""

    def __init__(self, codec, batch_size: int = 1):
        self.codec, self.batch_size = codec, batch_size
        self.latency_samples = SS_LATENCY
        self.keep = codec.model.receptive_latents - 1
        self.reset()

    def reset(self) -> None:
        self.past = torch.zeros(self.batch_size, SS_LATENT_DIM, 0, device=self.codec.device)

    # z [B, 256, n] -> [B, 2, n*1920], delayed by latency_samples
    def push(self, z: torch.Tensor) -> torch.Tensor:
        n = z.shape[-1]
        both = torch.cat([self.past, z.to(self.codec.device).float()], dim=-1)
        with torch.inference_mode():
            y = self.codec.model.render(both)[..., -n * SS_HOP:]
        self.past = both[..., max(both.shape[-1] - self.keep, 0):]
        return y.clamp(-1, 1)

    def flush(self) -> torch.Tensor:
        zeros = torch.zeros(self.batch_size, SS_LATENT_DIM, SS_LATENCY // SS_HOP, device=self.codec.device)
        return self.push(zeros)[..., :SS_LATENCY]


# z [B, 256, T] -> [B, 2, T*1920], time aligned with the audio (the latency removed)
def decode_whole(codec, z):
    stream = SSStreamingDecoder(codec, z.shape[0])
    return torch.cat([stream.push(z), stream.flush()], dim=-1)[..., SS_LATENCY:]
