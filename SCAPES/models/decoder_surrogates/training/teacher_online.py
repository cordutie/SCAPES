"""The stock music2latent decoder as a teacher, batched, with the start noise chosen by the caller."""
import torch

from audio_codec_wrappers.codecs import music2latent as wrapper

NOISE_BINS = 1024


class OnlineTeacher:
    def __init__(self, device):
        from SCAPES.codecs import get_codec
        self.gen = get_codec("music2latent", device).encdec.gen.eval()
        self.u, self.audio = wrapper.m2l_utils, wrapper.m2l_audio
        self.rescale = wrapper.m2l_hparams_inference.sigma_rescale
        self.sigma = self.u.get_sigma(2, 2)                          # the single step starts at sigma max
        self.sigma_max = float(self.sigma)
        self.device = torch.device(device)

    # z [B, 64, A] raw latents, noise [B, 2, 1024, 8A] unit normal -> audio [B, 4096 A], clamped to +-1
    @torch.no_grad()
    def __call__(self, z, noise):
        # the network itself, in fp16 on a GPU (mean difference to fp32 about 1e-4, 20 % faster)
        with torch.autocast("cuda", dtype=torch.float16, enabled=z.device.type == "cuda"):
            rep = self.gen(z * self.rescale, noise * self.sigma_max, self.sigma)
        return self.audio.to_waveform(rep.float())[:, :4096 * z.shape[-1]]


# unit normal noise [len(seeds), 2, 1024, frames]; one generator per seed, so a seed always gives the same noise
def noise_for(seeds, frames, device):
    g = torch.Generator(device)
    return torch.stack([torch.randn(2, NOISE_BINS, frames, generator=g.manual_seed(int(s)), device=device) for s in seeds])
