"""Runtime decoder: a decoder.pt file used like the music2latent decoder (latents in, one atom of audio out)."""
import torch

from .geometry import AtomSpec
from .m2l_surrogate import build_model
from .window import compensation

FORMAT = "scapes-surrogate-v1"


class SurrogateCodec:
    def __init__(self, path, device="cpu"):
        d = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(d, dict) or d.get("format") != FORMAT:
            raise ValueError(f"{path} is not a surrogate decoder file")
        self.device = torch.device(device)
        self.model = build_model(d["config"]).to(self.device)
        self.model.load_state_dict(d["state_dict"])
        self.model.eval()
        self.meta = d["meta"]
        self.spec = AtomSpec(new_latents=self.meta["new_latents"])
        self.window = compensation(self.spec, self.meta["window"]).to(self.device)

    # z [B, 128, T] with T = atom_latents -> [B, 2, atom_samples]: zeros, then compensation * clamp(f(z), -1, 1)
    # in the last M samples. scale is ignored; seed only matters for a model with a noise input.
    def decode(self, z, scale=None, seed=0):
        if z.shape[-1] != self.spec.atom_latents:
            raise ValueError(f"expected {self.spec.atom_latents} latents per atom, got {z.shape[-1]}")
        C, M = self.spec.atom_samples, self.spec.audible_samples
        with torch.inference_mode():
            z = z.to(self.device).float()
            y = torch.zeros(z.shape[0], 2, C, device=self.device)
            noise = None
            if self.model.cfg.noise:
                g = torch.Generator(self.device).manual_seed(int(seed or 0))
                noise = torch.randn(2 * z.shape[0], 2, 1024, 8 * z.shape[-1], generator=g, device=self.device)
            y[..., C - M:] = self.window * self.model.decode_stereo(z, noise).clamp(-1, 1)
        return y
