"""Runtime decoder: a decoder.pt file used like the music2latent decoder (latents in, one atom of audio out)."""
import torch

from .geometry import AtomSpec
from .m2l_surrogate import build_model
from .ss_codec import SSStreamingDecoder, decode_whole
from .window import compensation

FORMAT = "scapes-surrogate-v1"
# atom lengths one decoder serves besides its own: 6 latents (10 Hz), 8 (5 Hz) and 11 (2 Hz); the 1-D families take any of them
SHARED_ATOMS = (6, 8, 11)
SHARED_FAMILIES = ("convnext", "resnet")


class SurrogateCodec:
    """A decoder.pt of either codec. For music2latent: decode atoms. For SpectroStream: streaming_decoder and decode."""

    def __init__(self, path, device="cpu"):
        d = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(d, dict) or d.get("format") != FORMAT:
            raise ValueError(f"{path} is not a surrogate decoder file")
        self.device = torch.device(device)
        self.model = build_model(d["config"]).to(self.device)
        self.model.load_state_dict(d["state_dict"])
        self.model.eval()
        self.meta = d["meta"]
        self.streaming = self.meta.get("codec") == "spectrostream"
        if self.streaming:
            self.spec = self.model.spec
            return
        self.spec = AtomSpec(new_latents=self.meta["new_latents"])
        self.window = compensation(self.spec, self.meta["window"]).to(self.device)

    def streaming_decoder(self, batch_size: int = 1):
        if not self.streaming:
            raise ValueError("only a SpectroStream surrogate decodes as a stream")
        return SSStreamingDecoder(self, batch_size)

    # the atom spec of an atom of T latents; an error when this decoder does not serve it
    def spec_of(self, T) -> AtomSpec:
        if T == self.spec.atom_latents:
            return self.spec
        if self.model.cfg.family in SHARED_FAMILIES and self.model.cfg.context and T in SHARED_ATOMS:
            return AtomSpec(new_latents=T - 6 if T > 6 else 1)     # 4 overlapped and 2 crossfade latents (1 at 10 Hz)
        raise ValueError(f"expected {self.spec.atom_latents} latents per atom, got {T}")

    # z [B, 128, T] with T = atom_latents -> [B, 2, atom_samples]: zeros, then compensation * clamp(f(z), -1, 1)
    # in the last M samples. scale is ignored; seed only matters for a model with a noise input.
    def decode(self, z, scale=None, seed=0):
        if self.streaming:
            return decode_whole(self, z)
        spec = self.spec_of(z.shape[-1])
        C, M = spec.atom_samples, spec.audible_samples
        window = self.window if spec == self.spec else compensation(spec, self.meta["window"]).to(self.device)
        with torch.inference_mode():
            z = z.to(self.device).float()
            y = torch.zeros(z.shape[0], 2, C, device=self.device)
            noise = None
            if self.model.cfg.noise:
                g = torch.Generator(self.device).manual_seed(int(seed or 0))
                noise = torch.randn(2 * z.shape[0], 2, 1024, 8 * z.shape[-1], generator=g, device=self.device)
            y[..., C - M:] = window * self.model.decode_stereo(z, noise).clamp(-1, 1)
        return y
