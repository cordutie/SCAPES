"""Atom geometry of the surrogate: sizes in latents and samples for n new latents per atom."""
from dataclasses import dataclass

# audio sample rate, music2latent samples per latent, latent channels of one audio channel
SAMPLE_RATE = 44100
LATENT_SAMPLES = 4096
LATENT_DIM = 64


@dataclass(frozen=True)
class AtomSpec:
    new_latents: int = 2

    # crossfade in latents: at most 2, and no more than the new latents
    @property
    def crossfade_latents(self) -> int:
        return min(2, self.new_latents)

    # latents of the atom that come from the previous atom
    @property
    def overlapped_latents(self) -> int:
        return 4

    # all latents of one atom
    @property
    def atom_latents(self) -> int:
        return self.overlapped_latents + self.crossfade_latents + self.new_latents

    # samples of one atom (the input of the codec)
    @property
    def atom_samples(self) -> int:
        return LATENT_SAMPLES * self.atom_latents

    # samples between two atom starts
    @property
    def hop_samples(self) -> int:
        return LATENT_SAMPLES * self.new_latents

    # samples of the crossfade
    @property
    def crossfade_samples(self) -> int:
        return LATENT_SAMPLES * self.crossfade_latents

    # samples of one atom that are audible (the last ones)
    @property
    def audible_samples(self) -> int:
        return LATENT_SAMPLES * (self.crossfade_latents + self.new_latents)
