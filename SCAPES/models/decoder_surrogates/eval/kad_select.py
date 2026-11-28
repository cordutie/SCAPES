"""The selection value of an adversarial run: KAD (CLAP 2023) between the renders of the validation atoms and the real
audio of the same atoms. Lower is better. The validation loss of that stage does not rank the sound; this is measured
on whole renders, as heard. The real side is embedded once."""
import numpy as np
import torch

from ..window import compensation
from .evaluate import clap_by_file, kad_of, stream_renders

MAX_ATOMS_PER_STREAM = 256            # consecutive atoms of each stream (about 48 s)


class KadSelector:
    def __init__(self, cache, spec, device):
        from SCAPES.auxiliar.clap_wrapper import CLAPWrapper
        counts = torch.bincount(cache.stream.cpu(), minlength=len(cache.streams)).tolist()
        self.items = np.asarray([cache.first[s] + j for s, n in enumerate(counts)
                                 for j in range(min(n, MAX_ATOMS_PER_STREAM))], dtype=np.int64)
        self.cache, self.spec, self.device = cache, spec, device
        self.clap = CLAPWrapper(version="2023", use_cuda=device.type == "cuda")
        real = torch.stack([cache.audio[int(cache.starts[i]):int(cache.starts[i]) + spec.atom_samples].float().cpu()
                            for i in self.items])
        self.real = self.embed(real)

    def embed(self, atoms):
        by_file = clap_by_file(stream_renders(atoms, self.cache, self.items, self.spec), self.clap)
        return np.concatenate([by_file[f] for f in sorted(by_file)])

    @torch.no_grad()
    def __call__(self, model, batch=64) -> float:
        C, M = self.spec.atom_samples, self.spec.audible_samples
        window = compensation(self.spec, "linear").to(self.device)
        atoms = torch.zeros(len(self.items), C)
        model.eval()
        for k in range(0, len(self.items), batch):
            z, _ = self.cache.batch(self.items[k:k + batch])
            atoms[k:k + batch, C - M:] = (window * model(z.to(self.device)).clamp(-1, 1)).cpu()
        model.train()
        return float(kad_of(self.real, self.embed(atoms)))
