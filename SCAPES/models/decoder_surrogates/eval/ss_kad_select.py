"""KadSelector for a SpectroStream cache: the items of a stream follow each other without gaps, so their outputs joined
are a render of it. KAD (CLAP 2023) between the renders and the real audio of the same items; lower is better."""
import numpy as np
import torch

from ..ss_surrogate import SS_SAMPLE_RATE
from .evaluate import kad_of

MAX_STREAMS = 128
MAX_ITEMS_PER_STREAM = 72              # about 46 s
WINDOW, HOP = 2 * SS_SAMPLE_RATE, SS_SAMPLE_RATE


class SSKadSelector:
    def __init__(self, cache, device):
        from SCAPES.auxiliar.clap_wrapper import CLAPWrapper
        stream = cache.stream.cpu().numpy()
        ids = np.unique(stream)
        ids = ids[np.unique(np.linspace(0, len(ids) - 1, min(len(ids), MAX_STREAMS)).astype(int))]
        self.groups = [np.where(stream == s)[0][:MAX_ITEMS_PER_STREAM] for s in ids]
        self.groups = [g for g in self.groups if len(g) * cache.output * 1920 >= WINDOW]
        self.cache, self.device = cache, device
        self.clap = CLAPWrapper(version="2023", use_cuda=device.type == "cuda")
        self.real = self.embed([cache.batch(g)[1].reshape(-1).cpu() for g in self.groups])

    def embed(self, renders):
        out = []
        for x in renders:
            starts = range(0, len(x) - WINDOW + 1, HOP)
            win = torch.stack([x[s:s + WINDOW] for s in starts])[:, None, :]
            emb = self.clap.compute_embedding(win, og_sr=SS_SAMPLE_RATE, random_extension=False)
            out.append(torch.as_tensor(emb).detach().cpu().double().numpy())
        return np.concatenate(out)

    @torch.no_grad()
    def __call__(self, model, batch=32) -> float:
        model.eval()
        renders = []
        for g in self.groups:
            parts = [model(self.cache.batch(g[k:k + batch])[0].to(self.device)).clamp(-1, 1).cpu()
                     for k in range(0, len(g), batch)]
            renders.append(torch.cat(parts).reshape(-1))
        model.train()
        return float(kad_of(self.real, self.embed(renders)))
