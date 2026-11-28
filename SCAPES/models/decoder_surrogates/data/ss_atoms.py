"""Reader of a SpectroStream cache (data/ss_cache.py), with the interface of AtomCache the trainer uses."""
import warnings
from pathlib import Path

import numpy as np
import torch

from ..ss_surrogate import SS_HOP, SS_LATENT_DIM


class _Latents:
    """cache.latent[items] -> [B, 256, T] (what the trainer takes the normalisation from)."""

    def __init__(self, cache):
        self.cache = cache

    def __getitem__(self, items):
        return self.cache.windows(items)


class SSCache:
    def __init__(self, path, d, device="cpu"):
        self.device = torch.device(device)
        mapped = {}
        for key in ("audio", "latent"):
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message=".*not writable.*")
                mapped[key] = torch.from_numpy(np.memmap(Path(path).parent / d[key]["file"], dtype=np.float16,
                                                         mode="r", shape=tuple(d[key]["shape"])))
        self.audio = mapped["audio"].to(self.device)
        self.frames = mapped["latent"].to(self.device)
        for key in ("z_at", "starts", "stream", "channel"):
            setattr(self, key, d[key].to(self.device))
        self.streams, self.warmup, self.output = d["streams"], d["warmup"], d["output"]
        self.latent = _Latents(self)

    def __len__(self) -> int:
        return len(self.z_at)

    def windows(self, items):
        items = torch.as_tensor(items, dtype=torch.long, device=self.device)
        idx = self.z_at[items][:, None] + torch.arange(self.warmup + self.output, device=self.device)[None]
        return self.frames[idx].transpose(1, 2).float()

    # z [B, 257, T] (the last row: the channel) and the target of that channel under the loss [B, output*1920]
    def batch(self, items):
        items = torch.as_tensor(items, dtype=torch.long, device=self.device)
        z = self.windows(items)
        channel = self.channel[items].float()[:, None, None].expand(-1, 1, z.shape[-1])
        idx = self.starts[items][:, None] + torch.arange(self.output * SS_HOP, device=self.device)[None]
        return torch.cat([z, channel], dim=1), self.audio[idx].float()

    def file_of(self, item: int) -> str:
        return self.streams[int(self.stream[item])]["file"]
