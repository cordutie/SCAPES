"""Join profile: the level of a rendered signal against the reference in each part of the hop (the 5 Hz join ripple)."""
import numpy as np
import torch


# rendered, reference [ch, N]: bin b holds the samples t with (t % hop) * bins // hop == b; the level of a bin is
# 10 log10 of the power ratio over the bin. Returns (level_db [bins], ripple_db = max - min of the levels).
def join_profile(rendered, reference, hop, bins=16):
    r = torch.as_tensor(rendered, dtype=torch.float64)
    ref = torch.as_tensor(reference, dtype=torch.float64)
    N = r.shape[-1]
    index = (torch.arange(N) % hop) * bins // hop
    num = torch.zeros(bins, dtype=torch.float64).index_add_(0, index, r.pow(2).sum(0))
    den = torch.zeros(bins, dtype=torch.float64).index_add_(0, index, ref.pow(2).sum(0))
    level = 10 * torch.log10(num / den)
    return level.numpy(), float(level.max() - level.min())
