"""Kernel distances between two sets of embeddings: the biased MMD^2 with a Gaussian kernel, and KAD = 1000 MMD^2."""
import torch


# biased V-statistic MMD^2 between ref [m, d] and gen [n, d]; bandwidth None: the median of the distances of ref
def mmd2(ref, gen, bandwidth=None) -> float:
    ref = torch.as_tensor(ref, dtype=torch.float64)
    gen = torch.as_tensor(gen, dtype=torch.float64)
    dxx = torch.cdist(ref, ref)
    dyy = torch.cdist(gen, gen)
    dxy = torch.cdist(ref, gen)
    if bandwidth is None:
        upper = torch.triu(torch.ones_like(dxx, dtype=torch.bool), diagonal=1)
        bandwidth = float(torch.median(dxx[upper]))
    s2 = 2 * float(bandwidth) ** 2

    def k(d):
        return torch.exp(-d.pow(2) / s2)
    value = k(dxx).mean() + k(dyy).mean() - 2 * k(dxy).mean()
    return float(value.clamp(min=0.0))


# KAD: 1000 times the MMD^2 with the median bandwidth of ref
def kad(ref, gen) -> float:
    return 1000 * mmd2(ref, gen)
