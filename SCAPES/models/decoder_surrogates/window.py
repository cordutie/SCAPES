"""Join compensation: the factor that turns the renderer's equal-power crossfade into a linear one (or leaves it)."""
import math

import torch

from .geometry import AtomSpec


# float32 [M] over the audible part of one atom. "equal_power": ones. "linear": the rise is divided by sin and the
# fall by cos (kappa of the design), so that rise * kappa = i/X and fall * kappa = 1 - i/X; ones between the fades.
def compensation(spec: AtomSpec, window: str) -> torch.Tensor:
    M, H, X = spec.audible_samples, spec.hop_samples, spec.crossfade_samples
    if window == "equal_power":
        return torch.ones(M)
    if window != "linear":
        raise ValueError(f"window must be linear or equal_power, not {window!r}")
    i = torch.arange(1, X, dtype=torch.float64)
    # at i = 0 the limit of (i/X) / sin(pi i / 2X) is 2/pi
    rise = torch.cat([torch.tensor([2 / math.pi], dtype=torch.float64),
                      (i / X) / torch.sin(math.pi * i / (2 * X))])
    j = torch.arange(X, dtype=torch.float64)
    fall = (1 - j / X) / torch.cos(math.pi * j / (2 * X))
    middle = torch.ones(H - X, dtype=torch.float64)
    return torch.cat([rise, middle, fall]).float()
