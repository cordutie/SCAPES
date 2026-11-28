"""Phase loss: how far the phase, and its differences along frequency and time, are from the target's."""
import torch


# S_pred, S_target complex [..., bins, frames] -> sum of mean(-cos(error)) over the three, in [-3, 3]
def phase_loss(S_pred, S_target) -> torch.Tensor:
    p, t = torch.angle(S_pred), torch.angle(S_target)
    total = -torch.cos(p - t).mean()
    for dim in (-2, -1):
        total = total - torch.cos(p.diff(dim=dim) - t.diff(dim=dim)).mean()
    return total
