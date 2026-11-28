"""Patience, the stop rule of every training: a validation value (lower is better) must beat the best by more than
min_delta (relative). After lr_patience validations without that the learning rate is multiplied by lr_factor (never
below min_lr); after `patience` of them the run ends."""
import math


class Patience:
    def __init__(self, tr, state=None):
        self.tr = tr
        self.state = state or {"best": math.inf, "mark": math.inf, "wait": 0, "lr_wait": 0, "scale": 1.0}

    # one validation; counting=False (a warm-up part of the run) only tracks the best -> True when it is the best so far
    def update(self, value, counting=True) -> bool:
        s = self.state
        better = value < s["best"]
        s["best"] = min(s["best"], value)
        if not counting:
            return better
        if value < s["mark"] * (1 - self.tr["min_delta"]):
            s["mark"], s["wait"], s["lr_wait"] = value, 0, 0
        else:
            s["wait"] += 1
            s["lr_wait"] += 1
            if s["lr_wait"] >= self.tr["lr_patience"]:
                s["scale"], s["lr_wait"] = s["scale"] * self.tr["lr_factor"], 0
        return better

    def lr(self) -> float:
        return max(self.tr["lr"] * self.state["scale"], self.tr["min_lr"])

    def out_of_patience(self) -> bool:
        return self.state["wait"] >= self.tr["patience"]
