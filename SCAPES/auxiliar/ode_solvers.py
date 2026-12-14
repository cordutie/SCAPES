"""Fixed-step ODE integration of the flow from s = 0 (noise) to s = 1, for generation.

solver:   euler (1 model call per step), midpoint and heun (2), rk4 (4). The budget nfe is a number of model calls (a call
          is one batched pass, with or without guidance), so euler takes nfe steps, midpoint and heun nfe // 2, rk4 nfe // 4
          (at least one step each).
schedule: where the steps fall in [0, 1]: uniform, late (steps crowd near the data end), early (near the noise end),
          cosine (both ends).
cfg_mode: all (guidance on every call) or first_half (only on the first ceil(steps / 2) steps)."""
import math
import torch

SOLVERS = {"euler": 1, "midpoint": 2, "heun": 2, "rk4": 4}      # model calls per step
SCHEDULES = ("uniform", "late", "early", "cosine")
CFG_MODES = ("all", "first_half")


def step_count(solver: str, nfe: int) -> int:
    if solver not in SOLVERS:
        raise ValueError(f"solver must be one of {list(SOLVERS)}, got {solver!r}")
    return max(1, nfe // SOLVERS[solver])


def time_grid(schedule: str, steps: int):
    """steps + 1 increasing points from 0 to 1 (python floats)."""
    u = [i / steps for i in range(steps + 1)]
    if schedule == "uniform":
        return u
    if schedule == "late":      # dense near 1
        return [1 - (1 - x) ** 2 for x in u]
    if schedule == "early":     # dense near 0
        return [x ** 2 for x in u]
    if schedule == "cosine":
        return [0.5 - 0.5 * math.cos(math.pi * x) for x in u]
    raise ValueError(f"schedule must be one of {SCHEDULES}, got {schedule!r}")


@torch.no_grad()
def integrate(u, x0, context, nfe=16, solver="euler", schedule="uniform", cfg_mode="all"):
    """u(x, s [B, 1], context) -> velocity. context['cfg_active'] is set per step for cfg_mode."""
    if cfg_mode not in CFG_MODES:
        raise ValueError(f"cfg_mode must be one of {CFG_MODES}, got {cfg_mode!r}")
    steps = step_count(solver, nfe)
    grid = time_grid(schedule, steps)
    last_guided = math.ceil(steps / 2) if cfg_mode == "first_half" else steps
    x = x0
    B = x.size(0)

    def f(xx, t):
        return u(xx, torch.full((B, 1), float(t), device=x.device, dtype=x.dtype), context)

    for i in range(steps):
        context["cfg_active"] = i < last_guided
        t0, t1 = grid[i], grid[i + 1]
        h = t1 - t0
        if solver == "euler":
            x = x + h * f(x, t0)
        elif solver == "midpoint":
            k1 = f(x, t0)
            x = x + h * f(x + 0.5 * h * k1, t0 + 0.5 * h)
        elif solver == "heun":
            k1 = f(x, t0)
            k2 = f(x + h * k1, t1)
            x = x + 0.5 * h * (k1 + k2)
        else:
            k1 = f(x, t0)
            k2 = f(x + 0.5 * h * k1, t0 + 0.5 * h)
            k3 = f(x + 0.5 * h * k2, t0 + 0.5 * h)
            k4 = f(x + h * k3, t1)
            x = x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    context.pop("cfg_active", None)
    return x
