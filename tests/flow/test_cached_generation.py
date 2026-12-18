"""Cached cross-attention, batched guidance, the solvers and the schedules of generation."""
import math
import torch

from SCAPES.auxiliar.ode_solvers import SOLVERS, SCHEDULES, integrate, step_count, time_grid
from SCAPES.models.flow.FlowModel import FlowModel


def _model():
    torch.manual_seed(0)
    m = FlowModel(frame_dim=7, context_vector_dim=16, num_past_atoms=4, frames_per_atom=5, d_model=32, nhead=4,
                  num_layers=2, dim_feedforward=64).eval()
    for p in m.parameters():                                   # the output layer starts at zero: make the field non-trivial
        torch.nn.init.normal_(p, std=0.05) if p.dim() > 1 else None
    return m


def test_cached_attention_equals_multihead_attention():
    m = _model()
    past = torch.cat([torch.randn(1, 4, 5, 32), torch.zeros(1, 4, 5, 1)], -1)      # + the mask flag channel
    x, ctx, s = torch.randn(1, 5, 7), torch.randn(1, 16), torch.full((1, 1), 0.3)
    with torch.no_grad():
        mem, _ = m.prepare_memory(past)
        ref = m.transformer(x, mem, ctx, s)
        out = m.transformer(x, None, ctx, s, kv_cache=m.transformer.project_memory(mem))
    assert torch.allclose(ref, out, atol=1e-5)


def test_batched_guidance_equals_two_passes():
    m = _model()
    past = torch.cat([torch.randn(1, 4, 5, 32), torch.zeros(1, 4, 5, 1)], -1)      # + the mask flag channel
    x, ctx, s = torch.randn(1, 5, 7), torch.randn(1, 16), torch.full((1, 1), 0.6)
    with torch.no_grad():
        mem, _ = m.prepare_memory(past)
        cond = m.transformer(x, mem, ctx, s)
        unc = m.transformer(x, mem, torch.zeros_like(ctx), s)
        ref = unc + 3.0 * (cond - unc)
        out = m.vector_field(x, s, {"memory": mem, "kv": m.transformer.project_memory(mem), "clap": ctx, "cfg_scale": 3.0})
    assert torch.allclose(ref, out, atol=1e-5)


def test_step_counts_follow_the_model_calls():
    assert [step_count(k, 8) for k in SOLVERS] == [8, 4, 4, 2]
    assert step_count("rk4", 1) == 1


def test_schedules_are_increasing_grids_from_0_to_1():
    for name in SCHEDULES:
        g = time_grid(name, 6)
        assert g[0] == 0 and abs(g[-1] - 1) < 1e-12 and all(b > a for a, b in zip(g, g[1:]))


def test_every_solver_integrates_a_linear_field_exactly_enough():
    # dx/ds = x0-independent constant field c: the end point is x0 + c for every solver and schedule
    c = torch.tensor([[[0.5, -1.0]]])
    for solver in SOLVERS:
        for schedule in SCHEDULES:
            y = integrate(lambda x, s, ctx: c.expand_as(x), torch.zeros(1, 1, 2), {}, nfe=8, solver=solver, schedule=schedule)
            assert torch.allclose(y, c, atol=1e-5)


def test_first_half_guidance_rounds_up():
    seen = []
    def u(x, s, ctx):
        seen.append(ctx["cfg_active"])
        return torch.zeros_like(x)
    integrate(u, torch.zeros(1, 1, 2), {}, nfe=5, cfg_mode="first_half")
    assert seen == [True, True, True, False, False]
    seen.clear()
    integrate(u, torch.zeros(1, 1, 2), {}, nfe=4, cfg_mode="all")
    assert seen == [True] * 4


def _mask_model():  # same model; kept as a separate seed
    torch.manual_seed(1)
    m = FlowModel(frame_dim=7, context_vector_dim=16, num_past_atoms=4, frames_per_atom=5, d_model=32, nhead=4,
                  num_layers=2, dim_feedforward=64).eval()
    for p in m.parameters():
        torch.nn.init.normal_(p, std=0.05) if p.dim() > 1 else None
    return m


def _flagged(past, n_masked):
    flag = torch.zeros(*past.shape[:3], 1)
    flag[:, :n_masked] = 1
    return torch.cat([past, flag], -1)


def test_removing_masked_tokens_equals_the_key_mask():
    m = _mask_model()
    past = torch.randn(1, 4, 5, 32)
    x, ctx, s = torch.randn(1, 5, 7), torch.randn(1, 16), torch.full((1, 1), 0.4)
    for n_masked in [0, 1, 3, 4]:
        enc = _flagged(past, n_masked)
        with torch.no_grad():
            ref = m(x, s, ctx, enc)                                          # training path: key padding mask
            mem, pad = m.prepare_memory(enc)
            keep = int((~pad[0]).sum()) - 1
            mem2 = torch.cat([mem[:, :1], mem[:, mem.size(1) - keep:]], 1)   # generation path: tokens removed
            out = m.transformer(x, mem2, ctx, s, kv_cache=m.transformer.project_memory(mem2))
        assert torch.allclose(ref, out, atol=1e-5), n_masked


def test_masked_tokens_do_not_matter():
    m = _mask_model()
    a, b = torch.randn(1, 4, 5, 32), torch.randn(1, 4, 5, 32)
    b[:, 2:] = a[:, 2:]                                                      # only the two oldest atoms differ
    x, ctx, s = torch.randn(1, 5, 7), torch.randn(1, 16), torch.full((1, 1), 0.4)
    with torch.no_grad():
        assert torch.allclose(m(x, s, ctx, _flagged(a, 2)), m(x, s, ctx, _flagged(b, 2)), atol=1e-6)
        assert not torch.allclose(m(x, s, ctx, _flagged(a, 0)), m(x, s, ctx, _flagged(b, 0)), atol=1e-6)
