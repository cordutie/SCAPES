from typing import Optional

import torch
import torch.nn as nn
from SCAPES.models.flow.PosEnc import MemoryPositionalEncoding, RotaryEmbedding
from SCAPES.models.flow.cross_attention_cache import project_memory, attend_cached
from SCAPES.auxiliar.ode_solvers import integrate
from SCAPES.data.config_loader import TrainingConfig
import json


def load_flow_model(checkpoint_path, json_path, device="cpu"):
    with open(json_path, 'r') as f:
        config = json.load(f)

    model = FlowModel(
        frame_dim=config.get("frame_dim", 129),
        context_vector_dim=config.get("context_vector_dim", 1024),
        num_past_atoms=config.get("num_past_atoms", 5),
        frames_per_atom=config.get("frames_per_atom", 21),
        d_model=config.get("d_model", 256),
        nhead=config.get("nhead", 8),
        num_layers=config.get("num_layers", 6),
        dim_feedforward=config.get("dim_feedforward", 1024),
        memory_frames=config.get("memory_frames", None),
        device=device
    )

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)

    model.eval()
    return model.to(device)


class AdaLN(nn.Module):
    def __init__(self, d_model, cond_dim, device=None):
        super().__init__()
        self.norm = nn.LayerNorm(d_model, elementwise_affine=False, device=device)
        self.proj = nn.Linear(cond_dim, d_model * 2, device=device)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x, cond):
        gamma, beta = self.proj(cond).chunk(2, dim=-1)
        gamma = gamma.unsqueeze(1)
        beta = beta.unsqueeze(1)
        return self.norm(x) * (1 + gamma) + beta


class TransformerLayer(nn.Module):
    def __init__(self, d_model: int, nhead: int, dim_feedforward: int, cond_dim: int, dropout: float = 0.1, device=None):
        super().__init__()

        self.norm1 = AdaLN(d_model, cond_dim, device=device)
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True, device=device)

        self.norm2 = AdaLN(d_model, cond_dim, device=device)
        self.cross_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True, device=device)

        self.norm3 = AdaLN(d_model, cond_dim, device=device)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, dim_feedforward, device=device),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model, device=device),
            nn.Dropout(dropout)
        )

    def project_memory(self, memory: torch.Tensor):
        return project_memory(self.cross_attn, memory)

    def forward(self, x: torch.Tensor, memory: Optional[torch.Tensor], cond: torch.Tensor, kv=None,
                memory_pad: Optional[torch.Tensor] = None) -> torch.Tensor:
        x_norm = self.norm1(x, cond)
        attn_out, _ = self.self_attn(x_norm, x_norm, x_norm)
        x = x + attn_out

        x_norm = self.norm2(x, cond)
        if kv is not None:      # generation: keys and values of the memory, projected once per unit
            cross_out = attend_cached(self.cross_attn, x_norm, kv)
        else:
            cross_out, _ = self.cross_attn(x_norm, memory, memory, key_padding_mask=memory_pad)
        x = x + cross_out

        x_norm = self.norm3(x, cond)
        ffn_out = self.ffn(x_norm)
        x = x + ffn_out

        return x


class VectorField(nn.Module):
    def __init__(
        self,
        frame_dim: int = 128,
        d_model: int = 256,
        nhead: int = 8,
        num_layers: int = 6,
        dim_feedforward: int = 1024,
        context_dim: int = 1024,
        max_atom_frames: int = 21,
        device=None
    ):
        super().__init__()
        self.d_model = d_model

        self.target_proj = nn.Linear(frame_dim, d_model, device=device)
        self.target_rope = RotaryEmbedding(d_model, max_position=max_atom_frames+1)

        cond_dim = d_model
        self.time_mlp = nn.Sequential(
            nn.Linear(1, d_model, device=device),
            nn.GELU(),
            nn.Linear(d_model, cond_dim, device=device)
        )
        self.context_mlp = nn.Sequential(
            nn.Linear(context_dim, d_model, device=device),
            nn.GELU(),
            nn.Linear(d_model, cond_dim, device=device)
        )

        self.layers = nn.ModuleList([
            TransformerLayer(d_model, nhead, dim_feedforward, cond_dim, device=device)
            for _ in range(num_layers)
        ])

        self.final_norm = AdaLN(d_model, cond_dim, device=device)
        self.output_proj = nn.Linear(d_model, frame_dim, device=device)

        nn.init.zeros_(self.output_proj.weight)
        nn.init.zeros_(self.output_proj.bias)

    def forward(
        self,
        noisy_target: torch.Tensor,
        precomputed_memory: Optional[torch.Tensor],
        context_vector: torch.Tensor,
        s: torch.Tensor,
        kv_cache=None,
        memory_pad: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, T_new, _ = noisy_target.shape

        t_emb = self.time_mlp(s)
        c_emb = self.context_mlp(context_vector)
        cond = t_emb + c_emb

        x = self.target_proj(noisy_target)
        x_fake_4d = x.unsqueeze(1)
        x_fake_4d = self.target_rope.apply_rotary(x_fake_4d)
        x = x_fake_4d.squeeze(1)

        for i, layer in enumerate(self.layers):
            x = layer(x, memory=precomputed_memory, cond=cond, kv=None if kv_cache is None else kv_cache[i],
                      memory_pad=memory_pad)

        x = self.final_norm(x, cond)
        velocity_field = self.output_proj(x)
        return velocity_field

    def project_memory(self, memory: torch.Tensor):
        return [layer.project_memory(memory) for layer in self.layers]


class FlowModel(nn.Module):
    def __init__(
        self,
        config: Optional[TrainingConfig] = None,
        *,
        frame_dim: int = 128,
        context_vector_dim: int = 1024,
        num_past_atoms: int = 20,
        frames_per_atom: int = 21,
        d_model: int = 256,
        nhead: int = 8,
        num_layers: int = 6,
        dim_feedforward: int = 1024,
        memory_frames: Optional[int] = None,
        device=None,
        past_mode: str = "null",
        **kwargs
    ):
        if config is not None:
            past_mode = getattr(config, "past_mode", past_mode)
            d_model = config.d_model
            nhead = config.nhead
            num_layers = config.num_layers
            dim_feedforward = config.dim_feedforward

        super().__init__()

        # Frames of each past unit in the memory: the atom length in atoms mode (V1), the window W in AR mode.
        # None keeps V1's shapes (memory_frames = frames_per_atom).
        if memory_frames is None:
            memory_frames = frames_per_atom
        self.memory_frames = memory_frames

        # past_mode "null": the dropped (oldest) past is the learned null embedding. "mask": it is not attended at all (a key
        # mask in training, the tokens removed in generation); one learned sink token always stays, so that no past is possible.
        # In "mask" mode the encoded past carries a flag channel (1 = masked) after its d_model channels.
        if past_mode not in ("null", "mask"):
            raise ValueError(f"past_mode must be 'null' or 'mask', got {past_mode!r}")
        self.past_mode = past_mode
        if past_mode == "mask":
            self.sink = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.null_past_embed = nn.Parameter(torch.randn(1, 1, memory_frames, d_model) * 0.02)

        self.memory_pos_enc = MemoryPositionalEncoding(
            d_model=d_model,
            n_atoms_max=num_past_atoms + 5,
            max_atom_frames=memory_frames + 5
        )

        self.transformer = VectorField(
            frame_dim=frame_dim,
            d_model=d_model,
            nhead=nhead,
            num_layers=num_layers,
            dim_feedforward=dim_feedforward,
            context_dim=context_vector_dim,
            max_atom_frames=frames_per_atom,
            device=device
        )

    # -> (memory [B, L, d], key padding mask [B, L] or None)
    def prepare_memory(self, encoded_past: torch.Tensor):
        if self.past_mode != "mask":
            return self.memory_pos_enc(encoded_past), None
        flag, encoded_past = encoded_past[..., -1], encoded_past[..., :-1]
        memory = self.memory_pos_enc(encoded_past)
        B = memory.size(0)
        pad = torch.cat([torch.zeros(B, 1, dtype=torch.bool, device=memory.device), flag.flatten(1) > 0.5], 1)
        return torch.cat([self.sink.expand(B, -1, -1), memory], 1), pad

    def forward(self, x_t, s, context_vector, encoded_past):
        memory, pad = self.prepare_memory(encoded_past)
        return self.transformer(x_t, memory, context_vector, s, memory_pad=pad)

    # context_dict: memory, kv (cached keys/values of the memory), clap, cfg_scale, cfg_active (False: this call skips the
    # unconditional pass), prefix. The conditional and the unconditional pass run as one batch of 2.
    def vector_field(self, x, s, context_dict):
        memory = context_dict['memory']
        kv = context_dict.get('kv')
        pad = context_dict.get('pad')
        clap_context = context_dict['clap']
        cfg_scale = context_dict.get('cfg_scale', 1.0)   # 1.0: guidance off
        use_cfg = cfg_scale != 1.0 and context_dict.get('cfg_active', True)
        prefix = context_dict.get('prefix', None)

        # With a prefix the transformer sees cat([prefix, x]) and only the last positions (those of x) are used
        if prefix is not None:
            x = torch.cat([prefix, x], dim=1)
            o = prefix.size(1)
        else:
            o = 0

        if not use_cfg:
            return self.transformer(x, memory, clap_context, s, kv_cache=kv, memory_pad=pad)[:, o:]

        B = x.size(0)
        out = self.transformer(torch.cat([x, x], 0), memory, torch.cat([clap_context, torch.zeros_like(clap_context)], 0),
                               torch.cat([s, s], 0), kv_cache=kv,
                               memory_pad=None if pad is None else torch.cat([pad, pad], 0))[:, o:]
        v_cond, v_uncond = out[:B], out[B:]
        return v_uncond + cfg_scale * (v_cond - v_uncond)

    # prefix: None or [B, o, frame_dim], clean frames fed before x at every vector-field evaluation (AR fallback).
    # x0 and the result are [B, U, frame_dim]; prefix=None is V1's behaviour.
    # solver / schedule / cfg_mode: see SCAPES.auxiliar.ode_solvers (defaults: Euler, uniform steps, guidance on every step).
    @torch.no_grad()
    def generate(self, x0, encoded_past, clap_context, max_nfe=16, cfg_scale=1.0, prefix=None,
                 solver="euler", schedule="uniform", cfg_mode="all"):
        memory, pad = self.prepare_memory(encoded_past)
        if pad is not None and pad.any():       # masked tokens are the oldest ones: remove them (the same softmax, fewer tokens)
            if memory.size(0) != 1:
                raise NotImplementedError("generation with a masked past needs batch 1")
            keep = int((~pad[0]).sum()) - 1                # real tokens kept (the sink is not one)
            memory = torch.cat([memory[:, :1], memory[:, memory.size(1) - keep:]], 1)
        context_dict = {
            'memory': memory,
            'kv': self.transformer.project_memory(memory),
            'clap': clap_context,
            'cfg_scale': cfg_scale,
            'prefix': prefix
        }
        return integrate(self.vector_field, x0, context_dict, nfe=max_nfe, solver=solver, schedule=schedule, cfg_mode=cfg_mode)
