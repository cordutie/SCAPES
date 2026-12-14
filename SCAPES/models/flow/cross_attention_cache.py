"""Cross-attention with cached keys and values.

The memory (the encoded past) does not change during one generated unit: not between the ODE steps and not between the
conditional and the unconditional pass. Its keys and values per layer are projected once (project_memory) and reused
(attend_cached). The result equals nn.MultiheadAttention in eval mode up to rounding error."""
import torch
import torch.nn.functional as F


def _split_heads(x: torch.Tensor, nhead: int) -> torch.Tensor:
    B, L, d = x.shape
    return x.view(B, L, nhead, d // nhead).transpose(1, 2)


def project_memory(mha: torch.nn.MultiheadAttention, memory: torch.Tensor):
    """(k, v) of one layer, each [B, nhead, L, d_head]."""
    d = mha.embed_dim
    w, b = mha.in_proj_weight, mha.in_proj_bias
    k = F.linear(memory, w[d:2 * d], b[d:2 * d])
    v = F.linear(memory, w[2 * d:], b[2 * d:])
    return _split_heads(k, mha.num_heads), _split_heads(v, mha.num_heads)


def attend_cached(mha: torch.nn.MultiheadAttention, x: torch.Tensor, kv) -> torch.Tensor:
    """Cross-attention of x [B, T, d] over the cached (k, v); k and v may have batch 1 while x has batch B."""
    d = mha.embed_dim
    q = _split_heads(F.linear(x, mha.in_proj_weight[:d], mha.in_proj_bias[:d]), mha.num_heads)
    k, v = kv
    if k.size(0) != q.size(0):
        k, v = k.expand(q.size(0), -1, -1, -1), v.expand(q.size(0), -1, -1, -1)
    out = F.scaled_dot_product_attention(q, k, v)
    out = out.transpose(1, 2).reshape(x.size(0), x.size(1), d)
    return mha.out_proj(out)
