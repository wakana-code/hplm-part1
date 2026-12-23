```

#### FILE: hplm/model/layers.py
```python
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x):
        dtype = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return (x * self.weight.float()).to(dtype)


class Rotary(nn.Module):
    def __init__(self, head_dim, max_len=4096, base=10000.0):
        super().__init__()
        inv = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
        freqs = torch.outer(torch.arange(max_len).float(), inv)
        self.register_buffer("cos", freqs.cos(), persistent=False)
        self.register_buffer("sin", freqs.sin(), persistent=False)

    def forward(self, x, pos):
        cos = self.cos[pos][None, None]
        sin = self.sin[pos][None, None]
        x1, x2 = x[..., 0::2].float(), x[..., 1::2].float()
        out = torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1).flatten(-2)
        return out.type_as(x)


def self_attn_mask(valid, causal):
    """valid [N,L] -> bool mask [N,1,L,L]（True=参照可）。対角は常に許可して NaN を防ぐ"""
    L = valid.shape[1]
    allow = valid[:, None, None, :]
    if causal:
        tri = torch.ones(L, L, dtype=torch.bool, device=valid.device).tril()
        allow = allow & tri
    eye = torch.eye(L, dtype=torch.bool, device=valid.device)
    return allow | eye


def key_mask(valid):
    """valid [N,Lk] -> [N,1,1,Lk]。全て無効な行は先頭キーだけ許可"""
    v = valid.clone()
    v[:, 0] |= ~valid.any(-1)
    return v[:, None, None, :]


class Attention(nn.Module):
    def __init__(self, d, n_heads, dropout=0.0):
        super().__init__()
        assert d % n_heads == 0
        self.h = n_heads
        self.dh = d // n_heads
        self.dropout = dropout
        self.q = nn.Linear(d, d, bias=False)
        self.kv = nn.Linear(d, 2 * d, bias=False)
        self.o = nn.Linear(d, d, bias=False)

    def forward(self, x, mem=None, mask=None, rope=None, pos=None):
        B, Lq, D = x.shape
        src = x if mem is None else mem
        Lk = src.shape[1]
        q = self.q(x).view(B, Lq, self.h, self.dh).transpose(1, 2)
        k, v = self.kv(src).view(B, Lk, 2, self.h, self.dh).permute(2, 0, 3, 1, 4)
        if rope is not None:
            q = rope(q, pos)
            k = rope(k, pos)
        y = F.scaled_dot_product_attention(
            q, k, v, attn_mask=mask, dropout_p=self.dropout if self.training else 0.0
        )
        return self.o(y.transpose(1, 2).reshape(B, Lq, D))


class SwiGLU(nn.Module):
    def __init__(self, d, ratio):
        super().__init__()
        h = int(d * ratio)
        h = (h + 63) // 64 * 64
        self.w12 = nn.Linear(d, 2 * h, bias=False)
        self.w3 = nn.Linear(h, d, bias=False)

    def forward(self, x):
        a, b = self.w12(x).chunk(2, dim=-1)
        return self.w3(F.silu(a) * b)


class Block(nn.Module):
    def __init__(self, cfg, cross=False):
        super().__init__()
        d = cfg.d_model
        self.n1 = RMSNorm(d)
        self.attn = Attention(d, cfg.n_heads, cfg.dropout)
        self.cross = cross
        if cross:
            self.nc = RMSNorm(d)
            self.xattn = Attention(d, cfg.n_heads, cfg.dropout)
        self.n2 = RMSNorm(d)
        self.mlp = SwiGLU(d, cfg.mlp_ratio)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x, mask, rope, pos, mem=None, mem_mask=None):
        x = x + self.drop(self.attn(self.n1(x), mask=mask, rope=rope, pos=pos))
        if self.cross:
            x = x + self.drop(self.xattn(self.nc(x), mem=mem, mask=mem_mask))
        x = x + self.drop(self.mlp(self.n2(x)))
        return x


class Transformer(nn.Module):
    def __init__(self, cfg, n_layers, cross=False, max_len=4096):
        super().__init__()
        self.rope = Rotary(cfg.d_model // cfg.n_heads, max_len)
        self.blocks = nn.ModuleList(Block(cfg, cross) for _ in range(n_layers))
        self.norm = RMSNorm(cfg.d_model)
        self.grad_checkpoint = cfg.grad_checkpoint

    def forward(self, x, mask, mem=None, mem_mask=None):
        pos = torch.arange(x.shape[1], device=x.device)
        for blk in self.blocks:
            if self.grad_checkpoint and self.training:
                x = checkpoint(blk, x, mask, self.rope, pos, mem, mem_mask, use_reentrant=False)
            else:
                x = blk(x, mask, self.rope, pos, mem, mem_mask)
        return self.norm(x)


class PoolLayer(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        d = cfg.d_model
        self.nq = RMSNorm(d)
        self.xattn = Attention(d, cfg.n_heads, cfg.dropout)
        self.ns = RMSNorm(d)
        self.sattn = Attention(d, cfg.n_heads, cfg.dropout)
        self.nm = RMSNorm(d)
        self.mlp = SwiGLU(d, cfg.mlp_ratio)

    def forward(self, x, mem, mem_mask):
        x = x + self.xattn(self.nq(x), mem=mem, mask=mem_mask)
        x = x + self.sattn(self.ns(x))
        return x + self.mlp(self.nm(x))


class AttnPool(nn.Module):
    """学習可能なクエリで可変長系列を固定個のスロットに圧縮（Perceiver型）"""

    def __init__(self, cfg, n_queries, n_layers):
        super().__init__()
        self.queries = nn.Parameter(torch.randn(n_queries, cfg.d_model) * 0.02)
        self.layers = nn.ModuleList(PoolLayer(cfg) for _ in range(n_layers))
        self.norm = RMSNorm(cfg.d_model)

    def forward(self, mem, valid):
        x = self.queries.unsqueeze(0).expand(mem.shape[0], -1, -1)
        mask = key_mask(valid)
        for layer in self.layers:
            x = layer(x, mem, mask)
        return self.norm(x)


class FSQ(nn.Module):
    """Finite Scalar Quantization: 文型コードを離散IDとして取り出す"""

    def __init__(self, d, levels, eps=1e-3):
        super().__init__()
        self.register_buffer("levels", torch.tensor(levels, dtype=torch.float32), persistent=False)
        basis = torch.cumprod(torch.tensor([1] + list(levels[:-1])), dim=0)
        self.register_buffer("basis", basis.long(), persistent=False)
        self.eps = eps
        self.codebook_size = int(torch.tensor(levels).prod().item())
        self.proj_in = nn.Linear(d, len(levels))
        self.proj_out = nn.Linear(len(levels), d)

    def forward(self, x):
        z = self.proj_in(x).float()
        half_l = (self.levels - 1) * (1 - self.eps) / 2
        offset = torch.where(self.levels % 2 == 0, 0.5, 0.0)
        shift = torch.atanh(offset / half_l)
        bounded = torch.tanh(z + shift) * half_l - offset
        rounded = torch.round(bounded)
        q = bounded + (rounded - bounded).detach()
        half_w = torch.floor(self.levels / 2)
        codes = ((rounded + half_w).long() * self.basis).sum(-1)
        return self.proj_out((q / half_w).to(x.dtype)), codes
