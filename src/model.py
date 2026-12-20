"""A small decoder-style Transformer written from scratch.

Defaults follow Nanda et al. (2023): 1 layer, d_model=128, 4 heads, d_mlp=512,
ReLU MLP, learned positional embeddings, no LayerNorm. The prediction is read
from the last position (the ``=`` token).

Attributes other code relies on (agreed interface):
* ``model.tok_embed.weight``  -- [vocab, d_model], used for Fourier analysis
* ``model.unembed.weight``    -- [p_out, d_model]
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class Attention(nn.Module):
    def __init__(self, d_model: int, n_heads: int):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads, self.d_head = n_heads, d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        q, k, v = self.qkv(x).split(D, dim=-1)
        q, k, v = (t.view(B, T, self.n_heads, self.d_head).transpose(1, 2) for t in (q, k, v))
        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.d_head)
        causal = torch.ones(T, T, dtype=torch.bool, device=x.device).tril()
        att = att.masked_fill(~causal, float("-inf")).softmax(dim=-1)
        y = (att @ v).transpose(1, 2).reshape(B, T, D)
        return self.out(y)


class Block(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_mlp: int, use_ln: bool):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model) if use_ln else nn.Identity()
        self.ln2 = nn.LayerNorm(d_model) if use_ln else nn.Identity()
        self.attn = Attention(d_model, n_heads)
        self.mlp = nn.Sequential(nn.Linear(d_model, d_mlp), nn.ReLU(), nn.Linear(d_mlp, d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        return x + self.mlp(self.ln2(x))


class Transformer(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        n_out: int,
        d_model: int = 128,
        n_layers: int = 1,
        n_heads: int = 4,
        d_mlp: int | None = None,
        seq_len: int = 4,
        use_ln: bool = False,
    ):
        super().__init__()
        d_mlp = d_mlp or 4 * d_model
        self.tok_embed = nn.Embedding(vocab_size, d_model)
        self.pos_embed = nn.Parameter(torch.randn(seq_len, d_model) / math.sqrt(d_model))
        self.blocks = nn.ModuleList(Block(d_model, n_heads, d_mlp, use_ln) for _ in range(n_layers))
        self.ln_f = nn.LayerNorm(d_model) if use_ln else nn.Identity()
        self.unembed = nn.Linear(d_model, n_out, bias=False)
        nn.init.normal_(self.tok_embed.weight, std=1 / math.sqrt(d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.tok_embed(x) + self.pos_embed[: x.shape[1]]
        for blk in self.blocks:
            h = blk(h)
        return self.unembed(self.ln_f(h[:, -1]))  # logits at the "=" position


def weight_norm(model: nn.Module) -> float:
    """Global L2 norm of all parameters."""
    return math.sqrt(sum(float(p.detach().pow(2).sum()) for p in model.parameters()))
