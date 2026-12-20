"""Modular-arithmetic datasets for grokking experiments.

Every example is the token sequence ``[a, OP, b, EQ]`` and the label is
``a ∘ b (mod p)``. Tokens ``0..p-1`` are numbers, ``p`` is OP, ``p+1`` is EQ,
so the vocabulary size is ``p + 2``.

Split protocol
--------------
All valid (a, b) pairs are shuffled with ``data_seed``.
* train : the first ``frac`` of the pairs
* the held-out remainder is split in half into **val** and **test**.
  val is used for monitoring / model selection, test is reported in the paper.
"""
from __future__ import annotations

import torch

OPERATIONS = {
    "add": lambda a, b, p: (a + b) % p,
    "sub": lambda a, b, p: (a - b) % p,
    # division: a * b^{-1} mod p (p prime, b != 0)
    "div": lambda a, b, p: (a * pow(int(b), p - 2, p)) % p,
    "x2xy": lambda a, b, p: (a * a + a * b) % p,
}


def make_dataset(p: int = 97, op: str = "add", frac: float = 0.3, data_seed: int = 0) -> dict:
    """Return ``{"train"|"val"|"test": (x [N,4] long, y [N] long), "vocab_size": int}``."""
    if op not in OPERATIONS:
        raise ValueError(f"unknown op {op!r}; choose from {list(OPERATIONS)}")
    fn = OPERATIONS[op]
    op_tok, eq_tok = p, p + 1

    pairs = [(a, b) for a in range(p) for b in range(p) if not (op == "div" and b == 0)]
    xs = torch.tensor([[a, op_tok, b, eq_tok] for a, b in pairs], dtype=torch.long)
    ys = torch.tensor([fn(a, b, p) for a, b in pairs], dtype=torch.long)

    g = torch.Generator().manual_seed(data_seed)
    perm = torch.randperm(len(pairs), generator=g)
    n_train = int(round(frac * len(pairs)))
    n_val = (len(pairs) - n_train) // 2
    idx = {
        "train": perm[:n_train],
        "val": perm[n_train : n_train + n_val],
        "test": perm[n_train + n_val :],
    }
    out = {k: (xs[v], ys[v]) for k, v in idx.items()}
    out["vocab_size"] = p + 2
    return out
