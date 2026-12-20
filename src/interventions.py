"""Plug-in hooks for the extension experiments (member B).

An intervention can act at several points of training and can add its own
columns to the training log:

    iv.setup(model, optimizer)                               # once, before training
    loss.backward()
    for iv in interventions: iv.before_step(model, step)     # e.g. Grokfast: filter grads
    optimizer.step()
    for iv in interventions: iv.after_step(model, step)      # e.g. project weights to a fixed norm
    ...
    every log_every steps: logs.update(iv.log_metrics(model))  # e.g. Fourier sparsity

Enable from a config with ``"interventions": [{"name": "grokfast", "alpha": 0.98, "lamb": 2.0}]``.
To add a method: subclass ``Intervention`` and register it in ``REGISTRY``.

Implemented
-----------
* ``grokfast``         Grokfast-EMA (Lee et al., 2024): amplify the slow (low-pass) part of the gradient.
* ``norm_projection``  after every step, rescale all parameters to a fixed global L2 norm
                       (tests the "weight norm drives grokking" hypothesis; cf. Omnigrok, Liu et al. 2023).
* ``wd_schedule``      piecewise-constant weight-decay schedule, e.g. raise weight decay after memorization.
* ``fourier_metrics``  log-only: how concentrated the token embedding is on a few Fourier frequencies
                       (the generalizing circuit uses a handful of frequencies, Nanda et al. 2023).
"""
from __future__ import annotations

import torch
import torch.nn as nn


class Intervention:
    def setup(self, model: nn.Module, optimizer: torch.optim.Optimizer) -> None:  # once, before training
        pass

    def before_step(self, model: nn.Module, step: int) -> None:  # after backward, before optimizer.step
        pass

    def after_step(self, model: nn.Module, step: int) -> None:  # after optimizer.step
        pass

    def log_metrics(self, model: nn.Module) -> dict:  # extra log columns
        return {}


class Grokfast(Intervention):
    """Grokfast-EMA: g <- g + lamb * EMA_alpha(g)  (Lee et al., 2024, Algorithm 2)."""

    def __init__(self, alpha: float = 0.98, lamb: float = 2.0):
        self.alpha, self.lamb = alpha, lamb
        self.ema: dict[str, torch.Tensor] = {}

    @torch.no_grad()
    def before_step(self, model, step):
        for name, p in model.named_parameters():
            if p.grad is None:
                continue
            if name not in self.ema:
                self.ema[name] = p.grad.detach().clone()
            else:
                self.ema[name].mul_(self.alpha).add_(p.grad, alpha=1 - self.alpha)
            p.grad.add_(self.ema[name], alpha=self.lamb)


class NormProjection(Intervention):
    """After each optimizer step, rescale all parameters so the global L2 norm equals ``target_norm``.

    Usually combined with weight_decay=0, so the norm is controlled only by the projection.
    """

    def __init__(self, target_norm: float = 30.0):
        self.target = target_norm

    @torch.no_grad()
    def _project(self, model):
        params = list(model.parameters())
        norm = torch.sqrt(sum(p.pow(2).sum() for p in params))
        scale = self.target / (norm + 1e-12)
        for p in params:
            p.mul_(scale)

    def setup(self, model, optimizer):
        self._project(model)

    def after_step(self, model, step):
        self._project(model)


class WDSchedule(Intervention):
    """Piecewise-constant weight decay. ``milestones=[[0, 1.0], [1000, 3.0]]`` means wd=1 until
    step 1000, then wd=3. Works with any optimizer whose param groups have ``weight_decay``."""

    def __init__(self, milestones: list):
        self.milestones = sorted((int(s), float(w)) for s, w in milestones)
        self.opt = None

    def setup(self, model, optimizer):
        self.opt = optimizer
        self._apply(0)

    def _apply(self, step):
        wd = [w for s, w in self.milestones if s <= step][-1]
        for g in self.opt.param_groups:
            g["weight_decay"] = wd
        return wd

    def after_step(self, model, step):
        self._apply(step + 1)  # value used by the next optimizer step

    def log_metrics(self, model):
        return {"weight_decay": self.opt.param_groups[0]["weight_decay"]}


def fourier_energy(W: torch.Tensor) -> torch.Tensor:
    """Energy of each nonzero frequency k = 1..p//2 of a [p, d] matrix, DFT taken over the token axis.
    Returned as fractions that sum to 1. Frequencies k and p-k are merged (real signal)."""
    F = torch.fft.rfft(W.detach().float().cpu(), dim=0)  # [p//2 + 1, d]
    e = F.abs().pow(2).sum(dim=1)[1:]  # drop the constant (k = 0) component
    return e / e.sum()


def gini(x: torch.Tensor) -> float:
    """Gini coefficient of a nonnegative vector: 0 = uniform, close to 1 = concentrated."""
    x, _ = torch.sort(x)
    n = x.numel()
    idx = torch.arange(1, n + 1, dtype=x.dtype)
    return float((2 * (idx * x).sum() / (n * x.sum())) - (n + 1) / n)


class FourierMetrics(Intervention):
    """Log-only progress measures computed from the number-token embedding and the unembedding.

    * ``fourier_topk_embed``: share of embedding energy in the ``top_k`` strongest frequencies
    * ``fourier_gini_embed``: Gini coefficient of the embedding's frequency energies
    * ``fourier_topk_unembed`` / ``fourier_gini_unembed``: the same for the unembedding
    * ``fourier_spectrum_embed`` (optional): the full energy vector, for spectrum-over-time plots
    """

    def __init__(self, top_k: int = 5, log_spectrum: bool = True):
        self.top_k, self.log_spectrum = top_k, log_spectrum

    def log_metrics(self, model):
        p = model.unembed.out_features
        out = {}
        for tag, W in (("embed", model.tok_embed.weight[:p]), ("unembed", model.unembed.weight)):
            e = fourier_energy(W)
            out[f"fourier_topk_{tag}"] = float(e.topk(self.top_k).values.sum())
            out[f"fourier_gini_{tag}"] = gini(e)
            if tag == "embed" and self.log_spectrum:
                out["fourier_spectrum_embed"] = [round(float(v), 5) for v in e]
        return out


REGISTRY: dict[str, type[Intervention]] = {
    "grokfast": Grokfast,
    "norm_projection": NormProjection,
    "wd_schedule": WDSchedule,
    "fourier_metrics": FourierMetrics,
}


def build_interventions(specs: list[dict]) -> list[Intervention]:
    out = []
    for spec in specs or []:
        spec = dict(spec)
        name = spec.pop("name")
        if name not in REGISTRY:
            raise ValueError(f"unknown intervention {name!r}; registered: {list(REGISTRY)}")
        out.append(REGISTRY[name](**spec))
    return out
