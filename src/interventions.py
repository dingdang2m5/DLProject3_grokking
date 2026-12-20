"""Plug-in hooks for the extension experiments (owned by member B).

An intervention can act at two points of every training step and can add
its own columns to the training log:

    loss.backward()
    for iv in interventions: iv.before_step(model, step)   # e.g. Grokfast: filter grads
    optimizer.step()
    for iv in interventions: iv.after_step(model, step)    # e.g. project weights to a fixed norm
    ...
    every log_every steps: logs.update(iv.log_metrics(model))  # e.g. Fourier sparsity

Enable from a config with ``"interventions": [{"name": "my_method", ...kwargs}]``.
To add a method: subclass ``Intervention`` and register it in ``REGISTRY``.
"""
from __future__ import annotations

import torch.nn as nn


class Intervention:
    def before_step(self, model: nn.Module, step: int) -> None:  # after backward, before optimizer.step
        pass

    def after_step(self, model: nn.Module, step: int) -> None:  # after optimizer.step
        pass

    def log_metrics(self, model: nn.Module) -> dict[str, float]:  # extra log columns
        return {}


# name -> Intervention subclass. Member B: add e.g. "grokfast", "norm_projection", "fourier_metrics".
REGISTRY: dict[str, type[Intervention]] = {}


def build_interventions(specs: list[dict]) -> list[Intervention]:
    out = []
    for spec in specs or []:
        spec = dict(spec)
        name = spec.pop("name")
        if name not in REGISTRY:
            raise ValueError(f"unknown intervention {name!r}; registered: {list(REGISTRY)}")
        out.append(REGISTRY[name](**spec))
    return out
