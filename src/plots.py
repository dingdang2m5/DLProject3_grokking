"""Plotting helpers shared by the notebooks. All functions draw on a given matplotlib Axes."""
from __future__ import annotations

import numpy as np

from .analysis import stack_curve

PALETTE = ["#2563eb", "#dc2626", "#16a34a", "#9333ea", "#ea580c", "#0891b2", "#4b5563", "#ca8a04"]


def curves(ax, groups: dict, key: str = "test_acc", logx: bool = True, seeds: bool = True,
           colors: list | None = None):
    """One color per group: thin line per seed, thick line for the mean over seeds."""
    for (label, runs), color in zip(groups.items(), (colors or PALETTE) * 4):
        if seeds:
            for r in runs:
                ax.plot(r["logs"]["step"][1:], r["logs"][key][1:], color=color, lw=0.6, alpha=0.3)
        steps, mean, _ = stack_curve(runs, key)
        ax.plot(steps[1:], mean[1:], color=color, lw=2, label=str(label))
    if logx:
        ax.set_xscale("log")
    ax.set_xlabel("optimisation step" + (" (log)" if logx else ""))
    ax.set_ylabel(key)
    ax.grid(alpha=0.3)


def grok_stats(runs: list[dict], key: str = "t_grok") -> dict:
    """Mean/std of a summary key over the runs that reached it, and the share of runs that did."""
    vals = [r["summary"][key] for r in runs if r["summary"].get(key) is not None]
    return dict(mean=float(np.mean(vals)) if vals else np.nan,
                std=float(np.std(vals)) if vals else np.nan,
                frac=len(vals) / len(runs), n=len(runs))


def heatmap(ax, grid: dict, rows: list, cols: list, value_fn, fmt="{:.0f}", cmap="viridis_r",
            row_label="", col_label="", title="", vmin=None, vmax=None):
    """grid[(row, col)] -> runs. Cells where value_fn returns NaN are drawn grey and marked 'x'."""
    M = np.full((len(rows), len(cols)), np.nan)
    for i, r in enumerate(rows):
        for j, c in enumerate(cols):
            if (r, c) in grid:
                M[i, j] = value_fn(grid[(r, c)])
    cm = __import__("matplotlib").colormaps[cmap].copy()
    cm.set_bad("#d1d5db")
    im = ax.imshow(np.ma.masked_invalid(M), cmap=cm, aspect="auto", origin="lower", vmin=vmin, vmax=vmax)
    for i in range(len(rows)):
        for j in range(len(cols)):
            if np.isnan(M[i, j]):
                ax.text(j, i, "x", ha="center", va="center", fontsize=9, color="black")
                continue
            r_, g_, b_, _ = cm(im.norm(M[i, j]))
            dark = 0.299 * r_ + 0.587 * g_ + 0.114 * b_ < 0.5
            ax.text(j, i, fmt.format(M[i, j]), ha="center", va="center", fontsize=9,
                    color="white" if dark else "black")
    ax.set_xticks(range(len(cols)), [str(c) for c in cols])
    ax.set_yticks(range(len(rows)), [str(r) for r in rows])
    ax.set_xlabel(col_label)
    ax.set_ylabel(row_label)
    ax.set_title(title)
    return im


def bars(ax, groups: dict, key: str = "t_grok", budget: int | None = None):
    """Bar = mean over runs that reached `key`; dots = individual seeds.
    Runs that never reached it are drawn as hollow markers at `budget` (default: the step budget
    in the runs' config). Tick labels show how many seeds reached it."""
    if budget is None:
        budget = max(r["config"]["steps"] for runs in groups.values() for r in runs)
    ticks = []
    for x, ((label, runs), color) in enumerate(zip(groups.items(), PALETTE * 4)):
        st = grok_stats(runs, key)
        if not np.isnan(st["mean"]):
            ax.bar(x, st["mean"], color=color, alpha=0.6, yerr=st["std"], capsize=4)
        for r in runs:
            v = r["summary"].get(key)
            if v is not None:
                ax.scatter(x, v, color=color, edgecolor="black", zorder=3, s=25)
            elif budget is not None:
                ax.scatter(x, budget, facecolor="none", edgecolor=color, zorder=3, s=40)
        ticks.append(f"{label}\n{st['frac'] * st['n']:.0f}/{st['n']} grokked")
    ax.set_xticks(range(len(groups)), ticks)
    ax.set_ylabel(key)
    ax.grid(alpha=0.3, axis="y")


def spectrum_heatmap(ax, run: dict, key: str = "fourier_spectrum_embed", max_step: int | None = None):
    """Frequency (y) x step (x) image of the embedding's Fourier energy share."""
    S = np.array(run["logs"][key]).T  # [freq, time]
    steps = np.array(run["logs"]["step"])
    if max_step is not None:
        keep = steps <= max_step
        S, steps = S[:, keep], steps[keep]
    im = ax.imshow(S, aspect="auto", origin="lower", cmap="magma",
                   extent=[steps[0], steps[-1], 0.5, S.shape[0] + 0.5])
    ax.set_xlabel("optimisation step")
    ax.set_ylabel("frequency k")
    return im


def crossing_step(run: dict, key: str, share: float = 0.5) -> int | None:
    """First logged step at which `key` has completed `share` of its rise from its first to its
    final value. Used to ask whether a progress measure moves before test accuracy does."""
    v = np.array(run["logs"][key], dtype=float)
    lo, hi = v[0], v[-1]
    if hi <= lo:
        return None
    idx = np.nonzero(v >= lo + share * (hi - lo))[0]
    return int(run["logs"]["step"][idx[0]]) if len(idx) else None
