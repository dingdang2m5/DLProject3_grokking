"""Helpers to load saved runs and aggregate them across seeds."""
from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from .train import load_result


def load_runs(directory: str | Path) -> list[dict]:
    return [load_result(p) for p in sorted(Path(directory).glob("*.json"))]


def group_runs(runs: list[dict], keys: list[str]) -> dict[tuple, list[dict]]:
    """Group runs by the values of config `keys` (seeds end up in the same group)."""
    groups = defaultdict(list)
    for r in runs:
        groups[tuple(r["config"][k] for k in keys)].append(r)
    return dict(sorted(groups.items()))


def stack_curve(runs: list[dict], key: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (steps, mean, std) of a logged metric over runs, truncated to the shortest run."""
    n = min(len(r["logs"][key]) for r in runs)
    vals = np.array([r["logs"][key][:n] for r in runs], dtype=float)
    return np.array(runs[0]["logs"]["step"][:n]), vals.mean(0), vals.std(0)


def summary_stats(runs: list[dict], key: str) -> tuple[float | None, float | None, int]:
    """Mean/std of a summary field over runs that have it; also how many runs had it."""
    vals = [r["summary"][key] for r in runs if r["summary"].get(key) is not None]
    if not vals:
        return None, None, 0
    return float(np.mean(vals)), float(np.std(vals)), len(vals)


def write_summary_csv(runs: list[dict], path: str | Path, config_keys: list[str]) -> None:
    fields = config_keys + ["seed", "t_fit", "t_grok", "t_grok_val", "delay", "grokked",
                            "final_train_acc", "final_test_acc", "final_weight_norm", "wall_time_s"]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in runs:
            row = {k: r["config"][k] for k in config_keys + ["seed"]}
            row.update({k: r["summary"].get(k) for k in fields if k not in row})
            w.writerow(row)
