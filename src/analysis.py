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
    """Return (steps, mean, std) of a logged metric over runs.

    Runs stopped early (``stop_after_grok``) are padded with their last value up to the longest
    run, i.e. we assume the metric stays where it was after grokking."""
    longest = max(runs, key=lambda r: len(r["logs"][key]))
    n = len(longest["logs"][key])
    vals = np.array([r["logs"][key] + [r["logs"][key][-1]] * (n - len(r["logs"][key])) for r in runs],
                    dtype=float)
    return np.array(longest["logs"]["step"]), vals.mean(0), vals.std(0)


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


def print_table(groups: dict) -> None:
    """One line per group: seeds that grokked, mean t_fit, mean ± std t_grok, final test accuracy."""
    print(f"{'group':<24}{'grokked':>9}{'t_fit':>9}{'t_grok mean±std':>20}{'test acc':>10}")
    for label, runs in groups.items():
        fit, _, _ = summary_stats(runs, "t_fit")
        m, s, k = summary_stats(runs, "t_grok")
        acc = np.mean([r["summary"]["final_test_acc"] for r in runs])
        grok = "-" if m is None else f"{m:,.0f} ± {s:,.0f}"
        fit = "-" if fit is None else f"{fit:,.0f}"
        print(f"{str(label):<24}{f'{k}/{len(runs)}':>9}{fit:>9}{grok:>20}{acc:>10.3f}")
