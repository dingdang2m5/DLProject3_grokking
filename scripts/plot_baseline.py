"""Plot baseline grokking curves (mean ± std over seeds) and print the metric table.

python scripts/plot_baseline.py --runs results/baseline --out figures/baseline.png
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.analysis import load_runs, stack_curve, summary_stats, write_summary_csv  # noqa: E402

TRAIN_C, TEST_C = "#2563eb", "#dc2626"


def seeds_and_mean(ax, runs, key, color, label):
    """Thin line per seed (grokking times differ a lot between seeds) plus a thick mean."""
    for r in runs:
        ax.plot(r["logs"]["step"][1:], r["logs"][key][1:], color=color, lw=0.7, alpha=0.35)
    steps, mean, _ = stack_curve(runs, key)
    ax.plot(steps[1:], mean[1:], color=color, lw=2, label=label)  # skip step 0 on the log axis


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=str(ROOT / "results/baseline"))
    ap.add_argument("--out", default=str(ROOT / "figures/baseline.png"))
    args = ap.parse_args()

    runs = load_runs(args.runs)
    assert runs, f"no runs in {args.runs}"
    n = len(runs)
    write_summary_csv(runs, Path(args.runs) / "summary.csv", ["frac", "weight_decay", "d_model", "n_layers"])

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for split, c in (("train", TRAIN_C), ("test", TEST_C)):
        seeds_and_mean(axes[0], runs, f"{split}_acc", c, split)
        seeds_and_mean(axes[1], runs, f"{split}_loss", c, split)
    seeds_and_mean(axes[2], runs, "weight_norm", "#4b5563", "‖θ‖₂")

    t_fit, _, _ = summary_stats(runs, "t_fit")
    t_grok, _, _ = summary_stats(runs, "t_grok")
    for ax in axes:
        ax.set_xscale("log")
        ax.set_xlabel("optimisation step (log)")
        ax.grid(alpha=0.3)
        for t, ls in ((t_fit, ":"), (t_grok, "--")):
            if t:
                ax.axvline(t, color="k", ls=ls, lw=1, alpha=0.6)
    axes[0].set_ylabel("accuracy")
    axes[1].set_ylabel("cross-entropy loss")
    axes[1].set_yscale("log")
    axes[2].set_ylabel("parameter L2 norm")
    axes[0].legend(loc="center left")
    axes[1].legend()
    cfg = runs[0]["config"]
    fig.suptitle(f"Grokking baseline: (a {cfg['op']} b) mod {cfg['p']}, frac={cfg['frac']}, "
                 f"wd={cfg['weight_decay']}, {n} seeds (thin: seeds, thick: mean; dotted = mean t_fit, dashed = mean t_grok)")
    fig.tight_layout()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=150)
    print(f"saved {args.out}")

    print(f"\n{'metric':<18}{'mean':>10}{'std':>10}{'n':>4}")
    for key in ("t_fit", "t_grok", "delay", "final_test_acc", "wall_time_s"):
        m, s, k = summary_stats(runs, key)
        print(f"{key:<18}{'-' if m is None else f'{m:10.3f}':>10}{'-' if s is None else f'{s:10.3f}':>10}{k:>4}")


if __name__ == "__main__":
    main()
