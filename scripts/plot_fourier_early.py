"""Does the Fourier concentration of the embedding, measured early in training, predict when a run groks?

For every run in results/extension that grokked, take the top-5 Fourier energy share of the token
embedding at a fixed early step and compare it with t_grok (Spearman rank correlation).

python scripts/plot_fourier_early.py --runs results/extension --out figures/fourier_early.png
"""
import argparse
import glob
import json
import os

import matplotlib.pyplot as plt
import numpy as np

COLORS = {"adamw": "#2563eb", "grokfast": "#16a34a", "wdsched": "#ea580c"}


def value_at(run, key, step):
    steps = run["logs"]["step"]
    idx = max(i for i, s in enumerate(steps) if s <= step)
    return run["logs"][key][idx]


def spearman(x, y):
    rx = np.argsort(np.argsort(x)).astype(float)
    ry = np.argsort(np.argsort(y)).astype(float)
    return float(np.corrcoef(rx, ry)[0, 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="results/extension")
    ap.add_argument("--out", default="figures/fourier_early.png")
    ap.add_argument("--steps", type=int, nargs="+", default=[2000, 3000, 5000])
    args = ap.parse_args()

    runs = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(args.runs, "*.json")))]
    runs = [r for r in runs if r["summary"]["grokked"] and "fourier_topk_embed" in r["logs"]]
    t_grok = np.array([r["summary"]["t_grok"] for r in runs])

    fig, axes = plt.subplots(1, len(args.steps), figsize=(4 * len(args.steps), 3.2), sharey=True)
    for ax, step in zip(np.atleast_1d(axes), args.steps):
        share = np.array([value_at(r, "fourier_topk_embed", step) for r in runs])
        acc = np.array([value_at(r, "test_acc", step) for r in runs])
        rho = spearman(share, t_grok)
        print(f"step {step}: Spearman(share, t_grok) = {rho:+.2f}; "
              f"test acc at this step: median {np.median(acc):.3f}, max {acc.max():.3f}")
        for r, s, t in zip(runs, share, t_grok):
            m = r["config"].get("method", "?")
            ax.scatter(s, t, color=COLORS.get(m, "grey"), s=36, edgecolor="black", linewidth=0.5,
                       label=m)
        ax.set_title(f"step {step}: Spearman $\\rho$ = {rho:+.2f}")
        ax.set_xlabel("top-5 Fourier share of embedding")
        ax.grid(alpha=0.3)
    np.atleast_1d(axes)[0].set_ylabel("t_grok (steps)")
    handles, labels = np.atleast_1d(axes)[0].get_legend_handles_labels()
    uniq = dict(zip(labels, handles))
    np.atleast_1d(axes)[0].legend(uniq.values(), uniq.keys(), fontsize=8)
    fig.tight_layout()
    fig.savefig(args.out, dpi=200)
    print("saved", args.out)


if __name__ == "__main__":
    main()
