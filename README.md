# What controls delayed generalization in grokking, and can we make it happen sooner?

ECE-GY 7123 Deep Learning, Fall 2026, Project 3.
Team: _Member A_, _Member B_ (see the report for who did what).

Small Transformers trained on modular arithmetic first **memorize** the training set and only much
later **generalize** to held-out pairs. This repository reproduces this effect (Power et al., 2022;
Nanda et al., 2023), measures how the delay depends on the amount of data, the regularization strength
and the model size, and tests simple interventions meant to shorten it.

## Repository layout

```
src/
  data.py           modular-arithmetic datasets with train/val/test split
  model.py          Transformer written from scratch (default: 1 layer, d=128, 4 heads, no LayerNorm)
  train.py          full-batch training loop, logging, metrics (train(config) -> result)
  interventions.py  plug-in hooks for the extension methods (Grokfast, norm projection, Fourier metrics...)
  analysis.py       load runs and aggregate them across seeds
scripts/
  run.py            run one config for several seeds
  sweep.py          resumable grid sweep, can be split across machines (--shard i/n)
  plot_baseline.py  learning curves (mean ± std over seeds) and the metric table
configs/            baseline and sweep definitions (JSON)
results/            saved runs: one JSON per run (config + logs + summary)
figures/            generated figures
notebooks/          analysis notebooks
```

## Setup

```bash
conda create -n grok python=3.11 -y && conda activate grok
pip install -r requirements.txt
```

The device is picked automatically: CUDA, then Apple MPS, then CPU. Force one with `--set device='"cpu"'`.

## Reproducing the results

| Result | Command | Time (Apple M2 Pro, MPS) |
|---|---|---|
| Baseline, 3 seeds | `python scripts/run.py --config configs/baseline.json --seeds 0 1 2` | about 11 min per seed alone; 3 seeds in parallel take about 24 min |
| Baseline figure and table | `python scripts/plot_baseline.py` | seconds |
| Exp. 1: train fraction × weight decay | `python scripts/sweep.py configs/sweep_phase.json` | 48 runs |
| Exp. 2: model size | `python scripts/sweep.py configs/sweep_size.json` | 24 runs |

A sweep skips runs that already have a result file, so it can be stopped and resumed. To split a sweep
across two machines, run `--shard 0/2` on one and `--shard 1/2` on the other, then copy the
`results/<name>/` folders together.

Override any config key from the command line, for example:

```bash
python scripts/run.py --config configs/baseline.json --seeds 0 --set frac=0.5 weight_decay=0.1 --tag test
```

## Task, data split and metrics

* **Task**: `(a + b) mod 97`. Input tokens are `[a, OP, b, =]`; the model predicts the answer at `=`.
  Other operations: `op` in `add`, `sub`, `div`, `x2xy`.
* **Split**: all 97² pairs are shuffled with `data_seed` (equal to `seed` by default). A fraction `frac` is
  used for training; the rest is split 50/50 into **validation** (monitoring) and **test** (reported).
* **Training**: full batch, AdamW (lr 1e-3, betas (0.9, 0.98), weight decay 1.0), 10-step linear warm-up,
  40,000 steps.
* **Metrics** (threshold 99 % accuracy):
  * `t_fit`: first logged step where train accuracy ≥ 99 %
  * `t_grok`: first logged step where test accuracy ≥ 99 %
  * `delay = t_grok − t_fit`; runs that never reach 99 % test accuracy are marked `grokked = false`

Every run is saved as `results/<experiment>/<run>.json` with keys `config`, `logs` (one row every
`log_every` steps: losses, accuracies, parameter norm and any intervention metrics) and `summary`.

## Adding an extension method

Subclass `Intervention` in `src/interventions.py`. You can override `before_step` (after backward,
e.g. gradient filtering), `after_step` (after the optimizer step, e.g. weight projection) and
`log_metrics` (extra logged columns, e.g. Fourier sparsity). Register it in `REGISTRY` and enable it
in a config:

```json
"interventions": [{"name": "grokfast", "alpha": 0.98, "lamb": 2.0}]
```

## Baseline hyperparameters

| | |
|---|---|
| p / operation / train fraction | 97 / add / 0.3 (2,823 training pairs) |
| Model | 1 layer, d_model 128, 4 heads, d_mlp 512, ReLU, learned positions, no LayerNorm (about 223k parameters) |
| Optimizer | AdamW, lr 1e-3, betas (0.9, 0.98), weight decay 1.0, 10 warm-up steps, full batch |
| Steps / logging | 40,000 / every 100 steps |
| Seeds | 0, 1, 2 |

## Baseline result

![baseline](figures/baseline.png)

| seed | t_fit | t_grok | final test acc |
|---|---|---|---|
| 0 | 200 | 20,200 | 0.977 |
| 1 | 200 | 22,900 | 1.000 |
| 2 | 200 | 11,600 | 1.000 |
| mean ± std | 200 ± 0 | 18,233 ± 4,818 | 0.992 ± 0.011 |

The training set is memorized after about 200 steps; test accuracy jumps to 99 % only after 11.6k to 22.9k
steps, while the parameter norm falls from about 55 to about 30. Training loss shows repeated spikes
(the "slingshot" effect of Adam, Thilak et al. 2022). `results/baseline_20k/` keeps an earlier 20k-step
run in which seed 1 had not grokked yet.

**Note on determinism.** PyTorch's MPS backend is not bit-for-bit deterministic: seed 0 grokked at step 16,500
in the 20k-step run and at 20,200 in the 40k-step run, with the same config. Spread across seeds therefore
also includes hardware nondeterminism. Use CUDA with `torch.use_deterministic_algorithms(True)` if exact
reruns are needed.

## References

* A. Power et al. *Grokking: Generalization Beyond Overfitting on Small Algorithmic Datasets.* 2022.
* N. Nanda et al. *Progress Measures for Grokking via Mechanistic Interpretability.* ICLR 2023.
* Z. Liu et al. *Omnigrok: Grokking Beyond Algorithmic Data.* ICLR 2023.
* V. Thilak et al. *The Slingshot Mechanism: An Empirical Study of Adaptive Optimizers and the Grokking Phenomenon.* 2022.
* J. Lee et al. *Grokfast: Accelerated Grokking by Amplifying Slow Gradients.* 2024.

## Acknowledgments

The initial code scaffold (data, model, training loop, sweep and plotting scripts) was written with the
help of Claude (Anthropic), a coding LLM, and was reviewed and tested by the team.
