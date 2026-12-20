"""Full-batch training loop with logging.

Agreed interface::

    result = train(config)          # config: dict, missing keys use DEFAULT_CONFIG
    result["config"]                # the full config that was used
    result["logs"]                  # dict of lists, one entry every `log_every` steps
    result["summary"]               # t_fit, t_grok, delay, final accuracies, ...

Metric definitions (threshold = 0.99):
* t_fit      first logged step with train acc >= threshold
* t_grok     first logged step with test acc >= threshold   (t_grok_val: same on val)
* delay      t_grok - t_fit   (None if the run never groks)
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from .data import make_dataset
from .interventions import build_interventions
from .model import Transformer, weight_norm

DEFAULT_CONFIG = dict(
    # task
    p=97, op="add", frac=0.3, data_seed=None,  # data_seed=None -> same as seed
    # model
    d_model=128, n_layers=1, n_heads=4, d_mlp=None, use_ln=False,
    # optimisation
    optimizer="adamw", lr=1e-3, weight_decay=1.0, betas=(0.9, 0.98), momentum=0.9,
    warmup_steps=10, steps=20000,
    # bookkeeping
    seed=0, log_every=100, device="auto", threshold=0.99,
    deterministic=False,  # CUDA only: bit-for-bit reproducible reruns (a bit slower)
    stop_after_grok=None,  # stop this many steps after val acc crosses threshold (None = never)
    interventions=[],
)


def pick_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():  # Apple silicon: ~6x faster than CPU here
        return torch.device("mps")
    return torch.device("cpu")


def build_optimizer(params, cfg: dict) -> torch.optim.Optimizer:
    name, lr, wd = cfg["optimizer"].lower(), cfg["lr"], cfg["weight_decay"]
    if name == "adamw":
        return torch.optim.AdamW(params, lr=lr, weight_decay=wd, betas=tuple(cfg["betas"]))
    if name == "adam":  # L2 penalty coupled into the gradient (classic Adam)
        return torch.optim.Adam(params, lr=lr, weight_decay=wd, betas=tuple(cfg["betas"]))
    if name == "sgd":
        return torch.optim.SGD(params, lr=lr, weight_decay=wd, momentum=cfg["momentum"])
    raise ValueError(f"unknown optimizer {name!r}")


@torch.no_grad()
def evaluate(model, x, y) -> tuple[float, float]:
    logits = model(x)
    return F.cross_entropy(logits, y).item(), (logits.argmax(-1) == y).float().mean().item()


def _first_step(steps, values, thr):
    return next((s for s, v in zip(steps, values) if v >= thr), None)


def summarize(logs: dict, thr: float = 0.99) -> dict:
    s = logs["step"]
    t_fit = _first_step(s, logs["train_acc"], thr)
    t_grok = _first_step(s, logs["test_acc"], thr)
    return dict(
        t_fit=t_fit,
        t_grok=t_grok,
        t_grok_val=_first_step(s, logs["val_acc"], thr),
        delay=(t_grok - t_fit) if (t_fit is not None and t_grok is not None) else None,
        grokked=t_grok is not None,
        final_train_acc=logs["train_acc"][-1],
        final_val_acc=logs["val_acc"][-1],
        final_test_acc=logs["test_acc"][-1],
        final_weight_norm=logs["weight_norm"][-1],
        steps_run=s[-1],
    )


def train(config: dict | None = None, verbose: bool = True) -> dict:
    cfg = {**DEFAULT_CONFIG, **(config or {})}
    if cfg["data_seed"] is None:
        cfg["data_seed"] = cfg["seed"]
    device = pick_device(cfg["device"])
    if cfg["deterministic"]:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True, warn_only=True)
    torch.manual_seed(cfg["seed"])

    data = make_dataset(cfg["p"], cfg["op"], cfg["frac"], cfg["data_seed"])
    (xtr, ytr), (xva, yva), (xte, yte) = (
        tuple(t.to(device) for t in data[k]) for k in ("train", "val", "test")
    )
    model = Transformer(
        vocab_size=data["vocab_size"], n_out=cfg["p"], d_model=cfg["d_model"],
        n_layers=cfg["n_layers"], n_heads=cfg["n_heads"], d_mlp=cfg["d_mlp"], use_ln=cfg["use_ln"],
    ).to(device)
    opt = build_optimizer(model.parameters(), cfg)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / max(1, cfg["warmup_steps"])))
    ivs = build_interventions(cfg["interventions"])
    for iv in ivs:
        iv.setup(model, opt)

    logs: dict[str, list] = {k: [] for k in
        ("step", "train_loss", "train_acc", "val_loss", "val_acc", "test_loss", "test_acc", "weight_norm")}
    t0 = time.time()
    t_val_grok = None
    for step in range(cfg["steps"] + 1):
        if step % cfg["log_every"] == 0 or step == cfg["steps"]:
            model.eval()
            row = dict(step=step, weight_norm=weight_norm(model))
            for split, (x, y) in (("train", (xtr, ytr)), ("val", (xva, yva)), ("test", (xte, yte))):
                row[f"{split}_loss"], row[f"{split}_acc"] = evaluate(model, x, y)
            for iv in ivs:
                row.update(iv.log_metrics(model))
            for k, v in row.items():
                logs.setdefault(k, []).append(v)
            if t_val_grok is None and row["val_acc"] >= cfg["threshold"]:
                t_val_grok = step
            if verbose and step % (cfg["log_every"] * 20) == 0:
                print(f"step {step:6d} | train {row['train_loss']:.3e}/{row['train_acc']:.3f} "
                      f"| val {row['val_loss']:.3e}/{row['val_acc']:.3f} | |w| {row['weight_norm']:.1f}",
                      flush=True)
            if cfg["stop_after_grok"] is not None and t_val_grok is not None \
                    and step >= t_val_grok + cfg["stop_after_grok"]:
                break
            model.train()
        if step == cfg["steps"]:
            break

        loss = F.cross_entropy(model(xtr), ytr)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        for iv in ivs:
            iv.before_step(model, step)
        opt.step()
        sched.step()
        for iv in ivs:
            iv.after_step(model, step)

    summary = summarize(logs, cfg["threshold"])
    summary.update(wall_time_s=round(time.time() - t0, 1), device=str(device),
                   n_params=sum(p.numel() for p in model.parameters()), n_train=len(ytr))
    if verbose:
        print("summary:", json.dumps(summary))
    return dict(config=cfg, logs=logs, summary=summary)


def save_result(result: dict, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result))


def load_result(path: str | Path) -> dict:
    return json.loads(Path(path).read_text())
