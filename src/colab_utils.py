"""Helpers for running sweeps from a notebook (Colab or local).

``run_sweep`` launches ``scripts/sweep.py`` as ``n_parallel`` shard processes. The model is tiny,
so one process leaves most of the GPU idle; 2 or 3 processes on one T4 finish a sweep sooner.
Sweeps resume: rerunning the same cell after a Colab disconnect only runs the missing jobs,
as long as ``out`` is on Google Drive.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def n_jobs(sweep_file: str | Path) -> int:
    sw = json.loads(Path(sweep_file).read_text())
    n = len(sw.get("seeds", [0]))
    for values in sw["grid"].values():
        n *= len(values)
    return n


def run_sweep(sweep_file: str | Path, out: str | Path, n_parallel: int = 2, poll_s: int = 60) -> None:
    """Run a sweep in ``n_parallel`` processes, print progress, and return when all are done.
    Per-shard logs are written to ``<out>/logs/shard<i>.log``."""
    sweep_file, out = Path(sweep_file), Path(out)
    (out / "logs").mkdir(parents=True, exist_ok=True)
    total = n_jobs(sweep_file)
    procs = []
    for i in range(n_parallel):
        log = open(out / "logs" / f"shard{i}.log", "a")
        procs.append(subprocess.Popen(
            [sys.executable, str(ROOT / "scripts/sweep.py"), str(sweep_file),
             "--out", str(out), "--shard", f"{i}/{n_parallel}"],
            stdout=log, stderr=subprocess.STDOUT, cwd=ROOT))
    t0 = time.time()
    try:
        while any(p.poll() is None for p in procs):
            time.sleep(poll_s)
            done = len(list(out.glob("*.json")))
            print(f"[{(time.time() - t0) / 60:6.1f} min] {done}/{total} runs finished", flush=True)
    except KeyboardInterrupt:  # stopping the cell also stops the workers
        for p in procs:
            p.terminate()
        raise
    bad = [i for i, p in enumerate(procs) if p.returncode != 0]
    done = len(list(out.glob("*.json")))
    print(f"finished: {done}/{total} runs in {(time.time() - t0) / 60:.1f} min"
          + (f"; shards {bad} failed, see {out}/logs" if bad else ""))


def copy_results(src: str | Path, dst: str | Path) -> int:
    """Copy result JSONs (and logs) from Drive into the repo's results folder. Returns files copied."""
    src, dst = Path(src), Path(dst)
    n = 0
    for f in src.rglob("*"):
        if f.is_file():
            target = dst / f.relative_to(src)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, target)
            n += 1
    return n


def parallel_speed_test(n_parallel: int, steps: int = 2000, out: str = "/tmp/grok_speed") -> float:
    """Train `n_parallel` short baseline runs at the same time; return total steps per second.
    Compare n_parallel = 1, 2, 3 to choose N_PARALLEL for the sweeps."""
    shutil.rmtree(out, ignore_errors=True)
    t0 = time.time()
    procs = [subprocess.Popen(
        [sys.executable, str(ROOT / "scripts/run.py"), "--config", str(ROOT / "configs/baseline.json"),
         "--seeds", str(i), "--set", f"steps={steps}", "--out", out, "--quiet", "--tag", f"speed{i}"],
        stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT, cwd=ROOT) for i in range(n_parallel)]
    for p in procs:
        p.wait()
    dt = time.time() - t0
    rate = n_parallel * steps / dt
    print(f"n_parallel={n_parallel}: {dt:.0f}s wall, {rate:.0f} steps/s in total "
          f"-> a 40k-step run costs about {40000 / rate / 60:.1f} min of wall time")
    return rate
