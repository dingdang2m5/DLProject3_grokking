"""Grid sweep over config keys x seeds. Finished runs are skipped, so a sweep can be resumed.

Sweep file format (see configs/sweep_*.json)::

    {"name": ..., "base_config": "configs/baseline.json", "base": {overrides},
     "grid": {"key": [values], ...}, "seeds": [0, 1, 2], "out": "results/<name>"}

Examples
--------
python scripts/sweep.py configs/sweep_phase.json --dry-run
python scripts/sweep.py configs/sweep_phase.json --shard 0/2   # machine 1
python scripts/sweep.py configs/sweep_phase.json --shard 1/2   # machine 2
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.train import save_result, train  # noqa: E402


def run_name(point: dict, seed: int) -> str:
    return "_".join(f"{k}{v}" for k, v in point.items()) + f"_seed{seed}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("sweep")
    ap.add_argument("--shard", default="0/1", help="i/n: run every n-th job starting at i")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    sw = json.loads(Path(args.sweep).read_text())
    base = json.loads((ROOT / sw["base_config"]).read_text())
    base.pop("name", None)
    base.update(sw.get("base", {}))
    out_dir = ROOT / sw.get("out", f"results/{sw['name']}")
    keys = list(sw["grid"])
    i, n = map(int, args.shard.split("/"))

    jobs = [
        (dict(zip(keys, vals)), seed)
        for vals in itertools.product(*(sw["grid"][k] for k in keys))
        for seed in sw.get("seeds", [0])
    ][i::n]
    todo = [(pt, s) for pt, s in jobs if not (out_dir / f"{run_name(pt, s)}.json").exists()]
    print(f"{len(jobs)} jobs in shard {args.shard}, {len(todo)} to run -> {out_dir}")
    for k, (pt, seed) in enumerate(todo, 1):
        name = run_name(pt, seed)
        print(f"[{k}/{len(todo)}] {name}", flush=True)
        if args.dry_run:
            continue
        result = train({**base, **pt, "seed": seed}, verbose=False)
        save_result(result, out_dir / f"{name}.json")
        s = result["summary"]
        print(f"    t_fit={s['t_fit']} t_grok={s['t_grok']} test_acc={s['final_test_acc']:.3f} "
              f"({s['wall_time_s']}s)", flush=True)


if __name__ == "__main__":
    main()
