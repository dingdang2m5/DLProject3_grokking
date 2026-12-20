"""Run one config for one or more seeds.

Examples
--------
python scripts/run.py --config configs/baseline.json --seeds 0 1 2
python scripts/run.py --config configs/baseline.json --seeds 0 --set frac=0.5 weight_decay=0.1 --tag frac0.5
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.train import save_result, train  # noqa: E402


def parse_overrides(items: list[str]) -> dict:
    out = {}
    for item in items:
        key, val = item.split("=", 1)
        try:
            out[key] = json.loads(val)
        except json.JSONDecodeError:
            out[key] = val  # plain string, e.g. op=sub
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--set", nargs="*", default=[], help="key=value overrides (values parsed as JSON)")
    ap.add_argument("--tag", default=None, help="run-name prefix (default: config name)")
    ap.add_argument("--out", default=None, help="output dir (default: results/<name>)")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    cfg = json.loads(Path(args.config).read_text())
    name = cfg.pop("name", Path(args.config).stem)
    cfg.update(parse_overrides(args.set))
    tag = args.tag or name
    out_dir = Path(args.out or ROOT / "results" / name)

    for seed in args.seeds:
        print(f"=== {tag} seed={seed} ===", flush=True)
        result = train({**cfg, "seed": seed}, verbose=not args.quiet)
        save_result(result, out_dir / f"{tag}_seed{seed}.json")


if __name__ == "__main__":
    main()
