"""Section J: run the full experiment grid (fixed in section I, before any of these results).

Groups:
  E1_main         sync_fedavg, async_fedbuff, proposed x dropout {0, 0.1, 0.3} x {mlp, linear}
  E2_compression  sync FedAvg (mlp, no dropout) x top-k {1.0, 0.5, 0.25, 0.12} with EF, {0.25, 0.12} without
  E3_staleness    proposed (mlp, no dropout) with stress stragglers, staleness weighting on / off
  E4_loco         sync_fedavg, proposed (mlp, no dropout) x 6 held-out compartments

Each run is saved to results/experiments/<group>/<name>.csv. Existing files are skipped, so an
interrupted grid can simply be restarted.

Usage: python scripts/run_experiments.py [--groups E1_main E2_compression] [--seeds 0 1 2 3 4]
"""
import argparse
import sys
import time
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import load  # noqa: E402
from src.fl.experiment import run_experiment, spec_name  # noqa: E402

OUT = ROOT / "results" / "experiments"
SEEDS = [0, 1, 2, 3, 4]


def grid(seeds: list[int]) -> dict[str, list[dict]]:
    stress = yaml.safe_load(open(ROOT / "configs" / "fl.yaml"))["staleness_stress"]["factor"]
    g = {"E1_main": [], "E2_compression": [], "E3_staleness": [], "E4_loco": []}
    for s in seeds:
        for model in ("mlp", "linear"):
            for method in ("sync_fedavg", "async_fedbuff", "proposed"):
                for drop in (0.0, 0.1, 0.3):
                    g["E1_main"].append({"method": method, "model": model, "seed": s, "dropout": drop})
        for k in (1.0, 0.5, 0.25, 0.12):
            g["E2_compression"].append({"method": "sync_fedavg", "model": "mlp", "seed": s, "topk": k})
        for k in (0.25, 0.12):
            g["E2_compression"].append({"method": "sync_fedavg", "model": "mlp", "seed": s, "topk": k,
                                        "error_feedback": False})
        if stress:
            for w in (True, False):
                g["E3_staleness"].append({"method": "proposed", "model": "mlp", "seed": s,
                                          "stragglers": stress, "weighting": w})
        for team in load.TEAMS:
            for method in ("sync_fedavg", "proposed"):
                g["E4_loco"].append({"method": method, "model": "mlp", "seed": s, "heldout": team})
    return g


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--groups", nargs="+", default=["E1_main", "E2_compression", "E3_staleness", "E4_loco"])
    ap.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    a = ap.parse_args()
    samples = pd.read_parquet(ROOT / "data_processed" / "samples.parquet")
    specs = grid(a.seeds)
    for group in a.groups:
        out_dir = OUT / group
        out_dir.mkdir(parents=True, exist_ok=True)
        todo = [s for s in specs[group] if not (out_dir / f"{spec_name(s)}.csv").exists()]
        print(f"{group}: {len(specs[group])} runs, {len(todo)} to do", flush=True)
        t0 = time.time()
        for i, spec in enumerate(todo, 1):
            run_experiment(spec, samples).to_csv(out_dir / f"{spec_name(spec)}.csv", index=False)
            if i % 10 == 0 or i == len(todo):
                print(f"  {i}/{len(todo)} done ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
