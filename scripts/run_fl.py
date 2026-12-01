"""Run one federated experiment and save its per-version log.

Example: python scripts/run_fl.py --method proposed --model mlp --seed 0 --dropout 0.3
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.fl.experiment import METHODS, run_experiment, spec_name  # noqa: E402

OUT = ROOT / "results" / "fl"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", default="sync_fedavg", choices=list(METHODS))
    ap.add_argument("--model", default="mlp")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--topk", type=float, help="override compression level (turns compression on)")
    ap.add_argument("--no-ef", action="store_true", help="disable error feedback")
    ap.add_argument("--no-weighting", action="store_true", help="disable async staleness weighting")
    ap.add_argument("--stragglers", type=float, help="slow-down factor for the stress clients")
    ap.add_argument("--heldout", help="leave-one-compartment-out: team to hold out")
    a = ap.parse_args()
    spec = {"method": a.method, "model": a.model, "seed": a.seed, "dropout": a.dropout}
    if a.topk is not None:
        spec["topk"] = a.topk
    if a.no_ef:
        spec["error_feedback"] = False
    if a.no_weighting:
        spec["weighting"] = False
    if a.stragglers:
        spec["stragglers"] = a.stragglers
    if a.heldout:
        spec["heldout"] = a.heldout
    log = run_experiment(spec)
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{spec_name(spec)}.csv"
    log.to_csv(path, index=False)
    last = log.iloc[-1]
    print(f"{path.name}: version {last['version']}, sim time {last['sim_time_s']:.0f}s, RMSE {last['rmse']:.3f}, "
          f"max staleness {log['max_staleness'].max()}, upload bytes {last['bytes_up']}")


if __name__ == "__main__":
    main()
