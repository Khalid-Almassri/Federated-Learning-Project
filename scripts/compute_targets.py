"""Fix the per-(model, seed) time-to-target thresholds from the sync FedAvg (dropout 0) logs.

Writes results/fl/targets.csv. Run once after the reference sync runs; later runs only read it.
"""
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.fl import targets  # noqa: E402

FL_DIR = ROOT / "results" / "fl"


def main() -> None:
    tcfg = yaml.safe_load(open(ROOT / "configs" / "fl.yaml"))["target"]
    rows = []
    metric = tcfg["metric"]
    for path in sorted(FL_DIR.glob("sync_*_drop0.0_seed*.csv")):
        log = pd.read_csv(path)
        thr = targets.threshold(log, tcfg["fraction"], tuple(tcfg["plateau_versions"]), metric)
        hit = log[log[metric] <= thr]
        rows.append({"model": log["model"].iloc[0], "seed": int(log["seed"].iloc[0]), "metric": metric,
                     "v0": float(log.loc[log["version"] == 0, metric].iloc[0]),
                     "threshold": thr, "sync_version_at_target": int(hit["version"].iloc[0]),
                     "sync_time_to_target_s": targets.time_to_target(log, thr, metric)})
    out = pd.DataFrame(rows)
    out.to_csv(FL_DIR / "targets.csv", index=False)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
