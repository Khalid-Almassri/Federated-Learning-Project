"""Time-to-target: when does a run first cover 95% of sync FedAvg's improvement?

Measured on training RMSE by default (see configs/fl.yaml). The threshold is set
per (model, seed) from the sync FedAvg run without dropout and then applied
unchanged to every other run with that model and seed.
"""
import numpy as np
import pandas as pd


def threshold(reference_log: pd.DataFrame, fraction: float, plateau_versions: tuple[int, int],
              metric: str = "train_rmse") -> float:
    lo, hi = plateau_versions
    m0 = float(reference_log.loc[reference_log["version"] == 0, metric].iloc[0])
    plateau = float(reference_log.loc[reference_log["version"].between(lo, hi), metric].mean())
    return m0 - fraction * (m0 - plateau)


def time_to_target(log: pd.DataFrame, thr: float, metric: str = "train_rmse") -> float:
    """Simulated seconds at the first logged version with metric <= thr; NaN if never reached."""
    hit = log[log[metric] <= thr]
    return float(hit["sim_time_s"].iloc[0]) if len(hit) else float(np.nan)
