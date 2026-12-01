"""Centralized baseline: one MLP trained on the pooled training data of all compartments.

Scaling uses the same federated statistics the FL runs use (count, sum and
sum of squares per client), so every method sees identically scaled inputs.
Hyperparameters are chosen by rolling-origin validation inside the training
harvests (each window is predicted from earlier harvests only), never on the
test weeks. Rolling origins reward models that cope with the seasonal rise
in yield, which a single late window missed.
"""
import itertools

import numpy as np
import pandas as pd

from . import metrics, model, train
from .data import features, fedstats

# (validation start, validation end): fit on harvests before start, validate on the window.
VAL_WINDOWS = [
    (pd.Timestamp("2020-04-01"), pd.Timestamp("2020-04-14")),
    (pd.Timestamp("2020-04-15"), pd.Timestamp("2020-04-30")),
]
SEEDS = [0, 1, 2, 3, 4]
GRID = {
    "hidden": [4, 8, 16],
    "layers": [0, 1],  # 0 = linear model (no hidden layer)
    "lr": [1e-2, 3e-3],
    "weight_decay": [0.0, 1e-3, 1e-2],
    "epochs": [100, 300],
    "batch_size": [16],
}
FEATURE_SETS = {
    "core": features.CORE_FEATURES,
    "core+prev1": features.CORE_FEATURES + ["y_prev1"],
    "core+prev3": features.CORE_FEATURES + ["y_prev3"],
    "core+prev1+prev3": features.CORE_FEATURES + features.LAG_FEATURES,
}
RIDGE_ALPHAS = [0.1, 1.0, 10.0, 100.0]


def grid_configs(grid: dict = GRID) -> list[dict]:
    """All combinations; a linear model has no hidden width, so it appears once per setting."""
    keys = list(grid)
    out, seen = [], set()
    for vals in itertools.product(*grid.values()):
        cfg = dict(zip(keys, vals))
        if cfg["layers"] == 0:
            cfg["hidden"] = 0
        key = tuple(cfg.values())
        if key not in seen:
            seen.add(key)
            out.append(cfg)
    return out


class Scaler:
    """Global scaling from per-client stats of the training rows only."""

    def __init__(self, train_df: pd.DataFrame, feats: list[str]):
        self.feats = feats
        groups = [g for _, g in train_df.groupby("team")]
        self.x_mean, self.x_std = fedstats.aggregate([fedstats.client_stats(g[feats].to_numpy()) for g in groups])
        y_stats = [fedstats.client_stats(g[[features.TARGET]].to_numpy()) for g in groups]
        y_mean, y_std = fedstats.aggregate(y_stats)
        self.y_mean, self.y_std = float(y_mean[0]), float(y_std[0])

    def x(self, df: pd.DataFrame) -> np.ndarray:
        return fedstats.standardize(df[self.feats].to_numpy(), self.x_mean, self.x_std)

    def y(self, df: pd.DataFrame) -> np.ndarray:
        return (df[features.TARGET].to_numpy() - self.y_mean) / self.y_std

    def unscale_y(self, p: np.ndarray) -> np.ndarray:
        return p * self.y_std + self.y_mean


def fit_predict_mlp(train_df, test_df, feats, cfg, seed) -> np.ndarray:
    sc = Scaler(train_df, feats)
    net = model.build(len(feats), cfg, seed)
    train.train(net, sc.x(train_df), sc.y(train_df), cfg, seed)
    return sc.unscale_y(train.predict(net, sc.x(test_df)))


def fit_predict_ridge(train_df, test_df, feats, alpha) -> np.ndarray:
    sc = Scaler(train_df, feats)
    x, y = sc.x(train_df), sc.y(train_df)
    w = np.linalg.solve(x.T @ x + alpha * np.eye(x.shape[1]), x.T @ y)
    return sc.unscale_y(sc.x(test_df) @ w)


def fit_predict_ensemble(train_df, test_df, feats, cfg, seeds=SEEDS) -> np.ndarray:
    """Average of the per-seed MLP predictions."""
    return np.mean([fit_predict_mlp(train_df, test_df, feats, cfg, s) for s in seeds], axis=0)


def fit_predict_mean(train_df, test_df) -> np.ndarray:
    return np.full(len(test_df), train_df[features.TARGET].mean())


def predict_persistence(test_df) -> np.ndarray:
    """No training: predict each harvest as the mean of that compartment's previous 3 harvests."""
    return test_df["y_prev3"].to_numpy()


def score(test_df: pd.DataFrame, pred: np.ndarray) -> dict:
    """Overall metrics plus the worst-client / mean-client RMSE ratio (report 3.1 target <= 1.5)."""
    out = metrics.all_metrics(test_df[features.TARGET], pred)
    per = pd.Series(pred, index=test_df.index).groupby(test_df["team"]).apply(
        lambda p: metrics.rmse(test_df.loc[p.index, features.TARGET], p))
    out["worst_client_ratio"] = float(per.max() / per.mean())
    out.update({f"rmse_{t}": v for t, v in per.items()})
    return out


def rolling_splits(train_df: pd.DataFrame) -> list[tuple[pd.DataFrame, pd.DataFrame]]:
    d = train_df["harvest_date"]
    return [(train_df[d < start], train_df[(d >= start) & (d <= end)]) for start, end in VAL_WINDOWS]


def select(train_df: pd.DataFrame, feature_sets: dict = FEATURE_SETS, seeds=SEEDS) -> pd.DataFrame:
    """Validation RMSE (rolling windows x seeds) for every feature set and grid config, best first."""
    folds = rolling_splits(train_df)
    rows = []
    for fs_name, feats in feature_sets.items():
        for cfg in grid_configs():
            r = [[metrics.rmse(val[features.TARGET], fit_predict_mlp(fit, val, feats, cfg, s)) for s in seeds]
                 for fit, val in folds]
            per_window = {f"val_rmse_w{i + 1}": float(np.mean(w)) for i, w in enumerate(r)}
            rows.append({"feature_set": fs_name, **cfg, "val_rmse": float(np.mean(r)),
                         "val_rmse_std": float(np.std(np.mean(r, axis=0))), **per_window})
    return pd.DataFrame(rows).sort_values("val_rmse").reset_index(drop=True)


def select_ridge(train_df: pd.DataFrame, feats: list[str]) -> float:
    folds = rolling_splits(train_df)
    errs = {a: np.mean([metrics.rmse(val[features.TARGET], fit_predict_ridge(fit, val, feats, a))
                        for fit, val in folds]) for a in RIDGE_ALPHAS}
    return min(errs, key=errs.get)
