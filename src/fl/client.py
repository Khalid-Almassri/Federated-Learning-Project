"""Flower client for one greenhouse compartment.

The client holds only its own compartment's rows. It shares two things:
per-feature scaling stats (count, sum, sum of squares) once at the start,
and, each time it is selected, the update delta = trained - received weights
from FedProx local training, optionally compressed (top-k + 8-bit + error
feedback, see compress.py) when the fit config carries 'topk_frac'.

fit() returns the delta (or its compressed payload) rather than full weights,
because the custom discrete-event server aggregates deltas.
"""
import numpy as np
import pandas as pd
from flwr.client import NumPyClient

from .. import metrics, model, train
from ..data import features, fedstats
from . import compress


class GreenhouseClient(NumPyClient):
    def __init__(self, team: str, train_df: pd.DataFrame, test_df: pd.DataFrame,
                 feats: list[str], model_cfg: dict, seed: int = 0):
        for df in (train_df, test_df):
            assert set(df["team"]) <= {team}, "a client may only hold its own compartment's data"
        self.team = team
        self.compartment = int(train_df["compartment"].iloc[0])
        self.train_df, self.test_df = train_df, test_df
        self.feats, self.model_cfg, self.seed = feats, model_cfg, seed
        self.net = model.build(len(feats), model_cfg, seed)
        self.scaling = None
        self.ef: compress.ErrorFeedback | None = None  # created on the first compressed fit

    # --- scaling (federated stats) ---
    def scaling_stats(self) -> dict:
        return {"x": fedstats.client_stats(self.train_df[self.feats].to_numpy()),
                "y": fedstats.client_stats(self.train_df[[features.TARGET]].to_numpy())}

    def set_scaling(self, x_mean, x_std, y_mean: float, y_std: float) -> None:
        self.scaling = (np.asarray(x_mean), np.asarray(x_std), float(y_mean), float(y_std))
        self._x_train = self._x(self.train_df)
        self._y_train = (self.train_df[features.TARGET].to_numpy() - y_mean) / y_std
        self._x_test = self._x(self.test_df)

    def _x(self, df: pd.DataFrame) -> np.ndarray:
        x_mean, x_std, _, _ = self.scaling
        return fedstats.standardize(df[self.feats].to_numpy(), x_mean, x_std)

    def _round_seed(self, config: dict) -> int:
        seq = np.random.SeedSequence([self.seed, self.compartment, int(config.get("round", 0))])
        return int(seq.generate_state(1)[0])

    # --- Flower API ---
    def get_parameters(self, config):
        return model.get_weights(self.net)

    def fit(self, parameters, config):
        assert self.scaling is not None, "call set_scaling() before training"
        model.set_weights(self.net, parameters)
        cfg = {**self.model_cfg, "epochs": int(config.get("local_epochs", 5))}
        if "lr" in config:
            cfg["lr"] = float(config["lr"])
        hist = train.train(self.net, self._x_train, self._y_train, cfg, self._round_seed(config),
                           mu=float(config.get("mu", 0.0)), global_weights=parameters)
        trained = model.get_weights(self.net)
        delta = [t - p for t, p in zip(trained, parameters)]
        meta = {"version": int(config.get("version", 0)), "compartment": self.compartment,
                "train_mse": float(hist[-1])}
        if "topk_frac" not in config:
            return delta, len(self.train_df), meta
        if self.ef is None:
            self.ef = compress.ErrorFeedback(bool(config.get("error_feedback", True)))
        p = self.ef.step(compress.flatten(delta), float(config["topk_frac"]), bool(config.get("quantize", True)))
        meta.update({"compressed": 1, "payload_bytes": compress.payload_bytes(p)})
        return p.to_ndarrays(), len(self.train_df), meta

    def evaluate(self, parameters, config):
        """Local test weeks (or training rows if config['split'] == 'train'), in kg/m2.

        Returns MSE as the loss, plus RMSE, MAE and error sums. The sums (sse, sae,
        sum_y, sum_y2) let the server compute global RMSE, MAE and R2 without ever
        seeing a record.
        """
        model.set_weights(self.net, parameters)
        _, _, y_mean, y_std = self.scaling
        use_train = config.get("split") == "train"
        x, df = (self._x_train, self.train_df) if use_train else (self._x_test, self.test_df)
        pred = train.predict(self.net, x) * y_std + y_mean
        y = df[features.TARGET].to_numpy()
        err = y - pred
        return metrics.rmse(y, pred) ** 2, len(y), {
            "rmse": metrics.rmse(y, pred), "mae": metrics.mae(y, pred),
            "sse": float(np.sum(err ** 2)), "sae": float(np.sum(np.abs(err))),
            "sum_y": float(np.sum(y)), "sum_y2": float(np.sum(y ** 2)),
        }


def make_clients(train_df: pd.DataFrame, test_df: pd.DataFrame, feats: list[str],
                 model_cfg: dict, seed: int = 0) -> list[GreenhouseClient]:
    """One client per compartment, each given only its own rows."""
    return [GreenhouseClient(t, train_df[train_df["team"] == t], test_df[test_df["team"] == t],
                             feats, model_cfg, seed)
            for t in sorted(train_df["team"].unique())]


def federated_scaling(clients: list[GreenhouseClient]) -> int:
    """Server side: combine the clients' stats, send global scaling back. Returns bytes uploaded."""
    stats = [c.scaling_stats() for c in clients]
    x_mean, x_std = fedstats.aggregate([s["x"] for s in stats])
    y_mean, y_std = fedstats.aggregate([s["y"] for s in stats])
    for c in clients:
        c.set_scaling(x_mean, x_std, y_mean[0], y_std[0])
    return sum(fedstats.payload_bytes(s["x"]) + fedstats.payload_bytes(s["y"]) for s in stats)
