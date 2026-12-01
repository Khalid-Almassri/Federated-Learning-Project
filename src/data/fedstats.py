"""Federated scaling statistics.

Each client sends only per-feature count, sum and sum of squares of its
training portion. The server combines them into global mean and std, so
no raw reading leaves a client and every client scales inputs the same way.
"""
import numpy as np

BYTES_PER_VALUE = 8  # float64 on the wire


def client_stats(x: np.ndarray) -> dict:
    x = np.asarray(x, dtype=np.float64)
    return {"n": x.shape[0], "s": x.sum(axis=0), "ss": (x ** 2).sum(axis=0)}


def aggregate(stats: list[dict], eps: float = 1e-8) -> tuple[np.ndarray, np.ndarray]:
    """Global mean and population std from the clients' sums."""
    n = sum(st["n"] for st in stats)
    s = sum(st["s"] for st in stats)
    ss = sum(st["ss"] for st in stats)
    mean = s / n
    var = np.maximum(ss / n - mean ** 2, 0.0)
    return mean, np.maximum(np.sqrt(var), eps)


def payload_bytes(st: dict) -> int:
    """Upload size of one client's stats: count + sum + sum of squares."""
    return BYTES_PER_VALUE * (1 + st["s"].size + st["ss"].size)


def standardize(x: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return (np.asarray(x, dtype=np.float64) - mean) / std
