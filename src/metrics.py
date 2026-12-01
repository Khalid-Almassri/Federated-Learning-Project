"""Regression metrics, all in the target's units (kg/m2 per harvest)."""
import numpy as np


def rmse(y, p) -> float:
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(p)) ** 2)))


def mae(y, p) -> float:
    return float(np.mean(np.abs(np.asarray(y) - np.asarray(p))))


def r2(y, p) -> float:
    y, p = np.asarray(y), np.asarray(p)
    return float(1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2))


def all_metrics(y, p) -> dict:
    return {"rmse": rmse(y, p), "mae": mae(y, p), "r2": r2(y, p)}
