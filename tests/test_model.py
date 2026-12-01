import numpy as np
import pandas as pd
import pytest

from src import central, metrics, model, train
from src.data import features, split

CFG = {"hidden": 8, "layers": 1, "lr": 1e-2, "weight_decay": 0.0, "epochs": 50, "batch_size": 16}


def test_metrics_known_values():
    y, p = np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.0, 5.0])
    assert metrics.rmse(y, p) == pytest.approx(np.sqrt(4 / 3))
    assert metrics.mae(y, p) == pytest.approx(2 / 3)
    assert metrics.r2(y, y) == 1.0


def test_weights_roundtrip():
    a, b = model.build(11, CFG, 0), model.build(11, CFG, 1)
    model.set_weights(b, model.get_weights(a))
    for wa, wb in zip(model.get_weights(a), model.get_weights(b)):
        np.testing.assert_array_equal(wa, wb)
    assert model.n_params(a) == 11 * 8 + 8 + 8 + 1


def test_training_reduces_loss_and_is_deterministic():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(64, 11))
    y = x[:, 0] - 0.5 * x[:, 1]
    runs = []
    for _ in range(2):
        net = model.build(11, CFG, 3)
        hist = train.train(net, x, y, CFG, seed=3)
        runs.append(train.predict(net, x))
    assert hist[-1] < 0.5 * hist[0]
    np.testing.assert_array_equal(runs[0], runs[1])


def test_scaler_uses_training_rows_only():
    samples = pd.read_parquet("data_processed/samples.parquet")
    tr, te = split.temporal(samples)
    sc = central.Scaler(tr, features.CORE_FEATURES)
    xs = sc.x(tr)
    np.testing.assert_allclose(xs.mean(axis=0), 0, atol=1e-10)
    assert sc.y_mean == pytest.approx(tr[features.TARGET].mean())
    assert not np.allclose(sc.x(te).mean(axis=0), 0, atol=1e-3)  # test weeks are not used for scaling


def test_rolling_windows_inside_training_and_forward_only():
    samples = pd.read_parquet("data_processed/samples.parquet")
    tr, _ = split.temporal(samples)
    folds = central.rolling_splits(tr)
    assert len(folds) == 2
    for fit, val in folds:
        assert fit["harvest_date"].max() < val["harvest_date"].min()
        assert val["harvest_date"].max() <= split.CUTOFF
        assert val.groupby("team").size().min() >= 3
