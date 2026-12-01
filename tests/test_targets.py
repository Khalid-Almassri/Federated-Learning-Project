import numpy as np
import pandas as pd
import pytest

from src.fl import targets


def _log(train_rmse, times=None):
    times = times if times is not None else [10.0 * i for i in range(len(train_rmse))]
    return pd.DataFrame({"version": range(len(train_rmse)), "train_rmse": train_rmse, "sim_time_s": times})


def test_threshold_is_95_percent_of_improvement():
    ref = _log([1.0, 0.6, 0.5, 0.5, 0.5])
    # plateau over versions 2..4 = 0.5, improvement 0.5, 95% of it -> 1.0 - 0.475
    assert targets.threshold(ref, 0.95, (2, 4)) == pytest.approx(0.525)


def test_time_to_target_first_crossing_and_never():
    log = _log([1.0, 0.7, 0.52, 0.6, 0.5], times=[0, 5, 12, 20, 31])
    assert targets.time_to_target(log, 0.525) == 12
    assert np.isnan(targets.time_to_target(log, 0.1))


def test_default_metric_is_training_error():
    import yaml
    assert yaml.safe_load(open("configs/fl.yaml"))["target"]["metric"] == "train_rmse"
