import numpy as np
import pandas as pd
import pytest
import yaml

from src import config
from src.data import split
from src.fl import client as fl_client
from src.fl.netem import NetworkEmulator
from src.fl.server import Server, staleness_weight

FL = yaml.safe_load(open("configs/fl.yaml"))
FEATS, CFG = config.model_spec("mlp")


@pytest.fixture(scope="module")
def data():
    return split.temporal(pd.read_parquet("data_processed/samples.parquet"))


def make_server(data, seed=0, dropout=0.0, epochs=2, compression=False):
    tr, te = data
    net_cfg = {**FL["network"], "dropout": dropout}
    train_cfg = {**FL["training"], "local_epochs": epochs,
                 "compression": {**FL["training"]["compression"], "enabled": compression}}
    clients = fl_client.make_clients(tr, te, FEATS, CFG, seed)
    return Server(clients, NetworkEmulator(len(clients), net_cfg, seed), FEATS, CFG, train_cfg, seed)


@pytest.mark.parametrize("compression", [False, True])
def test_async_k6_without_staleness_weighting_equals_sync_fedavg(data, compression):
    """Report 3.2.6: K = 6, no dropout, weighting off -> identical to sync FedAvg (same seed)."""
    sync_srv, async_srv = make_server(data, compression=compression), make_server(data, compression=compression)
    sync_log = sync_srv.run_sync(4)
    async_log = async_srv.run_async(versions=4, buffer_k=6, alpha=0.5, weighting=False)
    for a, b in zip(sync_srv.global_w, async_srv.global_w):
        np.testing.assert_allclose(a, b, rtol=0, atol=1e-6)
    cols = ["version", "sim_time_s", "rmse", "bytes_total"]
    pd.testing.assert_frame_equal(sync_log[cols], async_log[cols], atol=1e-6)


def test_staleness_weight_formula():
    assert staleness_weight(0, 0.5) == 1.0
    assert staleness_weight(3, 0.5) == pytest.approx(0.5)
    assert staleness_weight(10, 0.5) < staleness_weight(2, 0.5)


def test_async_k3_aggregates_every_3_updates_and_tracks_staleness(data):
    s = make_server(data)
    log = s.run_async(versions=12, buffer_k=3, alpha=0.5)
    assert list(log["version"]) == list(range(13))
    assert (log["updates_applied"].diff().dropna() == 3).all()
    assert log["max_staleness"].max() >= 1  # slower clients deliver updates from older versions
    assert log["sim_time_s"].is_monotonic_increasing


def test_async_faster_than_sync_for_equal_updates(data):
    """K=3 does not wait for stragglers, so the same number of applied updates takes less simulated time."""
    sync_log = make_server(data).run_sync(6)                       # 36 updates
    async_log = make_server(data).run_async(versions=12, buffer_k=3, alpha=0.5)  # 36 updates
    assert async_log["sim_time_s"].iloc[-1] < sync_log["sim_time_s"].iloc[-1]


def test_async_reproducible(data):
    a = make_server(data, seed=2, dropout=0.3).run_async(versions=8, buffer_k=3, alpha=0.5)
    b = make_server(data, seed=2, dropout=0.3).run_async(versions=8, buffer_k=3, alpha=0.5)
    pd.testing.assert_frame_equal(a, b)


def test_async_lost_updates_not_applied_and_no_deadlock(data):
    s = make_server(data, dropout=0.3)
    log = s.run_async(versions=10, buffer_k=3, alpha=0.5)
    assert log["version"].iloc[-1] == 10
    assert log["updates_lost"].iloc[-1] > 0
    assert log["updates_applied"].iloc[-1] == 30
    s_all = make_server(data, dropout=1.0)
    log_all = s_all.run_async(versions=5, buffer_k=3, alpha=0.5)  # must terminate via the guard
    assert log_all["version"].iloc[-1] == 0
