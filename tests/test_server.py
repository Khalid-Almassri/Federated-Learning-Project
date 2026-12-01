import copy

import numpy as np
import pandas as pd
import pytest
import yaml

from src import config, metrics, model, train
from src.data import features, split
from src.fl import client as fl_client
from src.fl.netem import NetworkEmulator
from src.fl.server import Server, nbytes

FL = yaml.safe_load(open("configs/fl.yaml"))
FEATS, CFG = config.model_spec("mlp")


@pytest.fixture(scope="module")
def data():
    return split.temporal(pd.read_parquet("data_processed/samples.parquet"))


def make_server(data, seed=0, dropout=0.0, epochs=2):
    tr, te = data
    net_cfg = {**FL["network"], "dropout": dropout}
    train_cfg = {**FL["training"], "local_epochs": epochs}
    clients = fl_client.make_clients(tr, te, FEATS, CFG, seed)
    return Server(clients, NetworkEmulator(len(clients), net_cfg, seed), FEATS, CFG, train_cfg, seed)


def test_sync_round_is_sample_weighted_fedavg(data):
    s = make_server(data)
    s.setup_scaling()
    w0 = copy.deepcopy(s.global_w)
    # what each client would send from w0 in round 0 (clients are deterministic per round)
    ref = make_server(data)
    ref.setup_scaling()
    outs = [c.fit(w0, {"local_epochs": 2, "mu": 0.0, "version": 0, "round": 0}) for c in ref.clients]
    expected = [w + sum(o[1] * o[0][k] for o in outs) / sum(o[1] for o in outs) for k, w in enumerate(w0)]
    arrivals = [s.dispatch(cid) for cid in range(len(s.clients))]
    s.apply(arrivals, [a.n for a in arrivals])
    for got, exp in zip(s.global_w, expected):
        np.testing.assert_allclose(got, exp, atol=1e-7)
    assert s.version == 1


def test_sync_run_reproducible_and_logged(data):
    a = make_server(data, seed=3).run_sync(3)
    b = make_server(data, seed=3).run_sync(3)
    pd.testing.assert_frame_equal(a, b)
    assert list(a["version"]) == [0, 1, 2, 3]
    assert a["sim_time_s"].is_monotonic_increasing
    assert {"rmse", "mae", "r2", "bytes_total", "sim_time_s"} <= set(a.columns)


def test_bytes_counted_per_message(data):
    s = make_server(data)
    log = s.run_sync(2)
    n_cli, model_bytes = len(s.clients), nbytes(s.global_w, FL["training"]["bytes_per_value"])
    scaling_up = sum(  # count, sum, sum of squares for x and y, float64
        8 * (1 + 2 * len(FEATS)) + 8 * (1 + 2) for _ in range(n_cli))
    assert log["bytes_up"].iloc[-1] == scaling_up + 2 * n_cli * model_bytes
    assert log["bytes_down"].iloc[-1] - log["bytes_down"].iloc[0] == 2 * n_cli * model_bytes


def test_sync_waits_for_slowest_surviving_client(data):
    s = make_server(data)
    s.setup_scaling()
    t0 = s.now
    arrivals = [s.dispatch(cid) for cid in range(len(s.clients))]
    assert max(a.time for a in arrivals) > t0
    s2 = make_server(data)
    log = s2.run_sync(1)
    assert log["sim_time_s"].iloc[1] == pytest.approx(max(a.time for a in arrivals))


def test_all_uploads_lost_leaves_model_unchanged(data):
    s2 = make_server(data, dropout=1.0)
    log = s2.run_sync(2)
    assert list(log["version"]) == [0, 0, 0]
    assert log["updates_lost"].iloc[-1] == 2 * len(s2.clients)
    for a, b in zip(s2.global_w, make_server(data, dropout=1.0).global_w):
        np.testing.assert_array_equal(a, b)


def test_federated_evaluation_equals_pooled(data):
    tr, te = data
    s = make_server(data)
    s.run_sync(2)
    got = s.evaluate()
    sc = s.clients[0].scaling
    net = model.build(len(FEATS), CFG, 0)
    model.set_weights(net, s.global_w)
    x = (te[FEATS].to_numpy() - sc[0]) / sc[1]
    pred = train.predict(net, x) * sc[3] + sc[2]
    exp = metrics.all_metrics(te[features.TARGET].to_numpy(), pred)
    for k in ("rmse", "mae", "r2"):
        assert got[k] == pytest.approx(exp[k], rel=1e-5)
