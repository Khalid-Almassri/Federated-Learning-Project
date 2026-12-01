import numpy as np
import pandas as pd
import pytest
from flwr.common import EvaluateIns, FitIns, ndarrays_to_parameters, parameters_to_ndarrays

from src import central, config, model, train
from src.data import split
from src.fl import client as fl_client

FEATS, CFG = config.model_spec()  # primary model (one hidden layer)


@pytest.fixture(scope="module")
def data():
    samples = pd.read_parquet("data_processed/samples.parquet")
    return split.temporal(samples)


@pytest.fixture()
def clients(data):
    tr, te = data
    cs = fl_client.make_clients(tr, te, FEATS, CFG, seed=0)
    fl_client.federated_scaling(cs)
    return cs


def _xy(seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(32, len(FEATS)))
    return x, x[:, 0] - x[:, 2]


def test_mu_zero_equals_plain_training():
    x, y = _xy()
    plain, prox = model.build(len(FEATS), CFG, 1), model.build(len(FEATS), CFG, 1)
    g = [w + 0.5 for w in model.get_weights(plain)]
    train.train(plain, x, y, {**CFG, "epochs": 20}, seed=2)
    train.train(prox, x, y, {**CFG, "epochs": 20}, seed=2, mu=0.0, global_weights=g)
    for a, b in zip(model.get_weights(plain), model.get_weights(prox)):
        np.testing.assert_array_equal(a, b)


def test_larger_mu_stays_closer_to_global():
    x, y = _xy()
    dist = {}
    for mu in (0.0, 1.0, 10.0):
        net = model.build(len(FEATS), CFG, 1)
        g = model.get_weights(net)
        train.train(net, x, y, {**CFG, "epochs": 50}, seed=2, mu=mu, global_weights=g)
        dist[mu] = sum(np.sum((w - gw) ** 2) for w, gw in zip(model.get_weights(net), g))
    assert dist[10.0] < dist[1.0] < dist[0.0]


def test_client_holds_only_its_own_rows(data):
    tr, te = data
    with pytest.raises(AssertionError):
        fl_client.GreenhouseClient("AICU", tr, te, FEATS, CFG)
    cs = fl_client.make_clients(tr, te, FEATS, CFG)
    assert [c.team for c in cs] == sorted(tr["team"].unique())
    for c in cs:
        assert set(c.train_df["team"]) == {c.team} and set(c.test_df["team"]) == {c.team}


def test_both_models_configured():
    cfg = config.load()
    assert cfg["primary"] == "mlp"
    feats_mlp, mlp = config.model_spec("mlp")
    feats_lin, lin = config.model_spec("linear")
    assert mlp["layers"] == 1 and lin["layers"] == 0
    assert model.n_params(model.build(len(feats_mlp), mlp, 0)) == len(feats_mlp) * mlp["hidden"] + 2 * mlp["hidden"] + 1
    assert model.n_params(model.build(len(feats_lin), lin, 0)) == len(feats_lin) + 1


def test_linear_model_client_trains(data):
    tr, te = data
    feats, lin = config.model_spec("linear")
    cs = fl_client.make_clients(tr, te, feats, lin)
    fl_client.federated_scaling(cs)
    delta, n, _ = cs[0].fit(cs[0].get_parameters({}), {"local_epochs": 2, "mu": 0.01})
    assert [d.shape for d in delta] == [(1, len(feats)), (1,)] and n == len(cs[0].train_df)


def test_federated_scaling_matches_pooled_scaler(data, clients):
    tr, _ = data
    sc = central.Scaler(tr, FEATS)
    x_mean, x_std, y_mean, y_std = clients[0].scaling
    np.testing.assert_allclose(x_mean, sc.x_mean)
    np.testing.assert_allclose(x_std, sc.x_std)
    assert y_mean == pytest.approx(sc.y_mean) and y_std == pytest.approx(sc.y_std)


def test_fit_returns_delta_and_metadata(clients):
    c = clients[0]
    g = c.get_parameters({})
    delta, n, meta = c.fit(g, {"local_epochs": 3, "mu": 0.1, "version": 7, "round": 1})
    trained = model.get_weights(c.net)
    for gw, d, t in zip(g, delta, trained):
        np.testing.assert_allclose(gw + d, t, rtol=0, atol=1e-7)
    assert n == len(c.train_df) and meta["version"] == 7 and meta["compartment"] == c.compartment
    assert any(np.abs(d).sum() > 0 for d in delta)


def test_fit_is_reproducible(data):
    tr, te = data
    runs = []
    for _ in range(2):
        cs = fl_client.make_clients(tr, te, FEATS, CFG, seed=4)
        fl_client.federated_scaling(cs)
        runs.append(cs[2].fit(cs[2].get_parameters({}), {"local_epochs": 5, "mu": 0.01, "round": 3})[0])
    for a, b in zip(*runs):
        np.testing.assert_array_equal(a, b)


def test_flower_message_round_trip(clients):
    """The client works through Flower's own Client API and parameter serialization."""
    c = clients[1]
    fc = c.to_client()
    params = ndarrays_to_parameters(c.get_parameters({}))
    res = fc.fit(FitIns(params, {"local_epochs": 2, "mu": 0.01, "version": 3}))
    delta = parameters_to_ndarrays(res.parameters)
    assert [d.shape for d in delta] == [w.shape for w in c.get_parameters({})]
    assert res.num_examples == len(c.train_df) and res.metrics["version"] == 3
    ev = fc.evaluate(EvaluateIns(params, {}))
    assert ev.num_examples == len(c.test_df) and ev.metrics["rmse"] > 0
