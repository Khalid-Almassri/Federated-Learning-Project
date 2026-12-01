import numpy as np
import pandas as pd
import pytest
import yaml
from flwr.common import FitIns, ndarrays_to_parameters, parameters_to_ndarrays

from src import config
from src.data import split
from src.fl import client as fl_client
from src.fl import compress as C
from src.fl.netem import NetworkEmulator
from src.fl.server import Server

RNG = np.random.default_rng(0)
FL = yaml.safe_load(open("configs/fl.yaml"))
FEATS, CFG = config.model_spec("mlp")


def test_topk_keeps_largest_magnitudes_and_zeros_the_rest():
    v = np.array([0.1, -5.0, 0.3, 4.0, -0.2, 2.0])
    out = C.decompress(C.compress(v, topk_frac=0.5, quantize=False))
    np.testing.assert_allclose(out, [0, -5.0, 0, 4.0, 0, 2.0], rtol=1e-6)


def test_decompressed_kept_entries_within_quantization_error():
    """Report 3.1: decompressing gives back the kept entries within a quantization error."""
    v = RNG.normal(size=57)
    p = C.compress(v, topk_frac=0.12, quantize=True)
    out = C.decompress(p)
    kept = p.indices.astype(int)
    assert np.max(np.abs(out[kept] - v[kept])) <= p.step / 2 + 1e-9
    assert np.all(out[np.setdiff1d(np.arange(57), kept)] == 0)


def test_residual_plus_sent_equals_original():
    """Report 3.1: the stored residual plus the sent part always equals the original update."""
    ef = C.ErrorFeedback()
    prev = np.zeros(57)
    for _ in range(20):
        v = RNG.normal(size=57)
        target = v + prev
        p = ef.step(v, 0.12, True)
        np.testing.assert_allclose(C.decompress(p) + ef.residual, target, atol=1e-12)
        prev = ef.residual


def test_error_feedback_delivers_the_signal_over_time():
    """With EF the total sent tracks the total update; without EF most of it is lost."""
    v = RNG.normal(size=57)  # same update every round
    ef, no_ef = C.ErrorFeedback(True), C.ErrorFeedback(False)
    sent_ef = sum(C.decompress(ef.step(v, 0.12, True)) for _ in range(200))
    sent_no = sum(C.decompress(no_ef.step(v, 0.12, True)) for _ in range(200))
    target = 200 * v
    assert np.linalg.norm(sent_ef - target) < 0.05 * np.linalg.norm(target)
    assert np.linalg.norm(sent_no - target) > 0.5 * np.linalg.norm(target)


def test_payload_bytes_and_ratio_for_main_model():
    p = C.compress(RNG.normal(size=57), 0.12, True)
    assert p.indices.size == 7
    assert C.payload_bytes(p) == 7 * 1 + 7 * 1 + 8  # values + 1-byte indices + min/step
    assert 57 * 4 / C.payload_bytes(p) >= 10
    dense = C.compress(RNG.normal(size=57), 1.0, False)
    assert C.payload_bytes(dense) == 57 * 4


def test_bitmap_used_when_cheaper():
    p = C.compress(RNG.normal(size=57), 0.5, True)  # 28 kept: list 28 B > bitmap 8 B
    assert C.payload_bytes(p) == 28 + 8 + 8


def test_constant_vector_and_roundtrip_through_ndarrays():
    p = C.compress(np.full(10, 0.3), 1.0, True)
    np.testing.assert_allclose(C.decompress(p), 0.3, rtol=1e-6)
    q = C.Payload.from_ndarrays(C.compress(RNG.normal(size=57), 0.12, True).to_ndarrays())
    assert q.size == 57 and q.quantized


def test_flatten_unflatten_roundtrip():
    ws = [RNG.normal(size=(4, 12)).astype(np.float32), RNG.normal(size=4).astype(np.float32)]
    back = C.unflatten(C.flatten(ws), ws)
    for a, b in zip(ws, back):
        np.testing.assert_array_equal(a, b)


@pytest.fixture(scope="module")
def data():
    return split.temporal(pd.read_parquet("data_processed/samples.parquet"))


def test_client_compressed_fit_through_flower(data):
    tr, te = data
    cs = fl_client.make_clients(tr, te, FEATS, CFG)
    fl_client.federated_scaling(cs)
    fc = cs[0].to_client()
    params = ndarrays_to_parameters(cs[0].get_parameters({}))
    res = fc.fit(FitIns(params, {"local_epochs": 2, "mu": 0.0, "topk_frac": 0.12, "quantize": True,
                                 "error_feedback": True}))
    p = C.Payload.from_ndarrays(parameters_to_ndarrays(res.parameters))
    assert res.metrics["compressed"] == 1 and res.metrics["payload_bytes"] == C.payload_bytes(p) == 22
    assert cs[0].ef.residual is not None


def test_server_counts_compressed_upload_bytes(data):
    tr, te = data
    train_cfg = {**FL["training"], "local_epochs": 2,
                 "compression": {**FL["training"]["compression"], "enabled": True}}
    clients = fl_client.make_clients(tr, te, FEATS, CFG, 0)
    s = Server(clients, NetworkEmulator(len(clients), FL["network"], 0), FEATS, CFG, train_cfg, 0)
    log = s.run_sync(2)
    up_after_scaling = log["bytes_up"].iloc[0]
    assert FL["training"]["compression"]["topk_frac"] == 0.25
    assert log["bytes_up"].iloc[-1] - up_after_scaling == 2 * len(clients) * 30
    assert log["version"].iloc[-1] == 2
