import pandas as pd
import pytest

from src.data import load
from src.fl import experiment
from src.fl.experiment import run_experiment, spec_name


@pytest.fixture(scope="module")
def samples():
    return pd.read_parquet("data_processed/samples.parquet")


def test_spec_names_are_unique_per_setting():
    a = spec_name({"method": "proposed", "model": "mlp", "seed": 0, "dropout": 0.3})
    b = spec_name({"method": "proposed", "model": "mlp", "seed": 0, "dropout": 0.3, "weighting": False})
    c = spec_name({"method": "sync_fedavg", "model": "mlp", "seed": 0, "heldout": "AICU"})
    assert len({a, b, c}) == 3 and "loco-AICU" in c


def test_methods_match_report_design():
    assert experiment.METHODS["sync_fedavg"] == {"mode": "sync", "mu": 0.0, "compression": False}
    assert experiment.METHODS["proposed"]["mode"] == "async" and experiment.METHODS["proposed"]["compression"]


def test_run_logs_metadata_and_per_client_rmse(samples, monkeypatch):
    log = run_experiment({"method": "proposed", "model": "mlp", "seed": 0, "dropout": 0.1}, samples)
    last = log.iloc[-1]
    assert last["method"] == "proposed" and last["topk_frac"] == 0.25 and last["mu"] == 0.01
    per_client = [c for c in log.columns if c.startswith("rmse_c")]
    assert sorted(int(c[6:]) for c in per_client) == sorted(load.COMPARTMENT.values())
    assert last["worst_client_ratio"] >= 1.0


def test_loco_trains_on_five_and_tests_only_the_held_out(samples):
    log = run_experiment({"method": "sync_fedavg", "model": "mlp", "seed": 0, "heldout": "Digilog"}, samples)
    per_client = [c for c in log.columns if c.startswith("rmse_c")]
    assert per_client == [f"rmse_c{load.COMPARTMENT['Digilog']}"]
    assert log["rmse"].iloc[-1] == pytest.approx(log[per_client[0]].iloc[-1])
    # 5 training clients' updates per round
    assert log["updates_applied"].iloc[1] == 5
