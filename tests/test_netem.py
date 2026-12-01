import numpy as np
import pytest
import yaml

from src.fl.netem import NetworkEmulator

NET = yaml.safe_load(open("configs/fl.yaml"))["network"]


def _cfg(**over):
    return {**NET, **over}


def test_same_seed_same_run_different_seed_differs():
    def trace(seed):
        em = NetworkEmulator(6, _cfg(dropout=0.3), seed)
        return [em.round_trip(c, 228, 228, 16, 5) for c in range(6) for _ in range(20)], em.profiles
    a, b, c = trace(1), trace(1), trace(2)
    assert a == b
    assert a != c


def test_dropout_rate_matches_setting():
    em = NetworkEmulator(6, _cfg(dropout=0.3), 0)
    drops = [em.dropped(c) for c in range(6) for _ in range(5000)]
    assert np.mean(drops) == pytest.approx(0.3, abs=0.01)
    em0 = NetworkEmulator(6, _cfg(dropout=0.0), 0)
    assert not any(em0.dropped(c) for c in range(6) for _ in range(1000))


def test_transfer_time_without_jitter():
    em = NetworkEmulator(3, _cfg(jitter_sigma=0.0), 0)
    p = em.profiles[1]
    assert em.transfer_time(1, 1000) == pytest.approx(p.latency_s + 8000 / p.bandwidth_bps)
    assert em.train_time(1, 16, 5) == pytest.approx(p.compute_s_per_sample_epoch * 80)


def test_profiles_follow_configured_medians():
    em = NetworkEmulator(4000, NET, 0)
    lat = np.median([p.latency_s for p in em.profiles])
    bw = np.median([p.bandwidth_bps for p in em.profiles])
    cmp_ = np.median([p.compute_s_per_sample_epoch for p in em.profiles])
    assert lat == pytest.approx(NET["latency_s"]["median"], rel=0.05)
    assert bw == pytest.approx(NET["bandwidth_bps"]["median"], rel=0.05)
    assert cmp_ == pytest.approx(NET["compute_s_per_sample_epoch"]["median"], rel=0.06)


def test_stragglers_slow_only_listed_clients():
    base = NetworkEmulator(3, _cfg(jitter_sigma=0.0), 0)
    slow = NetworkEmulator(3, _cfg(jitter_sigma=0.0, stragglers={"clients": [1], "factor": 8.0}), 0)
    assert slow.train_time(1, 16, 5) == pytest.approx(8 * base.train_time(1, 16, 5))
    assert slow.train_time(0, 16, 5) == pytest.approx(base.train_time(0, 16, 5))


def test_clients_streams_are_independent():
    """Extra messages on one client must not change another client's draws."""
    a, b = NetworkEmulator(3, NET, 5), NetworkEmulator(3, NET, 5)
    for _ in range(10):
        a.round_trip(0, 100, 100, 16, 5)
    assert a.round_trip(2, 100, 100, 16, 5) == b.round_trip(2, 100, 100, 16, 5)
