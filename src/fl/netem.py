"""Seeded network emulator: delay, bandwidth, compute speed and dropout per client.

Each client gets a fixed profile drawn once from the seed (some clients are
slow: stragglers). Every message then gets multiplicative jitter, and every
upload may be lost with probability `dropout`. Each client draws from its own
random stream, so a run is reproducible exactly for a given seed and method.
Times are simulated seconds; nothing actually waits.
"""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Profile:
    latency_s: float
    bandwidth_bps: float
    compute_s_per_sample_epoch: float


def _lognormal(rng: np.random.Generator, spec: dict) -> float:
    return float(spec["median"] * np.exp(spec["sigma"] * rng.standard_normal()))


class NetworkEmulator:
    def __init__(self, n_clients: int, cfg: dict, seed: int):
        self.cfg = cfg
        root = np.random.SeedSequence([seed, 7919])
        profile_seq, *msg_seqs = root.spawn(n_clients + 1)
        prof_rng = np.random.default_rng(profile_seq)
        self.profiles = [
            Profile(_lognormal(prof_rng, cfg["latency_s"]),
                    _lognormal(prof_rng, cfg["bandwidth_bps"]),
                    _lognormal(prof_rng, cfg["compute_s_per_sample_epoch"]))
            for _ in range(n_clients)
        ]
        self._rngs = [np.random.default_rng(s) for s in msg_seqs]

    def _jitter(self, cid: int) -> float:
        return float(np.exp(self.cfg["jitter_sigma"] * self._rngs[cid].standard_normal()))

    def transfer_time(self, cid: int, nbytes: int) -> float:
        """Latency plus serialization time of one message of nbytes."""
        p = self.profiles[cid]
        return p.latency_s * self._jitter(cid) + nbytes * 8 / p.bandwidth_bps

    def train_time(self, cid: int, n_samples: int, epochs: int) -> float:
        """Local training time; clients listed under cfg['stragglers'] are slowed by its factor
        (staleness stress test only)."""
        p = self.profiles[cid]
        slow = self.cfg.get("stragglers") or {}
        factor = slow.get("factor", 1.0) if cid in slow.get("clients", []) else 1.0
        return p.compute_s_per_sample_epoch * n_samples * epochs * factor * self._jitter(cid)

    def dropped(self, cid: int) -> bool:
        """Is this upload lost? Drawn from the client's own stream."""
        return bool(self._rngs[cid].random() < self.cfg["dropout"])

    def round_trip(self, cid: int, down_bytes: int, up_bytes: int, n_samples: int,
                   epochs: int) -> tuple[float, bool]:
        """Download model, train, upload update: (elapsed seconds, upload lost?)."""
        t = (self.transfer_time(cid, down_bytes) + self.train_time(cid, n_samples, epochs)
             + self.transfer_time(cid, up_bytes))
        return t, self.dropped(cid)
