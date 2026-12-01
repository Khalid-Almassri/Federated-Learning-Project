"""Discrete-event FL server with a simulated clock.

Each dispatch sends the current global model to a client, lets it train, and
schedules the arrival of its update at now + download + training + upload
(from the network emulator). Lost uploads never arrive.

Sync mode (FedAvg): dispatch every client, wait for all updates that were not
lost, then apply the sample-weighted mean of the deltas. The server learns of a
lost upload immediately (no timeout), which favours sync; the async speedup
measured later is therefore conservative.

Async mode (FedBuff, report 3.2.3): updates are taken from the event queue in
arrival order. Each delivered update gets staleness s = current version -
version it trained from and weight n * (1 + s)^(-a), and goes into a buffer.
When the buffer holds K updates they are averaged into the global model, the
version increases, and every idle client receives the new version. A lost
update is discarded and its client waits idle for the next version. With K =
number of clients, no loss and no staleness weighting, this is exactly sync
FedAvg.

Evaluation asks each client for error sums on its own test rows and combines
them, so test data never leaves a client. Evaluation traffic is monitoring
only and is not counted in bytes or time.
"""
import heapq
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .. import model
from . import client as fl_client
from . import compress
from .netem import NetworkEmulator


@dataclass(order=True)
class Arrival:
    time: float
    cid: int
    delta: list[np.ndarray] = field(compare=False)
    n: int = field(compare=False)
    version: int = field(compare=False)
    lost: bool = field(compare=False)


def staleness_weight(s: int, alpha: float) -> float:
    """FedAsync-style polynomial down-weighting: (1 + s)^(-alpha)."""
    return float((1 + s) ** (-alpha))


def nbytes(weights: list[np.ndarray], bytes_per_value: int) -> int:
    return sum(w.size for w in weights) * bytes_per_value


class Server:
    def __init__(self, clients: list[fl_client.GreenhouseClient], net: NetworkEmulator,
                 feats: list[str], model_cfg: dict, train_cfg: dict, seed: int,
                 eval_clients: list[fl_client.GreenhouseClient] | None = None):
        """eval_clients: who scores the test metrics (default: the training clients). For
        leave-one-compartment-out it is the held-out compartment, which never trains."""
        self.clients, self.net, self.train_cfg = clients, net, train_cfg
        self.eval_clients = eval_clients if eval_clients is not None else clients
        self.global_w = model.get_weights(model.build(len(feats), model_cfg, seed))  # version 0
        self.version, self.now = 0, 0.0
        self.bytes_up = self.bytes_down = 0
        self.updates_applied = self.updates_lost = 0
        self.dispatch_count = [0] * len(clients)  # per-client training-round counter (seeds local training)
        self.last_staleness: list[int] = []
        self.log: list[dict] = []
        self.bpv = train_cfg["bytes_per_value"]

    # --- setup ---
    def setup_scaling(self) -> None:
        """Clients upload count/sum/sum-of-squares; server sends back global stats."""
        up = fl_client.federated_scaling(self.clients)
        n_feats = len(self.clients[0].feats)
        down_each = 8 * (2 * n_feats + 2)  # x mean/std + y mean/std, float64
        self.bytes_up += up
        self.bytes_down += down_each * len(self.clients)
        per_client_up = up // len(self.clients)
        self.now += max(self.net.transfer_time(c, per_client_up) + self.net.transfer_time(c, down_each)
                        for c in range(len(self.clients)))
        scaling = self.clients[0].scaling
        for c in self.eval_clients:  # a held-out compartment receives the same global scaling
            if c not in self.clients:
                c.set_scaling(*scaling)

    # --- one client round trip ---
    def dispatch(self, cid: int) -> Arrival:
        c = self.clients[cid]
        cfg = {"local_epochs": self.train_cfg["local_epochs"], "mu": self.train_cfg["mu"],
               "version": self.version, "round": self.dispatch_count[cid]}
        self.dispatch_count[cid] += 1
        comp = self.train_cfg.get("compression", {})
        if comp.get("enabled"):
            cfg.update({"topk_frac": comp["topk_frac"], "quantize": comp["quantize"],
                        "error_feedback": comp["error_feedback"]})
        out, n, meta = c.fit(self.global_w, cfg)
        down = nbytes(self.global_w, self.bpv)  # the global model is sent uncompressed
        if meta.get("compressed"):
            delta = compress.unflatten(compress.decompress(compress.Payload.from_ndarrays(out)), self.global_w)
            up = int(meta["payload_bytes"])
        else:
            delta, up = out, nbytes(out, self.bpv)
        elapsed, lost = self.net.round_trip(cid, down, up, n, cfg["local_epochs"])
        self.bytes_down += down
        self.bytes_up += up  # a lost upload was still transmitted
        return Arrival(self.now + elapsed, cid, delta, n, meta["version"], lost)

    def apply(self, arrivals: list[Arrival], weights: list[float]) -> None:
        """global += sum(w_i * delta_i) / sum(w_i)."""
        total = sum(weights)
        for k in range(len(self.global_w)):
            self.global_w[k] = self.global_w[k] + sum(
                w * a.delta[k] for a, w in zip(arrivals, weights)) / total
        self.version += 1
        self.updates_applied += len(arrivals)

    # --- evaluation and logging ---
    def evaluate(self, split: str = "test") -> dict:
        """Global metrics from client error sums; test split also returns per-compartment RMSE."""
        sse = sae = sy = sy2 = 0.0
        n = 0
        per_client = {}
        for c in (self.eval_clients if split == "test" else self.clients):
            _, n_i, m = c.evaluate(self.global_w, {"split": split})
            sse += m["sse"]; sae += m["sae"]; sy += m["sum_y"]; sy2 += m["sum_y2"]; n += n_i
            per_client[f"rmse_c{c.compartment}"] = m["rmse"]
        out = {"rmse": float(np.sqrt(sse / n)), "mae": sae / n, "r2": 1 - sse / (sy2 - sy ** 2 / n)}
        if split == "test":
            vals = list(per_client.values())
            out["worst_client_ratio"] = max(vals) / float(np.mean(vals))
            out.update(per_client)
        return out

    def record(self) -> None:
        train_rmse = self.evaluate("train")["rmse"]  # convergence measure for time-to-target
        self.log.append({"version": self.version, "sim_time_s": self.now, **self.evaluate(),
                         "train_rmse": train_rmse,
                         "bytes_up": self.bytes_up, "bytes_down": self.bytes_down,
                         "bytes_total": self.bytes_up + self.bytes_down,
                         "updates_applied": self.updates_applied, "updates_lost": self.updates_lost,
                         "max_staleness": max(self.last_staleness, default=0),
                         "mean_staleness": float(np.mean(self.last_staleness)) if self.last_staleness else 0.0})

    # --- sync FedAvg ---
    def run_sync(self, rounds: int) -> pd.DataFrame:
        self.setup_scaling()
        self.record()
        for _ in range(rounds):
            arrivals = [self.dispatch(cid) for cid in range(len(self.clients))]
            self.updates_lost += sum(a.lost for a in arrivals)
            arrived = [a for a in arrivals if not a.lost]
            self.now = max(a.time for a in (arrived or arrivals))
            if arrived:  # if every upload was lost, the model and version stay as they were
                self.last_staleness = [0] * len(arrived)
                self.apply(arrived, [a.n for a in arrived])
            self.record()
        return pd.DataFrame(self.log)

    # --- async FedBuff ---
    def run_async(self, versions: int, buffer_k: int, alpha: float, weighting: bool = True,
                  max_time_s: float = float("inf")) -> pd.DataFrame:
        self.setup_scaling()
        self.record()
        queue: list[Arrival] = [self.dispatch(cid) for cid in range(len(self.clients))]
        heapq.heapify(queue)
        buffer: list[tuple[Arrival, float, int]] = []
        idle: list[int] = []
        max_dispatches = 20 * versions * buffer_k  # guard: stops runs where (almost) every upload is lost
        while self.version < versions and self.now < max_time_s and sum(self.dispatch_count) < max_dispatches:
            if not queue:  # every client idle (all recent uploads lost): restart them on the current model
                queue = [self.dispatch(cid) for cid in sorted(idle)]
                heapq.heapify(queue)
                idle = []
            a = heapq.heappop(queue)
            self.now = a.time
            idle.append(a.cid)
            if a.lost:
                self.updates_lost += 1
                continue
            s = self.version - a.version
            w = a.n * (staleness_weight(s, alpha) if weighting else 1.0)
            buffer.append((a, w, s))
            if len(buffer) == buffer_k:
                self.last_staleness = [s for _, _, s in buffer]
                self.apply([b[0] for b in buffer], [b[1] for b in buffer])
                buffer = []
                self.record()  # log the version before idle clients download it, as sync does
                for cid in sorted(idle):
                    heapq.heappush(queue, self.dispatch(cid))
                idle = []
        return pd.DataFrame(self.log)
