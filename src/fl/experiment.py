"""One federated run from a spec dict; shared by scripts/run_fl.py and scripts/run_experiments.py.

Spec keys (all but method/model/seed optional):
  method: sync_fedavg | async_fedbuff | proposed     (see METHODS)
  model: mlp | linear        seed: int        dropout: float
  topk: float                (override the compression level; implies compression on)
  error_feedback: bool       weighting: bool  (async staleness weighting)
  stragglers: float          (slow-down factor for the stress clients in configs/fl.yaml)
  heldout: team name         (leave-one-compartment-out: train on the other 5, test on this one)
"""
from pathlib import Path

import pandas as pd
import yaml

from .. import config
from ..data import split
from . import client as fl_client
from .netem import NetworkEmulator
from .server import Server

ROOT = Path(__file__).resolve().parents[2]

METHODS = {
    "sync_fedavg": {"mode": "sync", "mu": 0.0, "compression": False},
    "async_fedbuff": {"mode": "async", "mu": 0.0, "compression": False},
    "proposed": {"mode": "async", "mu": 0.01, "compression": True},  # async + FedProx + compression
}


def spec_name(spec: dict) -> str:
    parts = [spec["method"], spec["model"], f"drop{spec.get('dropout', 0.0)}"]
    if "topk" in spec:
        parts.append(f"topk{spec['topk']}")
    if spec.get("error_feedback") is False:
        parts.append("noef")
    if spec.get("weighting") is False:
        parts.append("noweight")
    if spec.get("stragglers"):
        parts.append(f"slow{spec['stragglers']}")
    if spec.get("heldout"):
        parts.append(f"loco-{spec['heldout']}")
    parts.append(f"seed{spec['seed']}")
    return "_".join(parts)


def run_experiment(spec: dict, samples: pd.DataFrame | None = None) -> pd.DataFrame:
    fl_cfg = yaml.safe_load(open(ROOT / "configs" / "fl.yaml"))
    method = METHODS[spec["method"]]
    seed = int(spec["seed"])

    net_cfg = {**fl_cfg["network"], "dropout": float(spec.get("dropout", 0.0))}
    if spec.get("stragglers"):
        net_cfg["stragglers"] = {"clients": fl_cfg["staleness_stress"]["clients"], "factor": float(spec["stragglers"])}
    train_cfg = {**fl_cfg["training"], "mu": method["mu"]}
    comp = {**train_cfg["compression"], "enabled": method["compression"] or "topk" in spec}
    if "topk" in spec:
        comp["topk_frac"] = float(spec["topk"])
    if "error_feedback" in spec:
        comp["error_feedback"] = bool(spec["error_feedback"])
    train_cfg["compression"] = comp
    feats, model_cfg = config.model_spec(spec["model"])

    if samples is None:
        samples = pd.read_parquet(ROOT / "data_processed" / "samples.parquet")
    heldout = spec.get("heldout")
    if heldout:
        held = samples["team"] == heldout
        clients = fl_client.make_clients(samples[~held], samples[~held].iloc[:0], feats, model_cfg, seed)
        hold_df = samples[held]
        eval_clients = [fl_client.GreenhouseClient(heldout, hold_df, hold_df, feats, model_cfg, seed)]
    else:
        tr, te = split.temporal(samples)
        clients = fl_client.make_clients(tr, te, feats, model_cfg, seed)
        eval_clients = None
    server = Server(clients, NetworkEmulator(len(clients), net_cfg, seed), feats, model_cfg, train_cfg, seed,
                    eval_clients=eval_clients)

    if method["mode"] == "sync":
        log = server.run_sync(train_cfg["rounds"])
    else:
        ac = fl_cfg["async"]
        log = server.run_async(ac["versions"], ac["buffer_k"], ac["staleness_alpha"],
                               bool(spec.get("weighting", ac["staleness_weighting"])))
    meta = {"method": spec["method"], "mode": method["mode"], "model": spec["model"], "seed": seed,
            "dropout": net_cfg["dropout"], "mu": method["mu"],
            "topk_frac": comp["topk_frac"] if comp["enabled"] else 1.0,
            "error_feedback": comp["error_feedback"] if comp["enabled"] else None,
            "weighting": bool(spec.get("weighting", True)) if method["mode"] == "async" else None,
            "stragglers": spec.get("stragglers"), "heldout": heldout}
    for i, (k, v) in enumerate(meta.items()):
        log.insert(i, k, v)
    return log
