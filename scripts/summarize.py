"""Section K: turn results/experiments/ logs into one table per performance target.

Targets (report Section 1.2.2) and how each is judged:
  T1 accuracy     final test RMSE within 10% of centralized (same model, per-seed means)
  T2 speed        time-to-target >= 1.5x faster than sync FedAvg (same model, dropout, seed);
                  target = 95% of sync FedAvg's (dropout 0) training-RMSE improvement
  T3 dropout      <= 5% RMSE increase at 30% dropout vs the same method at 0%
  T4 compression  >= 10x smaller uploads with <= 2% RMSE increase (sync FedAvg sweep)
  T5 staleness    stable training with staleness up to 10 (target, decided 2026-11-12): every run
                  completes all versions and ends with training RMSE below its initial value
                  (no divergence). Also reported, as an accuracy check: final test RMSE <= 5% above
                  the same method without stress stragglers.
  T6 fairness     worst client RMSE <= 1.5x the mean client RMSE
  T7 LOCO         federated leave-one-compartment-out RMSE within 10% of centralized LOCO

Writes results/summary/T*.csv and results/summary/summary.txt.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.fl import targets  # noqa: E402

EXP = ROOT / "results" / "experiments"
OUT = ROOT / "results" / "summary"


def load_group(group: str) -> list[pd.DataFrame]:
    return [pd.read_csv(p) for p in sorted((EXP / group).glob("*.csv"))]


def final_rows(logs: list[pd.DataFrame]) -> pd.DataFrame:
    return pd.DataFrame([log.iloc[-1] for log in logs]).reset_index(drop=True)


def mean_std(df: pd.DataFrame, by: list[str], col: str) -> pd.DataFrame:
    return df.groupby(by)[col].agg(["mean", "std", "count"]).rename(columns=lambda c: f"{col}_{c}")


def upload_per_update(log: pd.DataFrame) -> float:
    sent = log["updates_applied"].iloc[-1] + log["updates_lost"].iloc[-1]
    return (log["bytes_up"].iloc[-1] - log["bytes_up"].iloc[0]) / sent


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    tcfg = yaml.safe_load(open(ROOT / "configs" / "fl.yaml"))["target"]
    central = pd.read_csv(ROOT / "results" / "central_results.csv")
    report = []

    def emit(title: str, df: pd.DataFrame, fname: str) -> None:
        df.to_csv(OUT / fname)
        report.append(f"== {title} ==\n{df.round(4).to_string()}\n")

    e1_logs = load_group("E1_main")
    if e1_logs:
        e1 = final_rows(e1_logs)
        # T1 accuracy vs centralized
        cen = central[central["fold"] == "temporal"].groupby("model")["rmse"].mean()
        t1 = mean_std(e1, ["model", "method", "dropout"], "rmse")
        t1["central_rmse"] = [cen[m] for m, _, _ in t1.index]
        t1["vs_central_%"] = 100 * (t1["rmse_mean"] / t1["central_rmse"] - 1)
        t1["within_10%"] = t1["vs_central_%"] <= 10
        emit("T1 accuracy: final test RMSE vs centralized", t1, "T1_accuracy.csv")

        # T2 time-to-target and speedup
        refs = {(l["model"].iloc[0], int(l["seed"].iloc[0])): l for l in e1_logs
                if l["method"].iloc[0] == "sync_fedavg" and l["dropout"].iloc[0] == 0.0}
        thr = {k: targets.threshold(v, tcfg["fraction"], tuple(tcfg["plateau_versions"]), tcfg["metric"])
               for k, v in refs.items()}
        locked = ROOT / "results" / "fl" / "targets.csv"
        if locked.exists():  # thresholds must equal the ones locked before the async runs
            for _, r in pd.read_csv(locked).iterrows():
                if (r["model"], r["seed"]) in thr:
                    assert abs(thr[(r["model"], r["seed"])] - r["threshold"]) < 1e-9, "threshold drifted"
        rows = []
        for l in e1_logs:
            m, s, d, meth = l["model"].iloc[0], int(l["seed"].iloc[0]), l["dropout"].iloc[0], l["method"].iloc[0]
            rows.append({"model": m, "seed": s, "dropout": d, "method": meth,
                         "ttt_s": targets.time_to_target(l, thr[(m, s)], tcfg["metric"])})
        tt = pd.DataFrame(rows)
        sync = tt[tt["method"] == "sync_fedavg"].set_index(["model", "dropout", "seed"])["ttt_s"]
        tt["speedup"] = [sync.get((r.model, r.dropout, r.seed), np.nan) / r.ttt_s for r in tt.itertuples()]
        g = tt.groupby(["model", "method", "dropout"])
        t2 = pd.DataFrame({"ttt_mean_s": g["ttt_s"].mean(), "reached": g["ttt_s"].count(),
                           "runs": g.size(), "speedup_mean": g["speedup"].mean(),
                           "speedup_min": g["speedup"].min()})
        t2["met_1.5x_every_seed"] = (t2["speedup_min"] >= 1.5) & (t2["reached"] == t2["runs"])
        emit("T2 speed: time-to-target and speedup vs sync FedAvg (same dropout, seed)", t2, "T2_speed.csv")
        tt.to_csv(OUT / "T2_speed_per_seed.csv", index=False)

        # T3 dropout robustness
        piv = e1.pivot_table(index=["model", "method", "seed"], columns="dropout", values="rmse")
        loss = 100 * (piv.div(piv[0.0], axis=0) - 1)
        t3 = loss.groupby(["model", "method"]).agg(["mean", "std", "max"])
        t3.columns = [f"rmse_change_%_drop{d}_{s}" for d, s in t3.columns]
        t3["met_<=5%_at_0.3"] = t3["rmse_change_%_drop0.3_mean"] <= 5
        emit("T3 dropout: RMSE change vs 0% dropout (same method)", t3.drop(columns=[c for c in t3.columns
                                                                              if "drop0.0" in c]), "T3_dropout.csv")

        # T6 fairness + bytes (max staleness over the whole run, not just the final version)
        e1["max_staleness"] = [l["max_staleness"].max() for l in e1_logs]
        t6 = e1.groupby(["model", "method", "dropout"]).agg(worst_client_ratio=("worst_client_ratio", "mean"),
                                                            upload_bytes=("bytes_up", "mean"),
                                                            total_bytes=("bytes_total", "mean"),
                                                            max_staleness=("max_staleness", "max"))
        t6["fair_<=1.5"] = t6["worst_client_ratio"] <= 1.5
        emit("T6 fairness and traffic", t6, "T6_fairness_traffic.csv")

    e2_logs = load_group("E2_compression")
    if e2_logs and e1_logs:
        base_logs = [l for l in e1_logs if l["method"].iloc[0] == "sync_fedavg" and l["model"].iloc[0] == "mlp"
                     and l["dropout"].iloc[0] == 0.0]
        rows = []
        for l in base_logs + e2_logs:
            comp = l["topk_frac"].iloc[0] if l["error_feedback"].notna().iloc[0] else None
            ef = l["error_feedback"].iloc[0]
            label = "none" if comp is None else f"top{comp}" + ("" if ef in (True, "True") else " noEF")
            rows.append({"setting": label, "seed": int(l["seed"].iloc[0]), "rmse": l["rmse"].iloc[-1],
                         "bytes_per_update": upload_per_update(l)})
        c = pd.DataFrame(rows)
        t4 = c.groupby("setting").agg(bytes_per_update=("bytes_per_update", "mean"), rmse_mean=("rmse", "mean"),
                                      rmse_std=("rmse", "std"))
        t4["ratio_x"] = t4.loc["none", "bytes_per_update"] / t4["bytes_per_update"]
        t4["rmse_change_%"] = 100 * (t4["rmse_mean"] / t4.loc["none", "rmse_mean"] - 1)
        t4["met_10x_and_2%"] = (t4["ratio_x"] >= 10) & (t4["rmse_change_%"] <= 2)
        emit("T4 compression sweep (sync FedAvg, MLP, no dropout)", t4.sort_values("ratio_x"), "T4_compression.csv")

    e3_logs = load_group("E3_staleness")
    if e3_logs and e1_logs:
        ref = final_rows([l for l in e1_logs if l["method"].iloc[0] == "proposed" and l["model"].iloc[0] == "mlp"
                          and l["dropout"].iloc[0] == 0.0]).set_index("seed")["rmse"]
        rows = []
        for l in e3_logs:
            s = int(l["seed"].iloc[0])
            rows.append({"weighting": l["weighting"].iloc[0], "seed": s, "max_staleness": l["max_staleness"].max(),
                         "mean_staleness": l["mean_staleness"].mean(), "completed": l["version"].iloc[-1],
                         "train_rmse_start": l["train_rmse"].iloc[0], "train_rmse_end": l["train_rmse"].iloc[-1],
                         "rmse": l["rmse"].iloc[-1], "rmse_change_%": 100 * (l["rmse"].iloc[-1] / ref[s] - 1)})
        st = pd.DataFrame(rows)
        versions = yaml.safe_load(open(ROOT / "configs" / "fl.yaml"))["async"]["versions"]
        st["no_divergence"] = (st["completed"] == versions) & (st["train_rmse_end"] < st["train_rmse_start"])
        t5 = st.groupby("weighting").agg(max_staleness=("max_staleness", "max"),
                                         mean_staleness=("mean_staleness", "mean"),
                                         runs=("seed", "count"), runs_no_divergence=("no_divergence", "sum"),
                                         train_rmse_start=("train_rmse_start", "mean"),
                                         train_rmse_end=("train_rmse_end", "mean"), rmse_mean=("rmse", "mean"),
                                         rmse_change_mean_pct=("rmse_change_%", "mean"),
                                         rmse_change_max_pct=("rmse_change_%", "max"))
        t5["stable_no_divergence"] = t5["runs_no_divergence"] == t5["runs"]  # the target
        t5["accuracy_<=5%"] = t5["rmse_change_mean_pct"] <= 5             # accuracy check, reported alongside
        emit("T5 staleness stress (proposed, MLP): vs same method without stragglers", t5, "T5_staleness.csv")

    e4_logs = load_group("E4_loco")
    if e4_logs:
        e4 = final_rows(e4_logs)
        per_seed = e4.groupby(["method", "seed"])["rmse"].mean()  # mean over the 6 held-out compartments
        cen_loco = central[central["fold"].str.startswith("loco") & (central["model"] == "mlp")]
        cen_val = cen_loco.groupby("seed")["rmse"].mean().mean()
        t7 = per_seed.groupby("method").agg(["mean", "std"]).rename(columns=lambda c: f"rmse_{c}")
        t7["central_loco_rmse"] = cen_val
        t7["vs_central_%"] = 100 * (t7["rmse_mean"] / cen_val - 1)
        t7["within_10%"] = t7["vs_central_%"] <= 10
        emit("T7 leave-one-compartment-out (MLP)", t7, "T7_loco.csv")

    text = "\n".join(report) or "no experiment logs found"
    (OUT / "summary.txt").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
