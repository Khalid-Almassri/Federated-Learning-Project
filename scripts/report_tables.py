"""Section K: report-ready Markdown tables (results/summary/report_tables.md) from the T*.csv summaries.

Run scripts/summarize.py first. Values are means over 5 seeds; MLP is the main model.
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
S = ROOT / "results" / "summary"
NAMES = {"sync_fedavg": "Sync FedAvg", "async_fedbuff": "Async FedBuff", "proposed": "Proposed"}


def md(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


def yes(b: bool) -> str:
    return "met" if b else "**missed**"


def main() -> None:
    t1 = pd.read_csv(S / "T1_accuracy.csv")
    t2 = pd.read_csv(S / "T2_speed.csv")
    t3 = pd.read_csv(S / "T3_dropout.csv")
    t4 = pd.read_csv(S / "T4_compression.csv")
    t5 = pd.read_csv(S / "T5_staleness.csv")
    t6 = pd.read_csv(S / "T6_fairness_traffic.csv")
    t7 = pd.read_csv(S / "T7_loco.csv")
    out = ["# Results tables (MLP main model, mean of 5 seeds)\n"]

    mlp1 = t1[t1["model"] == "mlp"]
    out.append("## Table A. Accuracy vs centralized (target: within 10%)\n")
    out.append(md(pd.DataFrame({
        "Method": mlp1["method"].map(NAMES), "Dropout": (mlp1["dropout"] * 100).astype(int).astype(str) + "%",
        "Test RMSE": [f"{m:.3f} ± {s:.3f}" for m, s in zip(mlp1["rmse_mean"], mlp1["rmse_std"])],
        "vs centralized (0.336)": [f"{v:+.1f}%" for v in mlp1["vs_central_%"]],
        "Target": [yes(b) for b in mlp1["within_10%"]]})))

    mlp2 = t2[(t2["model"] == "mlp") & (t2["method"] != "sync_fedavg")]
    out.append("\n\n## Table B. Time-to-target speedup over sync FedAvg (target: at least 1.5x)\n")
    out.append(md(pd.DataFrame({
        "Method": mlp2["method"].map(NAMES), "Dropout": (mlp2["dropout"] * 100).astype(int).astype(str) + "%",
        "Reached target": [f"{r}/{n}" for r, n in zip(mlp2["reached"], mlp2["runs"])],
        "Speedup mean": [f"{v:.1f}x" for v in mlp2["speedup_mean"]],
        "Speedup lowest seed": [f"{v:.2f}x" for v in mlp2["speedup_min"]],
        "Target (every seed)": [yes(b) for b in mlp2["met_1.5x_every_seed"]]})))

    mlp3 = t3[t3["model"] == "mlp"]
    out.append("\n\n## Table C. RMSE change at 30% dropout vs 0% (target: at most 5%)\n")
    out.append(md(pd.DataFrame({
        "Method": mlp3["method"].map(NAMES),
        "Mean change": [f"{v:+.1f}%" for v in mlp3["rmse_change_%_drop0.3_mean"]],
        "Worst seed": [f"{v:+.1f}%" for v in mlp3["rmse_change_%_drop0.3_max"]],
        "Target (mean)": [yes(b) for b in mlp3["met_<=5%_at_0.3"]]})))

    out.append("\n\n## Table D. Compression sweep, sync FedAvg (target: at least 10x with at most 2% RMSE increase)\n")
    out.append(md(pd.DataFrame({
        "Setting": t4["setting"].replace({"none": "uncompressed", "top1.0": "8-bit only"}),
        "Bytes per update": t4["bytes_per_update"].round(0).astype(int),
        "Compression": [f"{v:.1f}x" for v in t4["ratio_x"]],
        "Test RMSE": [f"{m:.3f} ± {s:.3f}" for m, s in zip(t4["rmse_mean"], t4["rmse_std"])],
        "RMSE change": [f"{v:+.1f}%" for v in t4["rmse_change_%"]],
        "Target": [yes(b) for b in t4["met_10x_and_2%"]]})))

    out.append("\n\n## Table E. Staleness stress test, proposed (target: stable training with staleness up to 10)\n")
    out.append("Stable = every run completes all versions and ends with training RMSE below its initial value. "
               "The test-RMSE change is reported alongside as an accuracy check.\n")
    out.append(md(pd.DataFrame({
        "Staleness weighting": t5["weighting"].map({True: "on", False: "off"}),
        "Max staleness": t5["max_staleness"],
        "Runs without divergence": [f"{a}/{b}" for a, b in zip(t5["runs_no_divergence"], t5["runs"])],
        "Training RMSE start -> end": [f"{a:.3f} -> {b:.3f}" for a, b in zip(t5["train_rmse_start"],
                                                                            t5["train_rmse_end"])],
        "Target (stable)": [yes(b) for b in t5["stable_no_divergence"]],
        "Test RMSE": t5["rmse_mean"].round(3),
        "Test RMSE vs no stragglers": [f"{v:+.1f}%" for v in t5["rmse_change_mean_pct"]],
        "Accuracy check (<= 5%)": [yes(b) for b in t5["accuracy_<=5%"]]})))

    mlp6 = t6[(t6["model"] == "mlp") & (t6["dropout"] == 0.0)]
    out.append("\n\n## Table F. Fairness and traffic, no dropout (target: worst client at most 1.5x mean)\n")
    out.append(md(pd.DataFrame({
        "Method": mlp6["method"].map(NAMES),
        "Worst/mean client RMSE": mlp6["worst_client_ratio"].round(2),
        "Upload (kB)": (mlp6["upload_bytes"] / 1000).round(1), "Total traffic (kB)": (mlp6["total_bytes"] / 1000).round(1),
        "Target": [yes(b) for b in mlp6["fair_<=1.5"]]})))

    out.append("\n\n## Table G. Leave-one-compartment-out (target: within 10% of centralized)\n")
    out.append(md(pd.DataFrame({
        "Method": t7["method"].map(NAMES),
        "RMSE (mean of 6 folds)": [f"{m:.3f} ± {s:.3f}" for m, s in zip(t7["rmse_mean"], t7["rmse_std"])],
        "Centralized": t7["central_loco_rmse"].round(3),
        "vs centralized": [f"{v:+.1f}%" for v in t7["vs_central_%"]],
        "Target": [yes(b) for b in t7["within_10%"]]})))

    (S / "report_tables.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    print((S / "report_tables.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
