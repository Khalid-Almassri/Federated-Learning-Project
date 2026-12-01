"""Section K: report figures from results/experiments/ (PNG, light theme, print-ready).

F1 convergence     train and test RMSE vs simulated time (MLP, no dropout), mean of 5 seeds
F2 speedup         time-to-target speedup over sync FedAvg by dropout, per seed
F3 dropout         final test RMSE by dropout for the three methods
F4 compression     RMSE change vs upload compression, with and without error feedback
F5 staleness       test RMSE on fast vs slowed compartments under the straggler stress test
F6 loco            per held-out compartment RMSE: centralized vs sync FedAvg vs proposed

Colors follow the method everywhere (reference palette slots 1-3, validated all-pairs in
light mode per its documentation): sync FedAvg blue, async FedBuff orange, proposed aqua.
Identity is never color alone: every chart has a legend and direct labels.
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import load  # noqa: E402
from src.fl import targets  # noqa: E402

EXP = ROOT / "results" / "experiments"
OUT = ROOT / "results" / "figures"

SURFACE, INK, INK2, GRID, NEUTRAL = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e2dc", "#9a9890"
COLORS = {"sync_fedavg": "#2a78d6", "async_fedbuff": "#eb6834", "proposed": "#1baf7a"}
LABELS = {"sync_fedavg": "Sync FedAvg", "async_fedbuff": "Async FedBuff", "proposed": "Proposed"}
METHODS = list(COLORS)

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "font.size": 10,
    "axes.titlesize": 11, "axes.titleweight": "bold", "legend.frameon": False, "lines.linewidth": 2,
})


def logs(group: str) -> list[pd.DataFrame]:
    return [pd.read_csv(p) for p in sorted((EXP / group).glob("*.csv"))]


def pick(ls, **kw) -> list[pd.DataFrame]:
    return [l for l in ls if all(l[k].iloc[0] == v for k, v in kw.items())]


def on_grid(log: pd.DataFrame, col: str, t: np.ndarray) -> np.ndarray:
    """Value of col at each time t: the latest logged version at or before t (step function).
    NaN before the first and after the last logged version (a finished run is not extended)."""
    times = log["sim_time_s"].to_numpy()
    idx = np.searchsorted(times, t, side="right") - 1
    vals = log[col].to_numpy()[np.clip(idx, 0, None)]
    return np.where((idx >= 0) & (t <= times[-1]), vals, np.nan)


def end_labels(ax, items: list[tuple[float, float, str]], min_gap: float, dx: float = 6) -> None:
    """Direct labels at line ends, nudged apart vertically so they never overlap."""
    items = sorted(items, key=lambda it: it[1])
    ys = [it[1] for it in items]
    for i in range(1, len(ys)):
        ys[i] = max(ys[i], ys[i - 1] + min_gap)
    for (x, _, text), y in zip(items, ys):
        ax.annotate(text, (x, y), xytext=(dx, 0), textcoords="offset points", color=INK2, fontsize=8,
                    va="center")


def save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_convergence(e1) -> None:
    t = np.linspace(0, 1200, 400)
    tcfg = yaml.safe_load(open(ROOT / "configs" / "fl.yaml"))["target"]
    refs = pick(e1, method="sync_fedavg", model="mlp", dropout=0.0)
    thr = np.mean([targets.threshold(r, tcfg["fraction"], tuple(tcfg["plateau_versions"]), tcfg["metric"])
                   for r in refs])
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8), sharex=True)
    for ax, col, title in [(axes[0], "train_rmse", "Training RMSE (time-to-target measure)"),
                           (axes[1], "rmse", "Test RMSE (May harvests)")]:
        ends = []
        for m in METHODS:
            curves = np.array([on_grid(l, col, t) for l in pick(e1, method=m, model="mlp", dropout=0.0)])
            all_running = ~np.isnan(curves).any(axis=0)  # plot only while every seed is still running
            mean = np.where(all_running, curves.mean(axis=0), np.nan)
            ax.fill_between(t, np.where(all_running, curves.min(axis=0), np.nan),
                            np.where(all_running, curves.max(axis=0), np.nan), color=COLORS[m], alpha=0.12,
                            linewidth=0)
            ax.plot(t, mean, color=COLORS[m], label=LABELS[m])
            last = np.where(all_running)[0][-1]
            ends.append((t[last], mean[last], LABELS[m]))
        lo, hi = ax.get_ylim()
        end_labels(ax, ends, min_gap=0.045 * (hi - lo))
        if col == "train_rmse":
            ax.axhline(thr, color=INK2, linestyle="--", linewidth=1)
            ax.annotate("target (mean of seeds)", (1190, thr), xytext=(0, 4), textcoords="offset points",
                        ha="right", fontsize=8, color=INK2)
        ax.set_title(title, loc="left")
        ax.set_xlabel("Simulated time (s)")
        ax.set_ylabel("RMSE (kg/m², per harvest)")
    axes[0].legend(loc="upper right")
    fig.suptitle("Convergence, MLP, no dropout (line = mean of 5 seeds, band = min–max; drawn while all "
                 "seeds run)", x=0.01, ha="left", fontsize=10, color=INK2)
    fig.tight_layout()
    save(fig, "F1_convergence")


def fig_speedup() -> None:
    tt = pd.read_csv(ROOT / "results" / "summary" / "T2_speed_per_seed.csv")
    tt = tt[(tt["model"] == "mlp") & (tt["method"] != "sync_fedavg")]
    drops = [0.0, 0.1, 0.3]
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    width = 0.32
    for j, m in enumerate(["async_fedbuff", "proposed"]):
        for i, d in enumerate(drops):
            s = tt[(tt["method"] == m) & (tt["dropout"] == d)]["speedup"]
            x = i + (j - 0.5) * width
            ax.bar(x, s.mean(), width=width - 0.04, color=COLORS[m], label=LABELS[m] if i == 0 else None)
            ax.scatter(np.full(s.notna().sum(), x), s.dropna(), color=SURFACE, edgecolor=INK, s=22, zorder=3,
                       linewidth=1)
            missed = s.isna().sum()
            ax.annotate(f"{s.mean():.1f}×" + (f"\n({missed} seed missed)" if missed else ""),
                        (x, s.max() if s.notna().any() else 0), xytext=(0, 4), textcoords="offset points",
                        ha="center", fontsize=8, color=INK2)
    ax.axhline(1.5, color=INK2, linestyle="--", linewidth=1)
    ax.annotate("1.5× target", (2.55, 1.5), xytext=(0, 4), textcoords="offset points", ha="right", fontsize=8,
                color=INK2)
    ax.set_xticks(range(3), [f"{int(d * 100)}% dropout" for d in drops])
    ax.set_ylabel("Speedup over sync FedAvg (×)")
    ax.set_title("Time-to-target speedup, MLP (bar = mean, dots = seeds)", loc="left")
    ax.set_ylim(0, None)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper right")
    save(fig, "F2_speedup")


def fig_dropout(e1) -> None:
    drops = [0.0, 0.1, 0.3]
    fig, ax = plt.subplots(figsize=(7, 4))
    ends = []
    for k, m in enumerate(METHODS):
        vals = [[l["rmse"].iloc[-1] for l in pick(e1, method=m, model="mlp", dropout=d)] for d in drops]
        x = np.array([0, 10, 30]) + (k - 1) * 0.8
        mean, std = [np.mean(v) for v in vals], [np.std(v, ddof=1) for v in vals]
        ax.errorbar(x, mean, yerr=std, color=COLORS[m], marker="o", markersize=7, capsize=3, label=LABELS[m],
                    markeredgecolor=SURFACE, markeredgewidth=1.5)
        ends.append((31.6, mean[-1], LABELS[m]))
    central = pd.read_csv(ROOT / "results" / "central_results.csv")
    c = central[(central["fold"] == "temporal") & (central["model"] == "mlp")]["rmse"].mean()
    ax.axhline(c, color=NEUTRAL, linestyle=":", linewidth=1.5)
    ax.annotate(f"centralized MLP ({c:.3f})", (12.5, c), xytext=(0, 4), textcoords="offset points", fontsize=8,
                color=INK2)
    ax.set_ylim(0.26, 0.37)
    end_labels(ax, ends, min_gap=0.006, dx=10)
    ax.set_xticks([0, 10, 30], ["0%", "10%", "30%"])
    ax.set_xlim(-2, 40)
    ax.set_xlabel("Upload dropout probability")
    ax.set_ylabel("Final test RMSE (kg/m²)")
    ax.set_title("Accuracy under dropout, MLP (mean ± std over 5 seeds)", loc="left")
    ax.legend(loc="upper left", ncol=3, bbox_to_anchor=(0, 1.0))
    save(fig, "F3_dropout")


def fig_compression(e1, e2) -> None:
    base = {int(l["seed"].iloc[0]): l["rmse"].iloc[-1] for l in pick(e1, method="sync_fedavg", model="mlp",
                                                                       dropout=0.0)}
    base_mean = np.mean(list(base.values()))
    rows = []
    for l in e2:
        sent = l["updates_applied"].iloc[-1] + l["updates_lost"].iloc[-1]
        bpu = (l["bytes_up"].iloc[-1] - l["bytes_up"].iloc[0]) / sent
        rows.append({"ef": bool(l["error_feedback"].iloc[0]), "ratio": 228 / bpu, "rmse": l["rmse"].iloc[-1],
                     "change": 100 * (l["rmse"].iloc[-1] / base[int(l["seed"].iloc[0])] - 1)})
    r = pd.DataFrame(rows).groupby(["ef", "ratio"]).agg(rmse=("rmse", "mean"), std=("change", "std")).reset_index()
    r["mean"] = 100 * (r["rmse"] / base_mean - 1)  # same definition as table T4: change of the 5-seed means
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.add_patch(plt.Rectangle((10, -25), 2, 27, color=GRID, alpha=0.6, linewidth=0, zorder=0))
    ax.annotate("target region\n(≥10×, ≤2%)", (11.9, -23), ha="right", fontsize=8, color=INK2)
    for ef, color, label, mk, dx in [(True, COLORS["sync_fedavg"], "With error feedback", "o", 0.0),
                                     (False, INK2, "Without error feedback", "s", 0.25)]:
        s = r[r["ef"] == ef].sort_values("ratio")
        ax.errorbar(s["ratio"] + dx, s["mean"], yerr=s["std"], color=color, marker=mk, markersize=7, capsize=3,
                    label=label, markeredgecolor=SURFACE, markeredgewidth=1.5)
    for _, p in r[r["ef"]].iterrows():  # label above the error bar, left of the point, clear of both series
        ax.annotate(f"{p['ratio']:.1f}×: {p['mean']:+.1f}%", (p["ratio"] - 0.1, p["mean"] + p["std"] + 1.5),
                    fontsize=8, color=INK2, ha="right", va="bottom")
    ax.axhline(0, color=INK2, linewidth=0.8)
    ax.axhline(2, color=INK2, linestyle="--", linewidth=1)
    ax.annotate("2% limit", (0.2, 2), xytext=(0, 3), textcoords="offset points", fontsize=8, color=INK2)
    ax.set_xlim(0, 12)
    ax.set_ylim(-25, 32)
    ax.set_xlabel("Upload compression (× smaller than 228 B dense update)")
    ax.set_ylabel("Test RMSE change vs uncompressed (%)")
    ax.set_title("Compression trade-off, sync FedAvg, MLP (5 seeds; bars = std of per-seed change)", loc="left")
    ax.legend(loc="upper left")
    save(fig, "F4_compression")


def fig_staleness(e1, e3) -> None:
    slow = [load.COMPARTMENT[t] for t in sorted(load.TEAMS)[:2]]
    groups = {"No stragglers": pick(e1, method="proposed", model="mlp", dropout=0.0),
              "Stragglers, weighting on": [l for l in e3 if l["weighting"].iloc[0] in (True, "True")],
              "Stragglers, weighting off": [l for l in e3 if l["weighting"].iloc[0] in (False, "False")]}
    fig, ax = plt.subplots(figsize=(7, 4))
    width = 0.34
    # neutral inks: these bars are compartment groups, not methods, so they don't borrow method colors
    for j, (part, color) in enumerate([("fast", INK2), ("slowed", NEUTRAL)]):
        for i, (name, ls) in enumerate(groups.items()):
            vals = []
            for l in ls:
                cols = [c for c in l.columns if c.startswith("rmse_c") and ((int(c[6:]) in slow) == (part == "slowed"))]
                vals.append(l[cols].iloc[-1].mean())
            x = i + (j - 0.5) * width
            ax.bar(x, np.mean(vals), width=width - 0.04, color=color,
                   label=f"{'Fast' if part == 'fast' else 'Slowed'} compartments" if i == 0 else None)
            ax.annotate(f"{np.mean(vals):.3f}", (x, np.mean(vals)), xytext=(0, 3), textcoords="offset points",
                        ha="center", fontsize=8, color=INK2)
    maxs = [max(l["max_staleness"].max() for l in ls) for ls in groups.values()]
    ax.set_xticks(range(3), [f"{n}\n(max staleness {m})" for n, m in zip(groups, maxs)], fontsize=8)
    ax.set_ylabel("Final test RMSE (kg/m²)")
    ax.set_title("Staleness stress test, proposed method, MLP (mean of 5 seeds)", loc="left")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left", ncol=2)
    ax.set_ylim(0, 0.53)
    save(fig, "F5_staleness")


def fig_loco(e4) -> None:
    central = pd.read_csv(ROOT / "results" / "central_results.csv")
    teams = sorted(load.TEAMS, key=lambda t: load.COMPARTMENT[t])
    series = {"Centralized": [central[(central["fold"] == f"loco_{t}") & (central["model"] == "mlp")]["rmse"].mean()
                              for t in teams],
              "Sync FedAvg": [np.mean([l["rmse"].iloc[-1] for l in pick(e4, method="sync_fedavg", heldout=t)])
                              for t in teams],
              "Proposed": [np.mean([l["rmse"].iloc[-1] for l in pick(e4, method="proposed", heldout=t)])
                           for t in teams]}
    colors = {"Centralized": NEUTRAL, "Sync FedAvg": COLORS["sync_fedavg"], "Proposed": COLORS["proposed"]}
    fig, ax = plt.subplots(figsize=(8, 3.8))
    width = 0.26
    for j, (name, vals) in enumerate(series.items()):
        x = np.arange(len(teams)) + (j - 1) * width
        ax.bar(x, vals, width=width - 0.03, color=colors[name], label=f"{name} (mean {np.mean(vals):.3f})")
    ax.set_xticks(range(len(teams)), [f"{load.COMPARTMENT[t]}\n{t}" for t in teams], fontsize=8)
    ax.set_ylabel("Test RMSE on held-out compartment")
    ax.set_title("Leave-one-compartment-out, MLP (mean of 5 seeds)", loc="left")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left", ncol=3, fontsize=8)
    ax.set_ylim(0, max(max(v) for v in series.values()) * 1.25)
    save(fig, "F6_loco")


def main() -> None:
    e1, e2, e3, e4 = logs("E1_main"), logs("E2_compression"), logs("E3_staleness"), logs("E4_loco")
    fig_convergence(e1)
    fig_speedup()
    fig_dropout(e1)
    fig_compression(e1, e2)
    fig_staleness(e1, e3)
    fig_loco(e4)
    print("figures written to", OUT)


if __name__ == "__main__":
    main()
