"""Section C: pick feature set + model config on rolling validation, then run the centralized baseline.

Two models are fixed for the FL runs:
- mlp (primary): best config with one hidden layer
- linear (second row): best config with no hidden layer

Writes configs/model.yaml and results/central_*.csv. Selection (about 15 min) is
reused from results/central_selection.csv unless --reselect is given.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import central, config  # noqa: E402
from src.data import features, split  # noqa: E402

RESULTS = ROOT / "results"
INT_KEYS = ("hidden", "layers", "epochs", "batch_size")
FAMILIES = {"mlp": 1, "linear": 0}  # model name -> number of hidden layers


def model_entry(row: pd.Series) -> dict:
    feats = central.FEATURE_SETS[row["feature_set"]]
    train_cfg = {k: (int(row[k]) if k in INT_KEYS else float(row[k])) for k in central.GRID}
    return {"feature_set": str(row["feature_set"]), "features": list(feats), "train": train_cfg,
            "val_rmse": float(row["val_rmse"])}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reselect", action="store_true", help="rerun the validation grid search")
    args = ap.parse_args()
    RESULTS.mkdir(exist_ok=True)
    samples = pd.read_parquet(ROOT / "data_processed" / "samples.parquet")
    train_df, test_df = split.temporal(samples)

    sel_path = RESULTS / "central_selection.csv"
    if args.reselect or not sel_path.exists():
        central.select(train_df).to_csv(sel_path, index=False)
    ranking = pd.read_csv(sel_path)
    models = {name: model_entry(ranking[ranking["layers"] == layers].iloc[0]) for name, layers in FAMILIES.items()}
    alpha_core = central.select_ridge(train_df, features.CORE_FEATURES)
    alpha_sel = central.select_ridge(train_df, models["mlp"]["features"])
    (ROOT / "configs").mkdir(exist_ok=True)
    with open(config.MODEL_YAML, "w") as f:
        yaml.safe_dump({"primary": "mlp", "models": models, "ensemble_seeds": central.SEEDS,
                        "ridge_alpha": alpha_sel,
                        "selected_on": "rolling-origin validation: 2020-04-01..04-14 and 2020-04-15..04-30"},
                       f, sort_keys=False)

    rows = []
    folds = [("temporal", train_df, test_df)] + [(f"loco_{t}", tr, te) for t, tr, te in split.loco_folds(samples)]
    for fold, tr, te in folds:
        def add(name, pred, seed=0):
            rows.append({"fold": fold, "model": name, "seed": seed, **central.score(te, pred)})
        add("mean", central.fit_predict_mean(tr, te))
        add("persistence", central.predict_persistence(te))
        add("ridge_core", central.fit_predict_ridge(tr, te, features.CORE_FEATURES, alpha_core))
        add("ridge_sel", central.fit_predict_ridge(tr, te, models["mlp"]["features"], alpha_sel))
        for name, m in models.items():
            preds = []
            for s in central.SEEDS:
                p = central.fit_predict_mlp(tr, te, m["features"], m["train"], s)
                preds.append(p)
                add(name, p, s)
            add(f"{name}_ensemble", np.mean(preds, axis=0))
    res = pd.DataFrame(rows)
    res.to_csv(RESULTS / "central_results.csv", index=False)

    for name, m in models.items():
        print(f"{name}: {m['feature_set']} {m['train']} (val RMSE {m['val_rmse']:.4f})")
    print(f"ridge alpha: core={alpha_core}, selected={alpha_sel}")
    cols = ["rmse", "mae", "r2", "worst_client_ratio"]
    print("\nTemporal split (test harvests after 2020-04-30):")
    print(res[res["fold"] == "temporal"].groupby("model")[cols].agg(["mean", "std"]).round(3).to_string())
    loco = res[res["fold"] != "temporal"]
    print("\nLeave-one-compartment-out (mean over 6 folds, then over seeds):")
    print(loco.groupby(["model", "seed"])[cols[:3]].mean().groupby("model").agg(["mean", "std"]).round(3).to_string())


if __name__ == "__main__":
    main()
