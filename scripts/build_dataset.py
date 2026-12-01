"""Build data_processed/samples.parquet (one row per harvest) from the raw CSVs."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import features, load, split  # noqa: E402

OUT_DIR = ROOT / "data_processed"


def main() -> None:
    assert load.RAW_DIR not in OUT_DIR.parents and OUT_DIR != load.RAW_DIR
    OUT_DIR.mkdir(exist_ok=True)
    samples = features.build_all()
    samples.to_parquet(OUT_DIR / "samples.parquet", index=False)

    train, test = split.temporal(samples)
    summary = samples.groupby(["compartment", "team"]).agg(
        harvests=("yield_AB", "size"),
        season_AB=("yield_AB", "sum"),
        slab_filled_days=("slab_filled_days", "sum"),
    )
    summary["train"] = train.groupby(["compartment", "team"]).size()
    summary["test"] = test.groupby(["compartment", "team"]).size()
    print(summary.round(2).to_string())
    print(f"\n{len(samples)} samples, {len(train)} train / {len(test)} test, "
          f"{len(features.CORE_FEATURES)} core features")


if __name__ == "__main__":
    main()
