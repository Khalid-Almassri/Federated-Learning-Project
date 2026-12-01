import numpy as np
import pandas as pd
import pytest

from src.data import features, fedstats, load, split

ALL = features.CORE_FEATURES + features.OPTIONAL_FEATURES + features.LAG_FEATURES


def _raw_snapshot():
    return {p: (p.stat().st_size, p.stat().st_mtime_ns) for p in load.RAW_DIR.rglob("*") if p.is_file()}


@pytest.fixture(scope="module")
def built():
    before = _raw_snapshot()
    samples = features.build_all()
    return samples, before


def test_raw_files_untouched(built):
    _, before = built
    assert _raw_snapshot() == before


def test_harvest_counts(built):
    samples, _ = built
    counts = samples.groupby("team").size()
    assert counts["AICU"] == 24 and counts["Reference"] == 24
    assert len(samples) == 140


def test_season_totals_match_published(built):
    """Class A totals 12.9-14.4 kg/m2 (Hemming et al.); A+B 13.5-14.9 (report Table 3)."""
    samples, _ = built
    totals = samples.groupby("team")["yield_AB"].sum()
    assert totals.between(13.45, 14.95).all(), totals
    for team in load.TEAMS:
        a = load.load_production(team)["ProdA"].sum()
        assert 12.85 <= a <= 14.45, (team, a)


def test_reference_date_fixed():
    prod = load.load_production("Reference")
    assert prod["time"].iloc[0] == pd.Timestamp("2020-02-14")
    assert (prod["time"].dt.year == 2020).all()


def test_tair_outlier_removed():
    clim = load.load_climate("Reference")
    assert clim["Tair"].min() >= load.TAIR_VALID[0]


def test_iuacaas_empty_columns_dropped():
    df = load.read_csv(load.RAW_DIR / "IUACAAS" / "Resources.csv")
    assert not any(c.startswith("Unnamed") for c in df.columns)


def test_no_missing_features(built):
    samples, _ = built
    assert not samples[ALL + [features.TARGET]].isna().any().any()


def test_windows_end_before_harvest(built):
    samples, _ = built
    assert (samples["interval_start"] < samples["harvest_date"]).all()
    assert (samples["interval_days"].between(3, 7)).all()


def test_features_ignore_harvest_day_and_after():
    """Changing sensor data on or after a harvest date must not change that sample."""
    daily = features.daily_table("AICU")
    base = features.harvest_samples("AICU", daily)
    i = 10
    t = base.loc[i, "harvest_date"]
    poked = daily.copy()
    cols = [c for c in poked.columns if c != "slab_filled"]
    poked.loc[poked.index >= t, cols] += 1000.0
    after = features.harvest_samples("AICU", poked)
    pd.testing.assert_series_equal(base.loc[i, ALL], after.loc[i, ALL], check_names=False)


def test_lag_features_use_only_earlier_harvests_of_same_compartment(built):
    samples, _ = built
    for team, g in samples.groupby("team"):
        g = g.sort_values("harvest_date").reset_index(drop=True)
        y = g[features.TARGET]
        assert g.loc[0, "y_prev1"] == 0 and g.loc[0, "y_prev3"] == 0
        np.testing.assert_allclose(g["y_prev1"].iloc[1:], y.iloc[:-1])
        for i in range(1, len(g)):
            assert g.loc[i, "y_prev3"] == pytest.approx(y.iloc[max(0, i - 3):i].mean())


def test_only_last_harvest_uses_filled_slab(built):
    samples, _ = built
    late = samples["harvest_date"] > pd.Timestamp("2020-05-26")
    assert (samples.loc[late, "slab_filled_days"] > 0).all()


def test_temporal_split_same_cutoff(built):
    samples, _ = built
    train, test = split.temporal(samples)
    assert train["harvest_date"].max() <= split.CUTOFF < test["harvest_date"].min()
    assert len(train) + len(test) == len(samples)


def test_loco_folds(built):
    samples, _ = built
    folds = list(split.loco_folds(samples))
    assert len(folds) == 6
    for team, tr, te in folds:
        assert set(te["team"]) == {team} and team not in set(tr["team"])


def test_federated_stats_equal_pooled(built):
    samples, _ = built
    train, _ = split.temporal(samples)
    stats = [fedstats.client_stats(g[ALL].to_numpy()) for _, g in train.groupby("team")]
    mean, std = fedstats.aggregate(stats)
    pooled = train[ALL].to_numpy()
    np.testing.assert_allclose(mean, pooled.mean(axis=0), rtol=1e-10)
    np.testing.assert_allclose(std, pooled.std(axis=0), rtol=1e-8)
    assert fedstats.payload_bytes(stats[0]) == 8 * (1 + 2 * len(ALL))
