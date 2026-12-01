"""Daily features and one labelled sample per harvest.

Each sample covers the days [previous harvest, harvest), so it only uses
sensor data recorded before its harvest date. The target is the A+B yield
of that harvest in kg/m2 (report Table 3).
"""
import numpy as np
import pandas as pd

from . import load

STEP_S = 300  # 5-minute logging interval, seconds
SEASON_START = pd.Timestamp("2019-12-16")  # first logged day in every file
FRUIT_WINDOW = (50, 40)  # days before harvest; ~45-48 d truss development time
SLAB_TAIL_DAYS = 7  # slab data stops 2020-05-26: fill with mean of last 7 days

CORE_FEATURES = [
    "interval_days",
    "Tair_mean",
    "CO2air",
    "HumDef",
    "PAR_sum",
    "fw_PAR",
    "fw_Tair",
    "WC_slab",
    "EC_slab",
    "Iglob_sum",
    "days_since_start",
]
OPTIONAL_FEATURES = ["lamp_share", "Tsum"]
# Yields of earlier harvests in the same compartment: weighed before the harvest
# being predicted, so known at prediction time (one-step-ahead). 0 before the first harvest.
LAG_FEATURES = ["y_prev1", "y_prev3"]
TARGET = "yield_AB"


def _fill_daily(s: pd.Series, tail_days: int = 0) -> tuple[pd.Series, pd.Series]:
    """Interpolate interior gaps; fill the tail with the mean of the last valid days."""
    filled = s.isna()
    out = s.interpolate(limit_area="inside")
    last = s.last_valid_index()
    if tail_days and last is not None:
        out[out.index > last] = s.loc[:last].dropna().iloc[-tail_days:].mean()
    out = out.bfill()
    return out, filled


def daily_table(team: str, weather: pd.DataFrame | None = None) -> pd.DataFrame:
    """One row per day with the variables the harvest features are built from."""
    clim = load.load_climate(team).set_index("time")
    grod = load.load_grodan(team).set_index("time")
    if weather is None:
        weather = load.load_weather()
    wthr = weather.set_index("time")

    to_mol = STEP_S / 1e6  # umol/m2/s summed over 5-min steps -> mol/m2
    to_mj = STEP_S / 1e6  # W/m2 summed over 5-min steps -> MJ/m2
    d = pd.DataFrame({
        "Tair_mean": clim["Tair"].resample("D").mean(),
        "CO2air": clim["CO2air"].resample("D").mean(),
        "HumDef": clim["HumDef"].resample("D").mean(),
        "PAR_sum": clim["Tot_PAR"].resample("D").sum(min_count=1) * to_mol,
        "PAR_lamps": clim["Tot_PAR_Lamps"].resample("D").sum(min_count=1) * to_mol,
        "Iglob_sum": wthr["Iglob"].resample("D").sum(min_count=1) * to_mj,
    })
    for c in d.columns:
        d[c], _ = _fill_daily(d[c])

    slab = pd.DataFrame({
        "WC_slab": grod[["WC_slab1", "WC_slab2"]].mean(axis=1).resample("D").mean(),
        "EC_slab": grod[["EC_slab1", "EC_slab2"]].mean(axis=1).resample("D").mean(),
    })
    slab = slab.reindex(d.index)
    filled = pd.Series(False, index=d.index)
    for c in slab.columns:
        d[c], f = _fill_daily(slab[c], tail_days=SLAB_TAIL_DAYS)
        filled |= f
    d["slab_filled"] = filled
    return d


def harvest_samples(team: str, daily: pd.DataFrame | None = None) -> pd.DataFrame:
    """One row per harvest: features over [prev harvest, harvest) and the A+B target."""
    if daily is None:
        daily = daily_table(team)
    prod = load.load_production(team)
    dates = list(prod["time"])
    gaps = np.diff(dates) / pd.Timedelta(days=1)
    first_gap = pd.Timedelta(days=int(np.median(gaps)))

    fw_start, fw_end = FRUIT_WINDOW
    rows = []
    for i, t in enumerate(dates):
        start = dates[i - 1] if i else t - first_gap
        win = daily.loc[start: t - pd.Timedelta(days=1)]
        fw = daily.loc[t - pd.Timedelta(days=fw_start): t - pd.Timedelta(days=fw_end)]
        season = daily.loc[SEASON_START: t - pd.Timedelta(days=1)]
        rows.append({
            "team": team,
            "compartment": load.COMPARTMENT[team],
            "harvest_date": t,
            "interval_start": start,
            "interval_days": (t - start).days,
            "Tair_mean": win["Tair_mean"].mean(),
            "CO2air": win["CO2air"].mean(),
            "HumDef": win["HumDef"].mean(),
            "PAR_sum": win["PAR_sum"].mean(),
            "fw_PAR": fw["PAR_sum"].mean(),
            "fw_Tair": fw["Tair_mean"].mean(),
            "WC_slab": win["WC_slab"].mean(),
            "EC_slab": win["EC_slab"].mean(),
            "Iglob_sum": win["Iglob_sum"].mean(),
            "days_since_start": (t - SEASON_START).days,
            "lamp_share": win["PAR_lamps"].sum() / win["PAR_sum"].sum(),
            "Tsum": season["Tair_mean"].sum(),
            "slab_filled_days": int(win["slab_filled"].sum()),
            TARGET: prod.loc[i, "ProdA"] + prod.loc[i, "ProdB"],
        })
    out = pd.DataFrame(rows)
    past = out[TARGET].shift(1)
    out["y_prev1"] = past.fillna(0.0)
    out["y_prev3"] = past.rolling(3, min_periods=1).mean().fillna(0.0)
    return out


def build_all() -> pd.DataFrame:
    weather = load.load_weather()
    parts = [harvest_samples(t, daily_table(t, weather)) for t in load.TEAMS]
    return pd.concat(parts, ignore_index=True)
