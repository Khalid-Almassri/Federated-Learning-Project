"""Read-only loaders for the 2nd Autonomous Greenhouse Challenge dataset.

The raw files are never written to. Every known quirk is fixed in memory:
- values padded with spaces ("  NaN") are coerced to numbers
- Reference Production row 1 is dated 2019-02-14; the true date is 2020-02-14
- Reference Tair has a two-sample dip (-1.0, 0.5 C) on 2020-01-31
- IUACAAS Resources.csv has 5 empty trailing columns
- Reference TomQuality has a malformed header (file is not used)
"""
from pathlib import Path

import numpy as np
import pandas as pd

RAW_DIR = Path(__file__).resolve().parents[2] / "2nd AGC dataset"
EXCEL_ORIGIN = pd.Timestamp("1899-12-30")

# Team folder -> compartment number, from Hemming et al. 2020, Section 2.2.
COMPARTMENT = {
    "TheAutomators": 301,
    "AICU": 302,
    "Reference": 303,
    "IUACAAS": 304,
    "Digilog": 305,
    "Automatoes": 306,
}
TEAMS = list(COMPARTMENT)

TAIR_VALID = (5.0, 45.0)  # greenhouse air temperature plausible range, C
PRODUCTION_YEAR_SHIFT = pd.Timedelta(days=365)  # 2019-02-14 -> 2020-02-14


def excel_to_datetime(x: pd.Series) -> pd.Series:
    """Excel serial days -> timestamps, rounded to the 5-minute grid."""
    return (EXCEL_ORIGIN + pd.to_timedelta(x, unit="D")).dt.round("5min")


def read_csv(path: Path) -> pd.DataFrame:
    """Read one raw CSV: clean names, numeric values, 'time' column first."""
    df = pd.read_csv(path, skipinitialspace=True)
    df.columns = [c.strip().lstrip("%").strip() for c in df.columns]
    df = df.loc[:, ~(df.columns.str.startswith("Unnamed") & df.isna().all())]
    df = df.apply(pd.to_numeric, errors="coerce")
    time_col = df.columns[0]
    df = df.rename(columns={time_col: "time"})
    df["time"] = excel_to_datetime(df["time"])
    return df


def load_climate(team: str) -> pd.DataFrame:
    df = read_csv(RAW_DIR / team / "GreenhouseClimate.csv")
    lo, hi = TAIR_VALID
    bad = (df["Tair"] < lo) | (df["Tair"] > hi)
    df.loc[bad, "Tair"] = np.nan
    df["Tair"] = df["Tair"].interpolate(limit=12, limit_area="inside")
    return df


def load_grodan(team: str) -> pd.DataFrame:
    return read_csv(RAW_DIR / team / "GrodanSens.csv")


def load_weather() -> pd.DataFrame:
    return read_csv(RAW_DIR / "Weather" / "Weather.csv")


def load_production(team: str) -> pd.DataFrame:
    df = read_csv(RAW_DIR / team / "Production.csv")
    df["time"] = df["time"].dt.normalize()
    early = df["time"] < pd.Timestamp("2019-12-01")
    if early.any():
        assert team == "Reference" and early.sum() == 1, f"unexpected early date in {team}"
        df.loc[early, "time"] += PRODUCTION_YEAR_SHIFT
    df = df.sort_values("time").reset_index(drop=True)
    assert df["time"].is_unique, f"duplicate harvest dates in {team}"
    return df
