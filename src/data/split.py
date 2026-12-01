"""Train/test splits: a shared temporal cutoff, and leave-one-compartment-out."""
import pandas as pd

CUTOFF = pd.Timestamp("2020-04-30")


def temporal(samples: pd.DataFrame, cutoff: pd.Timestamp = CUTOFF) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Harvests on or before the cutoff train; later harvests test. Same date for every client."""
    is_train = samples["harvest_date"] <= cutoff
    return samples[is_train].reset_index(drop=True), samples[~is_train].reset_index(drop=True)


def loco_folds(samples: pd.DataFrame):
    """Yield (held_out_team, train, test): train on 5 compartments, test on the 6th."""
    for team in samples["team"].unique():
        held = samples["team"] == team
        yield team, samples[~held].reset_index(drop=True), samples[held].reset_index(drop=True)
