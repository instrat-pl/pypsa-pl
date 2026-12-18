"""Shared helpers for `pypsa_pl.output.metrics`.

Every function here operates on an already-tidy long frame (the output of
`pypsa_pl.output.tidy.tidy()`), not on raw PyPSA statistics output - so, unlike
their `processing/` predecessors, they behave identically regardless of
whether the network has one or several investment periods.
"""

import pandas as pd

from pypsa_pl.output.consts import RESULT_COLUMN_NAME
from pypsa_pl.output.containers import EnergyUnit, UnitPrefix

ENERGY_UNIT_FACTORS = {
    # multiply a value in MWh to get the target unit
    EnergyUnit.GWH: 1e-3,
    EnergyUnit.TWH: 1e-6,
    EnergyUnit.PJ: 3.6e-6,
}


def convert_energy_unit(
    df: pd.DataFrame, unit: EnergyUnit, value_column: str = RESULT_COLUMN_NAME
) -> pd.DataFrame:
    """Convert `value_column` from MWh to `unit` (GWh, TWh, or PJ)."""
    df = df.copy()
    df[value_column] = df[value_column] * ENERGY_UNIT_FACTORS[unit]
    return df


def convert_unit_prefix(
    df: pd.DataFrame,
    input_prefix: UnitPrefix,
    output_prefix: UnitPrefix,
    value_column: str = RESULT_COLUMN_NAME,
) -> pd.DataFrame:
    """Convert `value_column` from `input_prefix` to `output_prefix`, e.g.
    MW (NONE) to GW (GIGA)."""
    df = df.copy()
    df[value_column] = df[value_column] * (input_prefix.value / output_prefix.value)
    return df


def aggregate_duplicates(
    df: pd.DataFrame, value_column: str = RESULT_COLUMN_NAME
) -> pd.DataFrame:
    """Sum rows that share every non-value column.

    Needed whenever a metric combines several PyPSA component types (e.g.
    Generators and Links both contributing to the "wind" carrier): after
    `tidy()`, those show up as separate rows that must be summed before the
    result can be treated as one row per (scenario, year, ...).
    """
    group_cols = [c for c in df.columns if c != value_column]
    return df.groupby(group_cols, as_index=False, dropna=False)[value_column].sum()


def select_one_week(
    df: pd.DataFrame, year: int, start_date: pd.Timestamp | None = None
) -> pd.DataFrame:
    """Select one week (7 x 24 hours) of an hourly tidy frame.

    Args:
        df: tidy frame with a "snapshot" column.
        year: year used for the default start date.
        start_date: start date of the week. Defaults to None, which results in
            "{year}-05-14".

    Raises:
        ValueError: if the start or end date is not present in the snapshots.

    Returns:
        rows of `df` with snapshots within the selected week.
    """
    if start_date is None:
        start_date = pd.Timestamp(f"{year}-05-14")
    if start_date not in df["snapshot"].values:
        raise ValueError(f"Start date {start_date} is not present in the hourly data!")
    # -1 hour to stop at hour 23:00 of 7th day and exclude hour 00:00 hour of the 8th
    end_date = start_date + pd.DateOffset(days=7, hours=-1)
    if end_date not in df["snapshot"].values:
        raise ValueError(f"End date {end_date} is not present in the hourly data!")
    return df[df["snapshot"].between(start_date, end_date)]
