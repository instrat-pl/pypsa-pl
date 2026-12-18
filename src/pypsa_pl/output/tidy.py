from collections.abc import Sequence

import pandas as pd
import pypsa

from pypsa_pl.output.consts import RESULT_COLUMN_NAME

RESERVED_COLUMNS = ("year", "snapshot", "scenario", RESULT_COLUMN_NAME)


def tidy(
    obj: pd.Series | pd.DataFrame,
    *,
    scenario: str,
    year: int | None = None,
    dims: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Normalise a raw `network.statistics.*` result into the canonical tidy frame.

    Args:
        obj: return value of a `network.statistics.*` call.
        scenario: scenario identifier to tag every row with. This is what
            lets a single-scenario run and a multi-scenario comparison share
            the same downstream code: it becomes the default x-axis /
            grouping variable everywhere else in `pypsa_pl.output`.
        year: required when `obj` carries no period information itself (a
            network without multiple investment periods has no year stored
            anywhere in `statistics` output) - typically `network.meta["year"]`.
            Ignored (must be left as None) when `obj` already has a "period"
            dimension, since that dimension supplies the year instead.
        dims: expected group-by dimension names, e.g. `["carrier"]` or
            `["sector", "carrier"]`. Only used to shape an EMPTY result:
            whenever a filter (`bus_carrier=`, `carrier=`, ...) matches zero
            rows, `network.statistics.*` returns a generically-shaped empty
            result (`index=["component", "name"]`) *regardless* of the
            `groupby` it was called with. Silently trusting that shape - e.g.
            by `pd.concat`-ing it with a same-quantity result from another
            call - loses the real dimension names and can even upcast the
            value column to `object` dtype. Pass `dims` whenever `obj` might
            plausibly be empty (i.e. essentially always for a real network)
            and especially before combining several statistics results.

    Returns:
        Long-format DataFrame with columns `[<group dims...>, "year",
        "snapshot", "scenario", "value"]`, one row per combination.
    """
    if dims is not None and len(obj) == 0:
        df = pd.DataFrame({d: pd.Series(dtype=object) for d in dims})
        df["year"] = pd.Series(dtype="Int64")
        df[RESULT_COLUMN_NAME] = pd.Series(dtype=float)
    elif isinstance(obj, pd.Series):
        df = _tidy_no_time_dim(obj, year=year)
    elif isinstance(obj, pd.DataFrame):
        names = list(obj.columns.names)
        if names == ["period"]:
            df = _tidy_annual_multi_period(obj)
        elif names == ["snapshot"]:
            df = _tidy_hourly_single_period(obj, year=year)
        elif names == ["period", "timestep"]:
            df = _tidy_hourly_multi_period(obj)
        else:
            raise ValueError(
                f"Unrecognized statistics output: columns.names={names}. "
                "Expected ['period'], ['snapshot'], or ['period', 'timestep']."
            )
    else:
        raise TypeError(f"Expected pd.Series or pd.DataFrame, got {type(obj)}")

    if "component" in df.columns:
        df = df.drop(columns="component")

    df["scenario"] = scenario

    dims = [c for c in df.columns if c not in RESERVED_COLUMNS]
    tail = ["year", *(["snapshot"] if "snapshot" in df.columns else []), "scenario"]
    return df[[*dims, *tail, RESULT_COLUMN_NAME]]


def _require_year(year: int | None) -> int:
    if year is None:
        raise ValueError(
            "year is required: this statistics result has no 'period' dimension "
            "to derive it from (e.g. the network has a single investment period, "
            "or use_multi_investment_periods=False). Pass network.meta['year']."
        )
    return year


def _tidy_no_time_dim(obj: pd.Series, *, year: int | None) -> pd.DataFrame:
    year = _require_year(year)
    df = obj.rename(RESULT_COLUMN_NAME).reset_index()
    df["year"] = year
    return df


def _tidy_annual_multi_period(obj: pd.DataFrame) -> pd.DataFrame:
    df = obj.stack().rename(RESULT_COLUMN_NAME).reset_index()
    return df.rename(columns={"period": "year"})


def _tidy_hourly_single_period(obj: pd.DataFrame, *, year: int | None) -> pd.DataFrame:
    year = _require_year(year)
    df = obj.stack().rename(RESULT_COLUMN_NAME).reset_index()
    df["year"] = year
    return df


def _tidy_hourly_multi_period(obj: pd.DataFrame) -> pd.DataFrame:
    df = (
        obj.stack(level=["period", "timestep"]).rename(RESULT_COLUMN_NAME).reset_index()
    )
    return df.rename(columns={"period": "year", "timestep": "snapshot"})


def network_year(network: pypsa.Network) -> int:
    """`network.meta["year"]`, i.e. the year to tag a single-period network's
    results with. Only meaningful (and only needed) when `network` does not
    already carry a "period" dimension in its statistics output.
    """
    return network.meta["year"]
