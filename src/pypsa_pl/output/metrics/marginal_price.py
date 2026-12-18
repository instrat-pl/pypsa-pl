from typing import Literal

import pandas as pd
import pypsa

from pypsa_pl.output.consts import RESULT_COLUMN_NAME
from pypsa_pl.output.containers import PriceUnit, Resolution
from pypsa_pl.output.metrics.utils import select_one_week
from pypsa_pl.output.result import Result
from pypsa_pl.output.tidy import network_year, tidy


def marginal_price(
    network: pypsa.Network,
    bus_carrier: str,
    resolution: Resolution = Resolution.ANNUAL,
    weighting: Literal["load", "time"] = "load",
    scenario: str | None = None,
) -> Result:
    """Marginal price (shadow price of the energy balance) of buses with the selected
    bus carrier, per location.

    Requires at most one bus per location for the given bus carrier (true e.g. for
    "electricity LV"), so that each location has a single price.

    Args:
        network: optimized pypsa.Network.
        bus_carrier: selected bus carrier, e.g. "electricity LV".
        resolution: ANNUAL (one average value per location and year) or HOURLY (one
            value per location and snapshot).
        weighting: for resolution=ANNUAL only. "load" weights hourly prices by
            the energy withdrawn from the bus (i.e. the average price paid by
            consumers), "time" by snapshot weightings only (plain time average).
        scenario: scenario label for the result. Defaults to
            `str(network.meta["year"])`.

    Raises:
        ValueError: if a location has more than one bus with the given bus carrier.

    Returns:
        Result with one row per (location, year, scenario) [ANNUAL] or
        (location, year, snapshot, scenario) [HOURLY], in PLN / MWh.
    """
    scenario = scenario if scenario is not None else str(network_year(network))

    buses = network.c.buses.static
    buses = buses.loc[buses["carrier"] == bus_carrier, "location"]

    # Bus carrier absent from the network (e.g. "electricity EHV" in a buildings-only
    # run): return an empty result, as PyPSA's load weighting raises on it
    if buses.empty:
        columns = ["location", "year", "scenario", RESULT_COLUMN_NAME]
        if resolution == Resolution.HOURLY:
            columns.insert(-2, "snapshot")
        return Result(
            df=pd.DataFrame(columns=columns),
            label="Marginal price",
            unit=PriceUnit.PLN_PER_MWH.value,
        )

    if duplicated := sorted(set(buses[buses.duplicated()])):
        raise ValueError(
            f"More than one '{bus_carrier}' bus in location(s) {duplicated}, so "
            "the price per location is ambiguous."
        )

    # Note: with groupby_time=True, PyPSA averages over all snapshots at once, i.e.
    # across investment periods. That's fine as PyPSA-PL networks have a single
    # period, which is also why the year is taken from network.meta.
    raw = network.statistics.prices(
        bus_carrier=bus_carrier,
        weighting=weighting,
        groupby_time=resolution == Resolution.ANNUAL,
        drop_zero=False,
    )
    df = tidy(raw, scenario=scenario, year=network_year(network), dims=["name"])
    df.insert(0, "location", df.pop("name").map(buses))

    return Result(df=df, label="Marginal price", unit=PriceUnit.PLN_PER_MWH.value)


def one_week_hourly_marginal_price(
    network: pypsa.Network,
    bus_carrier: str,
    start_date: pd.Timestamp | None = None,
    scenario: str | None = None,
) -> Result:
    """Hourly marginal price of the selected bus carrier for one week, the same week
    as in `one_week_hourly_energy_balance` by default.

    Args:
        network: optimized pypsa.Network.
        bus_carrier: selected bus carrier, e.g. "electricity LV".
        start_date: start date of the week. Defaults to None, which results in
            "{network_year(network)}-05-14".
        scenario: scenario label for the result. Defaults to
            `str(network.meta["year"])`.

    Raises:
        ValueError: if the start or end date is not present in the snapshots.

    Returns:
        Result with one row per (location, year, snapshot, scenario), in PLN / MWh.
    """
    result = marginal_price(
        network,
        bus_carrier=bus_carrier,
        resolution=Resolution.HOURLY,
        scenario=scenario,
    )
    if result.df.empty:
        return Result(
            df=result.df, label="One week hourly marginal price", unit=result.unit
        )
    output_df = select_one_week(result.df, network_year(network), start_date)

    return Result(
        df=output_df, label="One week hourly marginal price", unit=result.unit
    )
