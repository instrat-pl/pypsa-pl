import pandas as pd
import pypsa

from pypsa_pl.output.containers import CapacityType, NetworkState, UnitPrefix
from pypsa_pl.output.metrics.utils import (
    aggregate_duplicates,
    convert_unit_prefix,
)
from pypsa_pl.output.result import Result, difference
from pypsa_pl.output.tidy import network_year, tidy


def _select_sign(raw: pd.Series, sign: int) -> pd.Series:
    """`raw.loc[sign]` (dropping the "sign" level), tolerant of `raw` being
    PyPSA's degenerate empty-result shape (`index=["component", "name"]`,
    with no "sign" level at all) when a filter matches zero components -
    see tidy()'s `dims` docstring for the general issue."""
    return raw if raw.empty else raw.loc[sign]


def installed_capacity(
    network: pypsa.Network,
    carriers: str | list[str] | None = None,
    bus_carriers: str | list[str] | None = None,
    kind: CapacityType = CapacityType.GENERATION,
    state: NetworkState = NetworkState.FINAL,
    scenario: str | None = None,
) -> Result:
    """Installed capacity [GW] of generating (`kind=GENERATION`) or
    consuming (`kind=CONSUMPTION`) units, before (`state=INITIAL`) or after
    (`state=FINAL`) network optimization.

    Args:
        network: optimized pypsa.Network.
        bus_carriers: bus carrier(s) to filter units by, e.g.
            `ELECTRICITY_BUS_CARRIERS` from `output/consts.py`.
        kind: GENERATION (output capacity, e.g. a power plant) or
            CONSUMPTION (input capacity, e.g. an electrolyser).
        state: FINAL (optimized) or INITIAL (pre-optimization) capacity.
        scenario: scenario label for the result. Defaults to
            `str(network.meta["year"])`.

    Returns:
        Result with one row per (carrier, year, scenario).
    """
    if not network.meta["reverse_links"]:
        raise ValueError("reverse_links must be True")

    scenario = scenario if scenario is not None else str(network_year(network))
    is_generator = kind == CapacityType.GENERATION

    stats = (
        network.statistics.installed_capacity
        if state == NetworkState.INITIAL
        else network.statistics.optimal_capacity
    )

    year = network_year(network)

    # Generators
    df_gen = stats(
        components="Generator",
        carrier=carriers,
        bus_carrier=bus_carriers,
        groupby=["sign", "carrier"],
    )
    df_gen = _select_sign(df_gen, 1 if is_generator else -1)
    df_gen = tidy(df_gen, scenario=scenario, year=year, dims=["carrier"])

    # Links - valid only for reverse_links=True (see build_network.py)
    buses = ["bus0", "bus2"] if is_generator else ["bus1"]
    df_link = stats(
        components="Link", carrier=carriers, bus_carrier=bus_carriers, at_port=buses
    )
    df_link = -df_link if is_generator else df_link
    df_link = df_link[df_link > 0]  # if is_generator else df_link[df_link < 0]
    df_link = tidy(df_link, scenario=scenario, year=year, dims=["carrier"])

    # tidy() each piece (rather than concatenating raw statistics results) so
    # that a filter matching zero Links doesn't silently corrupt the
    # combined index - see tidy()'s `dims` docstring.
    df = pd.concat([df_gen, df_link], ignore_index=True)
    df = convert_unit_prefix(df, UnitPrefix.MEGA, UnitPrefix.GIGA)
    df = aggregate_duplicates(df)

    return Result(df=df, label=f"Installed {kind.name.lower()} capacity", unit="GW")


def capacity_additions(
    network: pypsa.Network,
    carriers: str | list[str] | None = None,
    bus_carriers: str | list[str] | None = None,
    kind: CapacityType = CapacityType.GENERATION,
    scenario: str | None = None,
) -> Result:
    """Capacity additions [GW] = final - initial installed capacity."""
    initial = installed_capacity(
        network, carriers, bus_carriers, kind, NetworkState.INITIAL, scenario
    )
    final = installed_capacity(
        network, carriers, bus_carriers, kind, NetworkState.FINAL, scenario
    )
    return difference(
        final, initial, label=f"{kind.name.capitalize()} capacity additions"
    )
