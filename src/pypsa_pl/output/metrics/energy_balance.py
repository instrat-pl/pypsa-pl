import math

import pandas as pd
import pypsa

from pypsa_pl.output.consts import (
    BATTERY_CARRIERS,
    DISTRIBUTION_PREFIX,
    FINAL_USE_SUFFIX,
    HEATING_SUFFIXES,
    RESULT_COLUMN_NAME,
    VRES_PREFIXES,
)
from pypsa_pl.output.containers import (
    EnergyUnit,
    FlowType,
    LoadType,
    Resolution,
    UnitPrefix,
)
from pypsa_pl.output.metrics.utils import (
    aggregate_duplicates,
    convert_energy_unit,
    convert_unit_prefix,
    select_one_week,
)
from pypsa_pl.output.result import Result
from pypsa_pl.output.tidy import network_year, tidy

# Components whose energy_balance contributes to demand/generation figures.
# Notably excludes "Load": in PyPSA-PL, consumption is modelled through
# Links (e.g. heat pumps, final-use links), not the native Load component.
FLOW_COMPONENTS = ["Generator", "Link"]


def energy_balance(
    network: pypsa.Network,
    bus_carriers: str | list[str] | None = None,
    flow: FlowType = FlowType.BOTH,
    resolution: Resolution = Resolution.ANNUAL,
    energy_unit: EnergyUnit = EnergyUnit.TWH,
    exclude_batteries: bool = False,
    scenario: str | None = None,
) -> Result:
    """Energy balance for selected bus carriers.

    bus_carriers values are in `output/consts.py`, e.g. `ELECTRICITY_BUS_CARRIERS`,
    `HEAT_CENTRALISED_BUS_CARRIERS` or `HEAT_DECENTRALISED_BUS_CARRIERS`.

    Args:
        network: optimized pypsa.Network.
        bus_carriers: selected bus_carriers. Use consts from consts.py.
        flow: DEMAND, GENERATION, or BOTH.
        resolution: ANNUAL (one value per year, in `energy_unit`) or HOURLY
            (one value per snapshot, always in GW - dispatch is power, not
            energy, so a chosen energy_unit would not apply).
        energy_unit: output unit for resolution=ANNUAL. Ignored for HOURLY.
        exclude_batteries: exclude battery/PSH charging and dispatch.
        scenario: scenario label for the result. Defaults to
            `str(network.meta["year"])`.

    Returns:
        Result with one row per (carrier, year, scenario) [ANNUAL] or
        (carrier, year, snapshot, scenario) [HOURLY].
    """
    scenario = scenario if scenario is not None else str(network_year(network))

    raw = network.statistics.energy_balance(
        components=FLOW_COMPONENTS,
        groupby="carrier",
        bus_carrier=network.carriers.static.index.intersection(bus_carriers)
        if bus_carriers
        else None,
        groupby_time=False if resolution == Resolution.HOURLY else "sum",
    )
    df = tidy(raw, scenario=scenario, year=network_year(network))

    if flow == FlowType.DEMAND:
        df = df[df[RESULT_COLUMN_NAME] < 0]
    elif flow == FlowType.GENERATION:
        df = df[df[RESULT_COLUMN_NAME] > 0]

    if exclude_batteries:
        df = df[~df["carrier"].str.startswith(BATTERY_CARRIERS)]

    if resolution == Resolution.HOURLY:
        df = convert_unit_prefix(df, UnitPrefix.MEGA, UnitPrefix.GIGA)
        unit = "GW"
    else:
        df = convert_energy_unit(df, energy_unit)
        unit = energy_unit.value

    if flow == FlowType.DEMAND:
        df = df.assign(**{RESULT_COLUMN_NAME: -df[RESULT_COLUMN_NAME]})

    df = aggregate_duplicates(df)

    return Result(df=df, label=f"Energy {flow.value}", unit=unit)


def _load_series(df: pd.DataFrame, load_type: LoadType) -> pd.Series:
    """Total load [same unit as df] per snapshot, for one LoadType definition."""
    carrier = df["carrier"]
    value = df[RESULT_COLUMN_NAME]
    match load_type:
        case LoadType.TOTAL:
            mask, sign = value > 0, 1
        case LoadType.RESIDUAL:
            mask, sign = (value > 0) & ~carrier.str.startswith(VRES_PREFIXES), 1
        case LoadType.vRES:
            mask, sign = carrier.str.startswith(VRES_PREFIXES), 1
        case LoadType.DISTRIBUTION:
            mask, sign = carrier.str.startswith(DISTRIBUTION_PREFIX), -1
        case LoadType.FINAL_USE:
            mask, sign = carrier.str.endswith(FINAL_USE_SUFFIX), -1
        case LoadType.HEATING:
            mask, sign = carrier.str.endswith(HEATING_SUFFIXES), -1
        case _:
            raise NotImplementedError(f"Unknown LoadType: {load_type}")
    return sign * df[mask].groupby("snapshot")[RESULT_COLUMN_NAME].sum()


def peak_load_balance(
    network: pypsa.Network,
    bus_carriers: str | list[str] | None = None,
    peak_hours: int = 40,
    load_type: LoadType = LoadType.TOTAL,
    scenario: str | None = None,
) -> Result:
    """Mean energy balance [GW] over the `peak_hours` snapshots with the
    highest load, where "load" is defined by `load_type`.

    Args:
        network: optimized pypsa.Network.
        bus_carriers: selected bus_carriers, e.g. ELECTRICITY_BUS_CARRIERS.
        peak_hours: number of highest-load snapshots to average over.
        load_type: which carriers define "load" for ranking snapshots.
        scenario: scenario label for the result. Defaults to
            `str(network.meta["year"])`.

    Returns:
        Result with one row per (carrier, year, scenario).
    """
    scenario = scenario if scenario is not None else str(network_year(network))
    hourly = energy_balance(
        network,
        bus_carriers=bus_carriers,
        resolution=Resolution.HOURLY,
        scenario=scenario,
    )
    df = hourly.df

    load = _load_series(df, load_type)
    n_snapshots = math.ceil(peak_hours / 8760 * len(network.snapshots))
    peak_snapshots = load.sort_values(ascending=False).iloc[:n_snapshots].index

    df = df[df["snapshot"].isin(peak_snapshots)]
    group_cols = [c for c in df.columns if c not in ("snapshot", RESULT_COLUMN_NAME)]
    df = df.groupby(group_cols, as_index=False, dropna=False)[RESULT_COLUMN_NAME].mean()
    label = f"Generation at {peak_hours} peak load hours ({load_type.name.lower()})"
    return Result(df=df, label=label, unit="GW")


def one_week_hourly_energy_balance(
    network: pypsa.Network,
    bus_carriers: str | list[str] | None = None,
    start_date: pd.Timestamp | None = None,
    scenario: str | None = None,
) -> Result:
    """_summary_

    Args:
        network: optimized network
        bus_carriers: selected bus_carriers, e.g. ELECTRICITY_BUS_CARRIERS.
        start_date: start date of week. Defaults to None, which results in
            "{network_year(network)}-05-14"
        scenario: label to pass to energy_balance. Defaults to None.

    Raises:
        ValueError: if the start or end date is not present in the index

    Returns:
        hourly
    """
    result = energy_balance(
        network,
        bus_carriers=bus_carriers,
        resolution=Resolution.HOURLY,
        scenario=scenario,
    )
    output_df = select_one_week(result.df, network_year(network), start_date)

    return Result(
        df=output_df, label="One week hourly energy balance", unit=result.unit
    )
