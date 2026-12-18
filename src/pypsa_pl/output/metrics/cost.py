import itertools
from collections.abc import Callable, Generator, Sequence
from contextlib import contextmanager
from functools import partial

import pandas as pd
import pypsa

from pypsa_pl.output.consts import (
    COST_INDEX,
    ELECTRICITY_DEMAND_CARRIERS_REGEX,
    MWH_COST_COMPONENT_TYPE_MAPPING,
    MWH_COST_GROUPBY,
)
from pypsa_pl.output.containers import CostType, UnitPrefix
from pypsa_pl.output.metrics.utils import aggregate_duplicates, convert_unit_prefix
from pypsa_pl.output.result import Result
from pypsa_pl.output.tidy import network_year, tidy


@contextmanager
def _cost_type_as_marginal_cost(
    network: pypsa.Network, cost_type: CostType
) -> Generator[None]:
    """Temporarily renames `cost_type` to "marginal_cost" so that
    `network.statistics.opex` can compute it (it cannot natively accept
    "vom_cost", "fuel_cost", or "co2_cost" as a cost type), then restores
    the original names on exit (even if an exception is raised).
    Also, the dynamic part of marginal_cost is removed.

    Args:
        network: pypsa.Network
        cost_type: type of cost to expose as "marginal_cost" (e.g. CostType.)
    """
    if not cost_type.is_variable:
        raise ValueError(
            "_cost_type_as_marginal_cost context manager works only for variable costs!"
        )

    components_with_renamed_columns = []
    for c in ["Generator", "Link", "Store"]:
        if "marginal_cost" in network.c[c].dynamic:
            network.c[c].dynamic["_marginal_cost"] = network.c[c].dynamic[
                "marginal_cost"
            ]
            del network.c[c].dynamic["marginal_cost"]
        if cost_type.pypsa_name in network.c[c].static:
            network.c[c].static.rename(
                columns={
                    "marginal_cost": "_marginal_cost",
                    cost_type.pypsa_name: "marginal_cost",
                },
                inplace=True,
            )
            components_with_renamed_columns.append(c)
    try:
        yield
    finally:
        for c in ["Generator", "Link", "Store"]:
            if "_marginal_cost" in network.c[c].dynamic:
                network.c[c].dynamic["marginal_cost"] = network.c[c].dynamic[
                    "_marginal_cost"
                ]
                del network.c[c].dynamic["_marginal_cost"]
            if c in components_with_renamed_columns:
                network.c[c].static.rename(
                    columns={
                        "marginal_cost": cost_type.pypsa_name,
                        "_marginal_cost": "marginal_cost",
                    },
                    inplace=True,
                )


@contextmanager
def _static_marginal_cost_removed(network: pypsa.Network) -> Generator[None]:
    """Temporarily sets static "marginal_cost" to zero so that
    `network.statistics.opex` can compute only the aggregation of time-varying
    marginal_cost. Afterwards, static marginal_cost is restored (even if an exception
    is raised).

    Args:
        network: pypsa.Network
    """
    # Store original static marginal_cost values
    original_marginal_costs = {}
    for c in ["Generator", "Link", "Store"]:
        if "marginal_cost" in network.c[c].static.columns:
            original_marginal_costs[c] = network.c[c].static["marginal_cost"].copy()

    # Set static marginal_cost to zero
    for c in ["Generator", "Link", "Store"]:
        if "marginal_cost" in network.c[c].static.columns:
            network.c[c].static["marginal_cost"] = 0

    try:
        yield
    finally:
        # Restore original static marginal_cost values
        for c in ["Generator", "Link", "Store"]:
            if c in original_marginal_costs:
                network.c[c].static["marginal_cost"] = original_marginal_costs[c]


def _variable_opex_static(
    network: pypsa.Network,
    cost_type: CostType,
    groupby: str | Sequence[str] | Callable = "carrier",
    aggregate_across_components: bool = False,
) -> pd.DataFrame:
    """network.statistics.opex cannot natively accept "vom_cost", "fuel_cost", or
    "co2_cost" as cost_types. Using `_cost_type_as_marginal_cost` which temporarily
    exposes given cost as "marginal_cost" this function returns stats for given cost
    type. `groupby` and `aggregate_across_components` are passed to `network.stats`
    so their default values are copied from PyPSA.

    Args:
        network: PyPSA network
        cost_type: selected cost type
        groupby: how to group the stats. Defaults to carrier.
        aggregate_across_components: if various component types should be grouped.
        Defaults to False.

    Returns:
        stats df for selected cost type
    """
    with _cost_type_as_marginal_cost(network, cost_type):
        return network.statistics.opex(
            groupby=groupby,
            aggregate_across_components=aggregate_across_components,
            cost_types="marginal_cost",
        )


def _variable_opex_dynamic(
    network: pypsa.Network,
    groupby: str | Sequence[str] | Callable = "carrier",
    aggregate_across_components: bool = False,
) -> pd.DataFrame:
    """Returns stats for all variable costs that are time-dependent
    (dynamic). `groupby` and `aggregate_across_components` are passed to `network.stats`
    so their default values are copied from PyPSA.

    Args:
        network: PyPSA network
        groupby: how to group the stats. Defaults to carrier.
        aggregate_across_components: if various component types should be grouped.
        Defaults to False.

    Returns:
        stats df for all variable costs that are time-dependent
    """
    with _static_marginal_cost_removed(network):
        return network.statistics.opex(
            groupby=groupby,
            aggregate_across_components=aggregate_across_components,
            cost_types="marginal_cost",
        )


def system_cost(network: pypsa.Network, scenario: str | None = None) -> Result:
    """Total annual system cost [GPLN], broken down by cost type
    (CAPEX, FOM, fuel, CO2 cost, VOM), sector, and carrier.

    Args:
        network: PyPSA network
        scenario: scenario label for the result. Defaults to
            `str(network.meta["year"])`.

    Returns:
        Result with one row per (sector, carrier, cost_type, year,
        scenario). Sum over "cost_type" to get the total per (sector,
        carrier).
    """
    scenario = scenario if scenario is not None else str(network_year(network))
    year = network_year(network)

    parts = []
    for cost_type in CostType:
        match cost_type:
            case CostType.CAPEX:
                raw = network.statistics.capex(groupby=COST_INDEX)
            case CostType.FOM:
                raw = network.statistics.fom(groupby=COST_INDEX)
            case CostType.DYNAMIC:
                raw = _variable_opex_dynamic(network, groupby=COST_INDEX)
            case _:
                raw = _variable_opex_static(network, cost_type, groupby=COST_INDEX)
        df = tidy(raw, scenario=scenario, year=year, dims=list(COST_INDEX))
        df["cost_type"] = cost_type.name
        parts.append(df)

    df = pd.concat(parts, ignore_index=True)
    df = convert_unit_prefix(df, UnitPrefix.NONE, UnitPrefix.GIGA)
    df = aggregate_duplicates(df)

    return Result(df=df, label="System cost", unit="GPLN")


def calculate_generation_shares_in_chp(network: pypsa.Network) -> pd.DataFrame:
    """Calculates share of electricity and heat for each CHP carrier.

    Args:
        network: PyPSA network

    Returns:
        df with carrier, chp_sector index, share values
    """
    chp_sector_bus_carriers = {
        "electricity": ["electricity HMV", "electricity LV", "electricity EHV"],
        "district heating.": ["heat produced"],
    }

    dfs = []

    for chp_sector, bus_carriers in chp_sector_bus_carriers.items():
        df = network.statistics.energy_balance(
            bus_carrier=bus_carriers,
            groupby="carrier",
            aggregate_across_components=True,
        )
        df["chp_sector"] = chp_sector
        dfs.append(df)

    df = pd.concat(dfs).set_index("chp_sector", append=True)

    df = df[df.index.get_level_values("carrier").str.contains("CHP")].dropna()
    df = df / df.groupby("carrier").transform("sum")
    return df


def _electricity_unit_cost(
    network: pypsa.Network,
    callable_mapping: dict[str, Callable],
    scenario: str | None = None,
) -> Result:
    """Calculates price of single electricity MWh, based on cost types specified in
    callable_mapping  of generation and distribution. Generation cost consists of:
    * CHP cost x CHP electricity share
    * batteries + distribution cost
    * all other electricity generation

    Electricity demand is a sum of carrier flows as specified in
    ELECTRICITY_DEMAND_CARRIERS_REGEX.

    Args:
        network: PyPSA network
        callable_mapping: specifying cost type and corresponding stats function
        scenario: scenario label for the result. Defaults to None, which results in
        `str(network.meta["year"])`.

    Returns:
        Standard (tidy) df with `complex_category = f"{component_type} {cost_type}"`
        used for plotting.
    """
    # calculate base stats only once, later filter
    df_mapping = {}
    for key, callable in callable_mapping.items():
        df_mapping[key] = callable(
            groupby=MWH_COST_GROUPBY, aggregate_across_components=True
        ).loc[["buildings", "power grid"]]
    sub_dfs = []

    # batteries and distribution
    for cost_type, substring in itertools.product(
        df_mapping, ["battery", "hydro PSH", "distribution"]
    ):
        df = df_mapping[cost_type]
        sub_df = df[df.index.get_level_values("carrier").str.contains(substring)]
        # drop sub_df selection not to count cost again in next loop
        # df is just reference, not a copy, so it works
        df.drop(sub_df.index, inplace=True)
        sub_df["cost_type"] = cost_type
        sub_df["component_type"] = MWH_COST_COMPONENT_TYPE_MAPPING[substring]
        sub_dfs.append(sub_df)

    # generation
    for cost_type, substring in itertools.product(
        df_mapping, ["electricity", "@ power grid"]
    ):
        df = df_mapping[cost_type]
        sub_df = df[df.index.get_level_values("bus_carrier").str.contains(substring)]
        sub_df["cost_type"] = cost_type
        sub_df["component_type"] = MWH_COST_COMPONENT_TYPE_MAPPING["generation"]
        sub_dfs.append(sub_df)

    # district heating cost
    # calculate base stats only once, later filter
    chp_df_mapping = {}
    for key, callable in callable_mapping.items():
        chp_df_mapping[key] = callable(
            groupby=MWH_COST_GROUPBY, aggregate_across_components=True
        ).loc["district heating"]

    # electricity generation share in the district heating
    chp_shares = calculate_generation_shares_in_chp(network)
    electricity_share = chp_shares[
        chp_shares.index.get_level_values("chp_sector") == "electricity"
    ].droplevel("chp_sector")

    for cost_type, df in chp_df_mapping.items():
        sub_df = df[df.index.get_level_values("carrier").str.contains("CHP")]
        # drop sub_df selection not to count cost again in next loop
        df.drop(sub_df.index, inplace=True)
        sub_df *= electricity_share
        sub_df["cost_type"] = cost_type
        sub_df["component_type"] = MWH_COST_COMPONENT_TYPE_MAPPING["CHP"]
        sub_dfs.append(sub_df)

    for cost_type, df in chp_df_mapping.items():
        sub_df = df[
            df.index.get_level_values("bus_carrier").str.contains("@ district heating")
        ]
        # we have to match carrier names in electricity_share and sub_df. Adding " CHP".
        sub_df.rename(
            index={"hard coal": "hard coal CHP", "natural gas": "natural gas CHP"},
            level="carrier",
            inplace=True,
        )
        sub_df *= electricity_share
        sub_df["cost_type"] = cost_type
        sub_df["component_type"] = MWH_COST_COMPONENT_TYPE_MAPPING["CHP"]
        sub_dfs.append(sub_df)

    costs = pd.concat(sub_dfs).groupby(["component_type", "cost_type"]).sum()

    # demand
    demand = network.statistics.energy_balance(
        aggregate_across_components=True, groupby=["carrier", "bus_carrier"]
    )
    demand = demand[demand < 0].dropna()
    total_demand = (
        demand[
            demand.index.get_level_values("carrier").str.contains(
                "|".join(ELECTRICITY_DEMAND_CARRIERS_REGEX), regex=True
            )
            & demand.index.get_level_values("bus_carrier").str.contains("electricity")
        ]
        .dropna()
        .sum()
        * -1
    )
    # (costs / total_cost) * (total_cost / total_demand) equals to one below
    df = costs / total_demand
    df = tidy(df, scenario=scenario, year=network_year(network))
    # Complex_category is used for plotting. It's not yet possible to use two columns
    # as category.
    df["complex_category"] = df["component_type"] + " " + df["cost_type"]
    return Result(df=df, label="Electricity cost", unit="PLN / MWh")


def electricity_unit_cost_split_opex(
    network: pypsa.Network, scenario: str | None = None
) -> Result:
    """Returns unit cost of electricity, split by cost type. The opex is split into
    components, finally: (capex, fom, fuel, co2, vom).

    Args:
        network: PyPSA network
        scenario: scenario label for the result. Defaults to None, which results in
        `str(network.meta["year"])`.

    Returns:
        Standard (tidy) df with `complex_category = f"{component_type} {cost_type}"`
        used for plotting.
    """
    callable_mapping = {
        "capex": network.stats.capex,
        "fom": network.stats.fom,
        "fuel": partial(
            _variable_opex_static, network=network, cost_type=CostType.FUEL
        ),
        "co2": partial(_variable_opex_static, network=network, cost_type=CostType.CO2),
        "vom": partial(_variable_opex_static, network=network, cost_type=CostType.VOM),
        "dynamic": partial(_variable_opex_dynamic, network=network),
    }
    return _electricity_unit_cost(network, callable_mapping, scenario)


def electricity_unit_cost_simple_opex(
    network: pypsa.Network, scenario: str | None = None
) -> Result:
    """Returns unit cost of electricity, split by cost type. The opex is treated as
    single component, finally: (capex, fom, opex).

    Args:
        network: PyPSA network
        scenario: scenario label for the result. Defaults to None, which results in
        `str(network.meta["year"])`.

    Returns:
        Standard (tidy) df with `complex_category = f"{component_type} {cost_type}"`
        used for plotting.
    """
    callable_mapping = {
        "capex": network.stats.capex,
        "fom": network.stats.fom,
        "opex": network.stats.opex,
    }
    return _electricity_unit_cost(network, callable_mapping, scenario)
