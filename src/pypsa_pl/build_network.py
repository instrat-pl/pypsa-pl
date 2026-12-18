import logging
from collections.abc import Callable

import numpy as np
import pandas as pd
import pypsa

from pypsa_pl.config import FileFormat, SimulationConfig
from pypsa_pl.define_time_dependent_attributes import define_time_dependent_attributes
from pypsa_pl.input.define_custom_line_types import (
    DEFAULT_VOLTAGES,
    add_custom_line_types,
)
from pypsa_pl.input.make_time_profiles import (
    get_make_time_profile_func,
    set_snapshot_index,
)
from pypsa_pl.input.process_capacity_data import list_buses
from pypsa_pl.input.process_inputs import process_inputs
from pypsa_pl.utils import get_network_file_name

logger = logging.getLogger(__name__)


def validate_network(network: pypsa.Network, config: SimulationConfig):
    for key, value in config.model_dump(mode="json").items():
        if network.meta[key] != value:
            raise ValueError(
                f"Value for key '{key}' in params ({value}) does not match value in network metadata ({network.meta[key]})"
            )


def load_network(
    config: SimulationConfig, name: str | None = None, validate: bool = True
) -> pypsa.Network:
    if name is None:
        name = config.network_file_name

    filename = get_network_file_name(config, name)
    network = pypsa.Network(config.outputs_full_dir / filename)
    # Validation: check that the params match the network metadata
    if validate:
        validate_network(network, config)

    return network


def save_network(
    network: pypsa.Network, config: SimulationConfig, name: str | None = None
):
    if name is None:
        name = config.network_file_name
    config.outputs_full_dir.mkdir(exist_ok=True)
    filename = get_network_file_name(config, name)
    match config.network_file_format:
        case FileFormat.CSV:
            network.export_to_csv_folder(
                config.outputs_full_dir / filename, export_standard_types=True
            )  # this is due to a bug in PyPSA
        case FileFormat.NC:
            network.export_to_netcdf(
                config.outputs_full_dir / filename, export_standard_types=True
            )  # this is due to a bug in PyPSA too
    logger.info(f"Network saved to {config.outputs_full_dir}/{filename}")


def create_network(config: SimulationConfig) -> pypsa.Network:
    # Create network with custom line types
    network = pypsa.Network(ignore_standard_types=True)
    add_custom_line_types(network)
    # Set network name and metadata
    network.name = config._output_dir_name
    network.meta = config.model_dump(mode="json")
    return network


def add_snapshots(network: pypsa.Network, config: SimulationConfig):
    # Read electricity HMV demand profile to get snapshots
    snapshot_filename = (
        f"load_profile;carrier=electricity demand HMV;year={config.weather_year}.csv"
    )
    path = (
        config.inputs_dynamic_dir
        / config.timeseries
        / str(config.weather_year)
        / snapshot_filename
    )

    if not path.exists():
        raise pd.errors.DataError(
            f"Required input file {snapshot_filename} for snapshot creation does not exist in {path.parent}."
        )
    df_t = pd.read_csv(path, usecols=["snapshot"])

    # Sanitize the snapshot data and add them to the network
    df_t = set_snapshot_index(config, df_t)
    network.set_snapshots(df_t.index)

    # Increase snapshot weightings to ensure normalization to a year
    network.snapshot_weightings.loc[:, "objective"] = round(
        8760 / len(network.snapshots)
    )
    network.snapshot_weightings.loc[:, "generators"] = round(
        8760 / len(network.snapshots)
    )
    # Weighting cannot be set for stores as it leads to wrong results
    network.snapshot_weightings.loc[:, "stores"] = 1


def add_carriers(network: pypsa.Network, inputs_static: dict[str, pd.DataFrame]):
    df_def = inputs_static["technology_carrier_definitions"]
    # (1) Component carriers
    # List carriers from technology and carrier definitions and use the first color and
    # order value
    df = df_def[["carrier", "color", "order"]].groupby("carrier").first().reset_index()
    # Merge with co2_emissions column of df_fuel
    df_fuel = inputs_static["fuel_data"]
    df = df.merge(df_fuel[["carrier", "co2_emissions"]], on="carrier", how="left")
    # Add component carriers to the network
    df = df.set_index("carrier").sort_values("order")
    network.carriers.add(df.index, **df, overwrite=True)
    # (2) Bus carriers
    bus_carrier_columns = ["input", "output", "output2"]
    dfs = []
    for col in bus_carrier_columns:
        df = (
            df_def[[col, "color", "order"]]
            .rename(columns={col: "bus_carrier"})
            .dropna(subset=["bus_carrier"])
        )
        dfs.append(df)
    df = pd.concat(dfs).groupby("bus_carrier").first().sort_values("order")
    df["order"] += 10000
    # Add bus carriers to the network
    # Do not overwrite store carriers, as for them component carrier = input carrier
    # = output carrier
    network.carriers.add(df.index, **df, overwrite=False)


def add_buses(network: pypsa.Network, inputs_static: dict[str, pd.DataFrame]):
    df_cap = inputs_static["installed_capacity"]
    # Use previously defined function to determine buses with location, carrier, and tag
    # information
    df = list_buses(df_cap).rename(columns={"bus_carrier": "carrier"}).sort_index()
    # Define voltage level for EHV electricity buses
    df["v_nom"] = df["carrier"].map(DEFAULT_VOLTAGES)
    network.add("Bus", df.index, **df, overwrite=True)


def add_capacities(
    network: pypsa.Network,
    config: SimulationConfig,
    df_cap: pd.DataFrame,
    df_attr_t: pd.DataFrame,
):
    # Ensure "name" is a regular column
    df_cap = df_cap.reset_index(names="name")

    # Strategy:
    # - split all capacity units into groups by component (1) and the set of
    # time-dependent attributes (2)
    # - then add each group of capacity units to the network, reading input timeseries
    # on the fly

    # (1) Group by component
    for component, df_groupby_component in df_cap.groupby("component"):
        # Identify unique sets of time-dependent attributes
        index = ["carrier", "tech", "tag"]
        assert set(index + ["attribute", "profile_type"]) == set(df_attr_t.columns)
        df_attr_t_sets = (
            df_groupby_component.merge(df_attr_t, on=index, how="inner")
            .groupby(index)
            .agg({"attribute": lambda x: tuple(sorted(x.unique()))})
            .rename(columns={"attribute": "attribute_set"})
            .reset_index()
        )

        # For each capacity unit, identify its set of time-dependent attributes
        df_groupby_component = df_groupby_component.merge(
            df_attr_t_sets, on=index, how="left"
        )
        # For units with no time-dependent attributes, set attribute_set to empty tuple
        df_groupby_component["attribute_set"] = [
            x if isinstance(x, tuple) else ()
            for x in df_groupby_component["attribute_set"]
        ]

        # (2) Group by set of time-dependent attributes and add to network
        for attribute_set, df_groupby_attribute_set in df_groupby_component.groupby(
            "attribute_set"
        ):
            # Identify unique capacity unit & time-dependent attribute combinations and
            # their profile types
            df_t = df_groupby_attribute_set.merge(df_attr_t, on=index, how="inner")
            # Ensure the set of unique time-dependent attributes equals attribute_set
            assert set(df_t["attribute"].unique()) == set(attribute_set)

            # Create a dictionary dfs_t with
            # - keys being the time-dependent attributes from attribute_set
            # - and with values being the dataframes with relevant timeseries for each
            # involved capacity unit
            dfs_t = {
                attr: pd.concat(
                    [
                        get_make_time_profile_func(profile_type)(
                            config,
                            df_t,
                            network.snapshots,
                        )
                        for profile_type, df_t in df_t.groupby(
                            "profile_type"
                        )  # for each attr, each unit can have a different profile type
                    ],
                    axis=1,
                )
                .dropna(axis=1, how="all")
                .sort_index(
                    axis=1
                )  # keep capacity names in sorted order for consistency
                for attr, df_t in df_t.groupby("attribute")
            }

            df = df_groupby_attribute_set.set_index("name").sort_index()

            if "p_set" in dfs_t:
                # Reindex p_set to match capacity names (necessary for components with
                # annual_energy_volume using profile_volume without a declared profile)
                dfs_t["p_set"] = dfs_t["p_set"].reindex(
                    df.index, axis=1, fill_value=np.nan
                )
            df.loc[df["tag"] == "", "tag"] = np.nan

            if component == "Generator":
                network.add(
                    component,
                    df.index,
                    bus=np.where(df["sign"] > 0, df["output_bus"], df["input_bus"]),
                    # Capacity unit identification
                    sector=df["sector"],
                    carrier=df["carrier"],
                    tech=df["tech"],
                    location=df["location"],
                    tag=df["tag"],
                    tech_year=df["tech_year"],
                    capacity_type=df["capacity_type"],
                    build_year=df["build_year"],
                    lifetime=df["lifetime"],
                    # Parent information
                    parent=df["parent"],
                    parent_ratio=df["parent_ratio"],
                    # Nominal capacity and its extendability
                    p_nom=df["nom"],
                    p_nom_extendable=df["extendable"],
                    p_nom_min=df["nom_min"],
                    p_nom_max=df["nom_max"],
                    # Operational parameters
                    sign=df["sign"],
                    efficiency=df["efficiency"],
                    p_min_pu=(dfs_t if "p_min_pu" in attribute_set else df)["p_min_pu"],
                    p_max_pu=(dfs_t if "p_max_pu" in attribute_set else df)["p_max_pu"],
                    p_set=dfs_t["p_set"] if "p_set" in attribute_set else np.nan,
                    is_synchronous=df["is_synchronous"],
                    # Variable costs
                    vom_cost=df["vom_cost"],
                    fuel_cost=df["fuel_cost"],
                    co2_cost=df["co2_cost"],
                    marginal_cost=(
                        dfs_t["marginal_cost"]
                        if "marginal_cost" in attribute_set
                        else df["marginal_cost"]
                    ),
                    # Investment and fixed costs (annualized costs are calculated by
                    # PyPSA)
                    overnight_cost=df["overnight_cost"],
                    fom_cost=df["fom_cost"],
                    discount_rate=df["discount_rate"],
                    # kwargs
                    overwrite=True,
                )

            elif component == "Link":
                if not config.reverse_links:
                    # Case of standard PyPSA links (not supported by default in
                    # PyPSA-PL)
                    network.add(
                        component,
                        df.index,
                        bus0=df["input_bus"],
                        bus1=df["output_bus"],
                        bus2=(df.get("output2_bus", np.nan)),
                        # Capacity unit identification
                        sector=df["sector"],
                        carrier=df["carrier"],
                        tech=df["tech"],
                        location=df["location"],
                        location2=df["location2"],
                        tag=df["tag"],
                        tech_year=df["tech_year"],
                        capacity_type=df["capacity_type"],
                        build_year=df["build_year"],
                        lifetime=df["lifetime"],
                        length=df["length"],  # only Links and Lines
                        # Parent information
                        parent=df["parent"],
                        parent_ratio=df["parent_ratio"],
                        # Nominal capacity and its extendability
                        # p_nom_1 = p_nom_0 * efficiency
                        # => p_nom_0 = p_nom_1 / efficiency
                        p_nom=df["nom"] / df["efficiency"],
                        p_nom_extendable=df["extendable"],
                        p_nom_min=df["nom_min"] / df["efficiency"],
                        p_nom_max=df["nom_max"] / df["efficiency"],
                        # Operational parameters
                        efficiency=(dfs_t if "efficiency" in attribute_set else df)[
                            "efficiency"
                        ],
                        efficiency2=(df.get("efficiency2", np.nan)),
                        p_min_pu=(dfs_t if "p_min_pu" in attribute_set else df)[
                            "p_min_pu"
                        ],
                        p_max_pu=(dfs_t if "p_max_pu" in attribute_set else df)[
                            "p_max_pu"
                        ],
                        p_set=dfs_t["p_set"] if "p_set" in attribute_set else np.nan,
                        is_synchronous=df[
                            "is_synchronous"
                        ],  # only Generators and Links
                        # Variable costs
                        # vom_cost_1 = vom_cost_0 / efficiency
                        # => vom_cost_0 = vom_cost_1 * efficiency
                        vom_cost=df["vom_cost"] * df["efficiency"],
                        fuel_cost=df["fuel_cost"] * df["efficiency"],
                        co2_cost=df["co2_cost"] * df["efficiency"],
                        marginal_cost=df["marginal_cost"] * df["efficiency"],
                        # Investment and fixed costs (annualized costs are calculated by
                        #  PyPSA)
                        # overnight_cost_1 = overnight_cost_0 / efficiency
                        # => overnight_cost_0 = overnight_cost_1 * efficiency
                        overnight_cost=df["overnight_cost"] * df["efficiency"],
                        fom_cost=df["fom_cost"] * df["efficiency"],
                        discount_rate=df["discount_rate"],
                        # kwargs
                        overwrite=True,
                    )
                    # In case efficiency is dynamic, still keep the static nominal
                    # efficiency
                    if "efficiency" in attribute_set:
                        network.links.static.loc[df.index, "efficiency"] = df[
                            "efficiency"
                        ]
                else:
                    # Case of reversed links (used by default in PyPSA-PL)
                    network.add(
                        component,
                        df.index,
                        bus0=df["output_bus"],
                        bus1=df["input_bus"],
                        bus2=df.get("output2_bus", np.nan),
                        # Capacity unit identification
                        sector=df["sector"],
                        carrier=df["carrier"],
                        tech=df["tech"],
                        location=df["location"],
                        location2=df["location2"],
                        tag=df["tag"],
                        tech_year=df["tech_year"],
                        capacity_type=df["capacity_type"],
                        build_year=df["build_year"],
                        lifetime=df["lifetime"],
                        length=df["length"],  # only Links and Lines
                        # Parent information
                        parent=df["parent"],
                        parent_ratio=df["parent_ratio"],
                        # Nominal capacity and its extendability
                        p_nom=df["nom"],
                        p_nom_extendable=df["extendable"],
                        p_nom_min=df["nom_min"],
                        p_nom_max=df["nom_max"],
                        # Operational parameters
                        efficiency=1
                        / (dfs_t if "efficiency" in attribute_set else df)[
                            "efficiency"
                        ],  # efficiency_10 = 1 / efficiency_01
                        efficiency2=(
                            -df["efficiency2"] / df["efficiency"]
                            if "efficiency2" in df
                            else np.nan
                        ),
                        p_min_pu=-(dfs_t if "p_max_pu" in attribute_set else df)[
                            "p_max_pu"
                        ],
                        p_max_pu=-(dfs_t if "p_min_pu" in attribute_set else df)[
                            "p_min_pu"
                        ],
                        p_set=-dfs_t["p_set"] if "p_set" in attribute_set else np.nan,
                        is_synchronous=df["is_synchronous"],
                        # Variable costs
                        vom_cost=-df["vom_cost"],
                        fuel_cost=-df["fuel_cost"],
                        co2_cost=-df["co2_cost"],
                        marginal_cost=-df["marginal_cost"],
                        # Investment and fixed costs (annualized costs are calculated by
                        #  PyPSA)
                        overnight_cost=df["overnight_cost"],
                        fom_cost=df["fom_cost"],
                        discount_rate=df["discount_rate"],
                        # kwargs
                        overwrite=True,
                    )
                    # In case efficiency is dynamic, still keep the static nominal
                    # efficiency
                    if "efficiency" in attribute_set:
                        network.links.static.loc[df.index, "efficiency"] = (
                            1 / df["efficiency"]
                        )
            elif component == "Line":
                # In case of lines, we should provide num_parallel instead of s_nom
                # s_nom (MVA) = sqrt(3) * i_nom (kA) * v_nom (kV) * num_parallel
                i_nom = df["line_type"].map(network.line_types["i_nom"])
                v_nom = df["input_bus"].map(network.buses["v_nom"])

                network.add(
                    component,
                    df.index,
                    bus0=df["input_bus"],
                    bus1=df["output_bus"],
                    # Capacity unit identification
                    sector=df["sector"],
                    carrier=df["carrier"],
                    tech=df["tech"],
                    location=df["location"],
                    location2=df["location2"],
                    tag=df["tag"],
                    tech_year=df["tech_year"],
                    capacity_type=df["capacity_type"],
                    build_year=df["build_year"],
                    lifetime=df["lifetime"],
                    length=df["length"],  # only Links and Lines
                    type=df["line_type"],  # only Lines
                    # Parent information
                    parent=df["parent"],
                    parent_ratio=df["parent_ratio"],
                    # Nominal capacity and its extendability
                    s_nom=df["nom"],
                    s_nom_extendable=df["extendable"],
                    s_nom_min=df["nom_min"],
                    s_nom_max=df["nom_max"],
                    num_parallel=df["nom"] / (np.sqrt(3) * i_nom * v_nom),  # only Lines
                    # Operational parameters - only s_max_pu supported by PyPSA
                    s_max_pu=df["s_max_pu"],
                    # Custom constraint parameters - none
                    # Variable costs - zero in PyPSA for Lines
                    # Investment and fixed costs (annualized costs are calculated by
                    # PyPSA)
                    overnight_cost=df["overnight_cost"],
                    fom_cost=df["fom_cost"],
                    discount_rate=df["discount_rate"],
                    # kwargs
                    overwrite=True,
                )

            elif component == "Store":
                # For stores, output bus must equal input bus
                assert (df["output_bus"] == df["input_bus"]).all()

                network.add(
                    component,
                    df.index,
                    bus=df["output_bus"],
                    # Capacity unit identification
                    sector=df["sector"],
                    carrier=df["carrier"],
                    tech=df["tech"],
                    location=df["location"],
                    tag=df["tag"],
                    tech_year=df["tech_year"],
                    capacity_type=df["capacity_type"],
                    build_year=df["build_year"],
                    lifetime=df["lifetime"],
                    # Parent information
                    parent=df["parent"],
                    parent_ratio=df["parent_ratio"],
                    # Nominal capacity and its extendability
                    e_nom=df["nom"],
                    e_nom_extendable=df["extendable"],
                    e_nom_min=df["nom_min"],
                    e_nom_max=df["nom_max"],
                    # Operational parameters
                    e_min_pu=(dfs_t if "e_min_pu" in attribute_set else df)["e_min_pu"],
                    e_max_pu=(dfs_t if "e_max_pu" in attribute_set else df)["e_max_pu"],
                    standing_loss=df["standing_loss"],  # only Stores
                    e_cyclic=True,  # only Stores, by default assume SOC_start = SOC_end
                    # Custom constraint parameters - none
                    # Variable costs
                    vom_cost=df["vom_cost"],
                    fuel_cost=df["fuel_cost"],
                    co2_cost=df["co2_cost"],
                    marginal_cost=df["marginal_cost"],
                    # Investment and fixed costs (annualized costs are calculated by
                    # PyPSA)
                    overnight_cost=df["overnight_cost"],
                    fom_cost=df["fom_cost"],
                    discount_rate=df["discount_rate"],
                    # kwargs
                    overwrite=True,
                )


def add_energy_volume_constraints(
    network: pypsa.Network,
    config: SimulationConfig,
    inputs_static: dict[str, pd.DataFrame],
):
    """Function adds energy volume constraints, based on
    annual_energy_volumes_constraints data, using operational_limit constraints. This
    implementation may not work for links

    Args:
        config
        network
        inputs_static
    """
    df_vol_constraints = inputs_static["annual_energy_volumes_constraints"]
    df_carr = inputs_static["technology_carrier_definitions"]
    df_carr_component = df_carr[["carrier", "component"]].drop_duplicates()
    # Important: we assume that all technologies within a carrier are represented by a
    # single component type
    assert df_carr_component["carrier"].value_counts().max() == 1
    df = df_vol_constraints.merge(df_carr_component, on="carrier", how="left")

    # If links are reverted, only outflow constraints are allowed
    if config.reverse_links:
        assert df.loc[df["component"] == "Link", "type"].eq("outflow").all()
    else:
        assert df.loc[df["component"] == "Link", "type"].eq("inflow").all()

    # Convert TWh to MWh (MtCO2 to tCO2)
    df["value"] = df["value"] * 1e6

    df["sense"] = df["parameter"].map(
        {"max_volume": "<=", "min_volume": ">=", "volume": "=="}
    )

    df = df[df["year"] == config.year].drop(columns="year")

    df["constraint_name"] = df["carrier"].str.cat(
        [df[x].astype(str) for x in ["type", "value"]], sep=";"
    )
    df = df.set_index(df.constraint_name)

    co2_emissions = config.co2_emissions
    if co2_emissions is not None:
        df.loc[f"PL CO2 emissions {config.year}"] = [
            "PL",
            "co2_emissions",
            "custom_primary_energy_limit",
            "==",
            co2_emissions * 1e6,
        ]

    network.remove("GlobalConstraint", network.global_constraints.df.index)
    network.global_constraints.add(
        name=df.index,
        type="operational_limit",
        # investment_period - if not specified, the constraint is applied to all
        # investment periods together
        carrier_attribute=df["carrier"],
        sense=df["sense"],
        constant=df["value"],
    )


def add_capacity_constraints_on_carriers(
    n: pypsa.Network,
    config: SimulationConfig,
    inputs_static: dict[str, pd.DataFrame],
):
    """Add capacity constraints on carriers (not tech).

    Works only with multi year investments.
    This is by PyPSA design, more info:
    https://docs.pypsa.org/latest/user-guide/optimization/global-constraints/#growth-limit-per-carrier

    Args:
        n: PyPSA network
        config: SimulationConfig of a current run
        inputs_static: df of model inputs that are not dependent on snapshot timeseries

    Raises:
        Exception: Capacity constraints on carriers don't work without multi year
        optimization.
    """
    if not config.use_capacity_constraints_on_carriers:
        return

    if config.use_capacity_constraints_on_carriers & (
        not config.use_multi_investment_periods
    ):
        raise RuntimeError(
            "Capacity constraints on carriers don't work without multi year optimization. Change config.use_multi_investment_periods to True."
        )

    df_pot = inputs_static["capacity_addition_potentials"]
    if (df_pot["location"] != "PL").any():
        logger.warning(
            "Found capacity addition potential for other location than 'PL'!"
        )
        logger.warning(
            f"Following potential constraint will be ignored: {', '.join(df_pot[df_pot['location'] != 'PL'].index)}"
        )
        df_pot = df_pot[df_pot["location"] == "PL"]
        logger.warning(
            "Ignoring non-PL potential constraints. Please fix the input data."
        )

    max_growths = df_pot[df_pot["attribute"] == "max_growth"]
    max_growths = max_growths[["carrier", "value"]]
    max_growths.set_index("carrier", inplace=True)
    n.carriers.static.loc[:, "max_growth"] = np.inf
    n.carriers.static.loc[max_growths.index, "max_growth"] = max_growths["value"]
    logger.info(
        f"Max_growth constraints added to carriers: {', '.join(max_growths.index)}."
    )


def build_network(
    config: SimulationConfig,
    custom_inputs_static: dict[str, pd.DataFrame] | None = None,
    custom_input_operation: Callable | None = None,
) -> pypsa.Network:
    """Build PyPSA-PL Network filled with components and data according to the config
    and optional custom_inputs_static or custom_input_operation.

    Args:
        config: simulation config
        custom_inputs_static: An override to default input_static (created from config).
        Defaults to None.
        custom_input_operation: A function to modify the raw input data before
        preprocessing. Defaults to None.

    Returns:
        PyPSA Network filled with components, data & constraints
    """

    network = create_network(config)

    inputs_static = custom_inputs_static
    if inputs_static is None:
        inputs_static = process_inputs(
            config, custom_input_operation=custom_input_operation
        )

    add_snapshots(network, config)
    add_carriers(network, inputs_static)
    add_buses(network, inputs_static)

    df_cap = inputs_static["installed_capacity"]
    df_attr_t = define_time_dependent_attributes(config, df_cap)

    network.meta["time_dependent_attributes"] = df_attr_t.to_dict(orient="records")

    add_capacities(network, config, df_cap, df_attr_t)

    add_energy_volume_constraints(network, config, inputs_static)
    add_capacity_constraints_on_carriers(network, config, inputs_static)
    return network
