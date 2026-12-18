import logging

import numpy as np
import pandas as pd

from pypsa_pl.config import SimulationConfig
from pypsa_pl.define_time_dependent_attributes import (
    BEV_BATTERY_CARRIER_CONTAINS,
    BEV_ELECTRICITY_DEMAND_CARRIER_IS,
)
from pypsa_pl.input.define_custom_line_types import DEFAULT_LINE_TYPE

logger = logging.getLogger(__name__)


def get_capacity_name(df: pd.DataFrame) -> pd.DataFrame:
    """Generate a unique name for a capacity based on its attributes."""
    name_attributes = [
        "tech",
        "location",
        "location2",
        "tag",
        "tech_year",
        "capacity_type",
        "from_year",
    ]
    return df[name_attributes].astype(str).agg("|".join, axis=1)


def get_bus_name(
    df: pd.DataFrame,
    location_column_name: str = "output_location",
    bus_carrier_column_name: str = "output",
    bus_tag_column_name: str = "output_bus_tag",
    private_bus: bool = False,
) -> pd.DataFrame:
    """
    Public buses are assumed to be shared among all capacities within the same location,
    the same input or output bus carriers and corresponding bus tags.

    Private buses, on top of public bus rules, are assumed to be specific only to
    capacities that share the same capacity tag, tech year and from_year. They are used
    to model storage units as a group of two links (charge and dispatch), store, and
    a shared private bus.
    """
    name_attributes = [
        bus_carrier_column_name,
        location_column_name,
        bus_tag_column_name,
    ]
    if private_bus:
        name_attributes += [
            "tag",
            "tech_year",
            "from_year",
        ]
    return df[name_attributes].astype(str).agg("|".join, axis=1)


def assign_technology_definitions(
    df_cap: pd.DataFrame, df_def: pd.DataFrame
) -> pd.DataFrame:
    """Merge technology definitions with capacity data to get input and output carriers
    of capacities. Sector from df_def will overwrite sector from capacity data."""
    duplicate_columns = df_cap.columns.intersection(df_def.columns).tolist()
    df_cap = df_cap.drop(columns=[col for col in duplicate_columns if col != "tech"])
    df_cap = (
        df_cap.reset_index(names="name")
        .drop(columns="sector" if "sector" in df_cap.columns else [])
        .merge(df_def, on="tech", how="left")
        .set_index("name")
    )
    return df_cap


def generate_children_group_capacities(
    df_def: pd.DataFrame, df_tech: pd.DataFrame, df_cap: pd.DataFrame
) -> pd.DataFrame:
    """Generate children capacities for group-type parent capacities."""
    # Only one-step automatic generation of children is currently supported
    df_def_child = df_def[
        df_def["parent_carrier"].notna()
        & df_def["parent_type"].eq("group")
        & df_def["auto_generate"]
    ]
    # Simple inheritance: sector, location, location2, tag, tech_year, from_year, length
    # The rest of the columns will get "parent_" prefix

    df = (
        df_cap.rename(
            columns={
                col: "parent_" + col
                for col in df_cap.columns
                if col
                not in [
                    "location",
                    "location2",
                    "tag",
                    "tech_year",
                    "capacity_type",
                    "from_year",
                    "length",
                ]
            }
        )
        .reset_index(names="parent")  # save parent name as a column
        .merge(
            df_def_child[["parent_carrier", "tech"]], on="parent_carrier", how="inner"
        )
        .drop(columns="parent_carrier")
    )

    # Set names for children
    df["name"] = get_capacity_name(df)
    df = df.set_index("name")

    # Merge children capacities with technology definitions
    df = assign_technology_definitions(df, df_def)

    # Merge with technology data to get parent ratios (incl. parent_ratio_volume)
    ratio_attributes = df_tech.columns.intersection(
        ["parent_ratio", "parent_ratio_volume"]
    )

    if not ratio_attributes.empty:
        df = (
            df.reset_index(names="name")
            .merge(
                df_tech[["tech", "tech_year", *ratio_attributes]],
                on=["tech", "tech_year"],
                how="left",
            )
            .set_index("name")
        )

    for attr in ["parent_ratio", "parent_ratio_volume"]:
        if attr not in df.columns:
            df[attr] = np.nan

    # Set missing children attributes
    # Capacity inheritance: nom_child = nom_parent * parent_ratio
    # List all technologies for which parent_ratio is missing (then, inf is assumed)
    no_parent_ratio = df["parent_ratio"].isna()
    no_parent_ratio_techs = df.loc[no_parent_ratio, "tech"].unique()
    if len(no_parent_ratio_techs) > 0:
        logger.warning(
            f"For these automatically-generated techs there are capacities without defined parent_ratio: {no_parent_ratio_techs.tolist()}. Infinite capacity is assumed."
        )
    df["nom"] = np.where(
        ~no_parent_ratio, df["parent_nom"] * df["parent_ratio"], np.inf
    )
    df["nom_min"] = np.where(
        ~no_parent_ratio, df["parent_nom_min"] * df["parent_ratio"], 0.0
    )
    df["nom_max"] = np.where(
        ~no_parent_ratio, df["parent_nom_max"] * df["parent_ratio"], np.inf
    )

    # Annual volume inheritance:
    # p_set_annual [MW] = parent_nom [MW] * parent_ratio_volume [MWh / MW] / 8760h
    has_parent_ratio_volume = df["parent_ratio_volume"].notna()
    if df.loc[has_parent_ratio_volume, "parent_nom"].isna().any():
        err_series = df.loc[has_parent_ratio_volume, "parent_nom"].isna()
        raise ValueError(f"""
        Auto-generated techs (i.e. BEV demand, space/water heating demand) requires 'nom'
        property in the parent tech. [NOTE] The capacity of parent tech can't be optimized.
        It has to be stated in input as 'nom'. Techs that must be corrected: 
        {", ".join(err_series.index[err_series])}
        """)
    df.loc[has_parent_ratio_volume, "p_set_annual"] = (
        df.loc[has_parent_ratio_volume, "parent_nom"]
        * df.loc[has_parent_ratio_volume, "parent_ratio_volume"]
        / 8760
    )

    # Bus tag inheritance: assume shared buses and unambiguous attribution of bus tags
    # to bus carriers
    bus_carrier_columns = ["input", "output", "output2"]
    for name, row in df.iterrows():
        # Create a bus carrier - bus tag dictionary based on the parent data
        bus_carrier_tags = {}
        for col in bus_carrier_columns:
            bus_carrier = row[f"parent_{col}"]
            if bus_carrier == "":
                continue
            bus_carrier_tag = row[f"parent_{col}_bus_tag"]
            if (
                bus_carrier in bus_carrier_tags
                and bus_carrier_tag != bus_carrier_tags[bus_carrier]
            ):
                raise pd.errors.DataError(
                    "Encountered parent capacity with ambiguous carrier - carrier tag pair. "
                    "Cannot generate children capacities automatically."
                )
            else:
                bus_carrier_tags[bus_carrier] = bus_carrier_tag
        # Assign bus tags to child based on parent's bus carrier - bus tag dictionary
        for col in bus_carrier_columns:
            df.loc[name, f"{col}_bus_tag"] = bus_carrier_tags.get(row[col], "")
    # Set "to_year" to NaN - it will be determined later
    df["to_year"] = np.nan

    # Keep original attributes, plus columns computed for children that should be
    # preserved even if not yet on df_cap
    capacity_attributes = df_cap.columns.tolist()
    preserved_attributes = [
        col
        for col in ["p_set_annual"]
        if col in df.columns and col not in capacity_attributes
    ]
    df = df[capacity_attributes + preserved_attributes]

    # Concatenate children with original capacities
    # However, do not overwrite automatically generated children with manually defined
    # capacities. In case of duplicate names, keep the original ones
    manually_defined_children = df_cap.index.intersection(df.index)
    df_cap = pd.concat([df_cap, df.drop(index=manually_defined_children)])
    if not manually_defined_children.empty:
        logger.debug(
            f"These children capacities are defined manually: {manually_defined_children.tolist()}"
        )
    return df_cap


def assign_parent_capacity_to_group(df: pd.DataFrame) -> pd.DataFrame:
    """Assign parent capacities to children capacities (of type "group" only)."""
    # Define attributes to match
    attributes = [
        "location",
        "location2",
        "tag",
        "tech_year",
        "capacity_type",
        "from_year",
    ]

    # Identify children capacities
    has_parent = df["parent_carrier"].notna() & df["parent_type"].eq("group")
    df_children = df.loc[has_parent, attributes + ["parent_carrier"]].reset_index(
        names="child"
    )
    # Identify parent capacities
    parent_carriers = df_children["parent_carrier"].unique()
    df_parents = df.loc[
        df["carrier"].isin(parent_carriers), attributes + ["carrier"]
    ].reset_index(names="parent")

    # Map parent capacities to children capacities
    df_map = pd.merge(
        df_children,
        df_parents,
        left_on=attributes + ["parent_carrier"],
        right_on=attributes + ["carrier"],
        how="inner",
    ).set_index("child")
    parents = df_map["parent"]
    # Verify that each children has only one parent
    multiple_parent_capacities = parents[parents.index.duplicated()].index.unique()
    if len(multiple_parent_capacities) > 0:
        raise pd.errors.DataError(
            f"These capacities have multiple parent candidates: {multiple_parent_capacities.tolist()}. "
            f"Use tags to make parent attribution unambiguous."
        )

    # Assign parents to children
    df["parent"] = df.index.map(parents)

    return df


def assign_input_and_output_buses(df: pd.DataFrame) -> pd.DataFrame:

    # *** (1) Fill input and output carriers for stores
    # For stores, it is assumed that the bus to which they connect has a carrier
    # matching the carrier of the store
    is_store = df["component"] == "Store"
    for col in ["input", "output"]:
        df.loc[is_store, col] = df.loc[is_store, "carrier"]

    # *** (2) Validate input and output bus carrier tags
    # Validation: check that no bus tags are defined for technologies without
    # corresponding inputs or outputs
    bus_carrier_columns = ["input", "output", "output2"]
    for col in bus_carrier_columns:
        has_no_bus = df[col].isna()
        has_bus_tag = df[f"{col}_bus_tag"].ne("")
        if (has_no_bus & has_bus_tag).any():
            raise pd.errors.DataError(
                f"Found {col}_bus_tag defined for capacities whose tech does not have {col}. Remove these bus tags from the input data."
            )

    # *** (3) Determine input and output locations
    # Input location is always the location column (for techs that have input)
    has_input = df["input"].notna()
    df.loc[has_input, "input_location"] = df.loc[has_input, "location"]
    # Output location is location2 if defined, otherwise location (for techs that have
    # outputs)
    for output_col in ["output", "output2"]:
        has_output = df[output_col].notna()
        df.loc[has_output, f"{output_col}_location"] = (
            df.loc[has_output, "location2"]
            .replace("", np.nan)
            .fillna(df.loc[has_output, "location"])
        )

    # *** (4) Generate bus names
    # A bus is "private" when its carrier is the carrier of a Store component
    store_carriers = set(df.loc[is_store, "carrier"].unique())
    for col in bus_carrier_columns:
        has_bus = df[col].notna()
        is_store_bus = df[col].isin(store_carriers)
        # Public bus: shared among all capacities with the same location
        for is_private_bus, mask in [
            (False, has_bus & ~is_store_bus),
            (True, has_bus & is_store_bus),
        ]:
            df.loc[mask, f"{col}_bus"] = get_bus_name(
                df.loc[mask],
                location_column_name=f"{col}_location",
                bus_carrier_column_name=col,
                bus_tag_column_name=f"{col}_bus_tag",
                private_bus=is_private_bus,
            )

    return df


def list_buses(df: pd.DataFrame) -> pd.DataFrame:
    bus_carrier_columns = ["input", "output", "output2"]
    dfs = []
    for col in bus_carrier_columns:
        df_buses = df[[f"{col}_bus", col, f"{col}_location", f"{col}_bus_tag"]]
        df_buses.columns = ["bus", "bus_carrier", "location", "bus_tag"]
        dfs.append(df_buses)
    return (
        pd.concat(dfs)
        .dropna()
        .drop_duplicates()
        .reset_index(drop=True)
        .set_index("bus")
    )


def generate_non_children_capacities(
    df_def: pd.DataFrame, df_cap: pd.DataFrame, simulation_year: int
) -> pd.DataFrame:
    """Automatically generate non-children capacities based on existing buses."""

    df_def_auto = df_def[df_def["parent_carrier"].isna() & df_def["auto_generate"]]

    # Validation: only technologies with either input or output bus can be automatically
    # generated
    bus_number = df_def_auto[["input", "output", "output2"]].notna().sum(axis=1)
    if (bus_number > 1).any():
        raise pd.errors.DataError(
            "These technologies have more than one bus and cannot be automatically generated: "
            f"{df_def_auto.loc[bus_number > 1, 'tech'].to_list()}. "
            "Set auto_generate to False for these technologies and include them manually in the input capacity data."
        )

    # Determine all existing buses
    df_buses = list_buses(df_cap).reset_index(names="bus")

    # Merge with df_def_auto on input and output to determine which capacities to
    # generate
    dfs = []
    for col in ["input", "output"]:
        df = (
            df_buses.merge(
                df_def_auto,
                left_on="bus_carrier",
                right_on=col,
            )
            .drop(columns="bus_carrier")
            .rename(
                columns={
                    "bus": f"{col}_bus",
                    "location": f"{col}_location",
                    "bus_tag": f"{col}_bus_tag",
                }
            )
        )
        # For automatically generated capacities, inherit capacity tag from bus tag and
        # location from bus location
        df["location"] = df[f"{col}_location"]
        df["tag"] = df[f"{col}_bus_tag"]
        dfs.append(df)
    df = pd.concat(dfs).drop_duplicates()

    # Default values for missing attributes
    df["location2"] = ""
    df["tech_year"] = simulation_year - 5
    df["from_year"] = simulation_year
    df["to_year"] = simulation_year
    df["capacity_type"] = "total"
    df["nom"] = np.inf  # i.e. effectively non-constrained capacity
    df["length"] = np.nan

    # Assign names to generated capacities
    df["name"] = get_capacity_name(df)
    df = df.set_index("name")

    # Validation: check that there are no duplicate names
    duplicate_names = df.index[df.index.duplicated()].unique()
    if len(duplicate_names) > 0:
        raise ValueError(f"Duplicate capacity names: {duplicate_names.tolist()}")

    # Concatenate generated capacities with original capacities
    # However, do not overwrite automatically generated capacities with manually defined
    # capacities
    # In case of duplicate names, keep the original ones
    manually_defined_capacities = df_cap.index.intersection(df.index)
    capacity_attributes = df_cap.columns.intersection(df.columns).tolist()
    df_cap = pd.concat(
        [
            df_cap,
            df.loc[
                df.index.difference(manually_defined_capacities), capacity_attributes
            ],
        ]
    )
    if not manually_defined_capacities.empty:
        logger.debug(
            f"These capacities are defined manually: {manually_defined_capacities.tolist()}"
        )

    return df_cap


def assign_technological_and_cost_parameters(
    df_cap: pd.DataFrame,
    df_tech: pd.DataFrame,
    df_fuel: pd.DataFrame,
    df_co2: pd.DataFrame,
    simulation_year: int,
) -> pd.DataFrame:

    # Reset index to facilitate merging
    df_cap = df_cap.reset_index(names="name")

    # Assign technological parameters
    # First, drop possibly existing technological columns to avoid duplicate columns
    tech_attrs = [col for col in df_tech.columns if col not in ["tech", "tech_year"]]
    df_cap = df_cap.drop(columns=df_cap.columns.intersection(tech_attrs))
    df_cap = df_cap.merge(df_tech, on=["tech", "tech_year"], how="left")

    # Assign fuel parameters and CO2 cost
    fuel_attrs = [col for col in df_fuel.columns if col not in ["carrier", "year"]]
    # Validation: make sure fuel_attrs are not already among tech_attrs
    assert len(set(fuel_attrs).intersection(tech_attrs)) == 0
    df_fuel = df_fuel.loc[df_fuel["year"] == simulation_year, ["carrier", *fuel_attrs]]
    df_cap = df_cap.merge(df_fuel, on="carrier", how="left")
    co2_cost = df_co2.loc[df_co2["year"] == simulation_year, "co2_cost"].iloc[0]
    has_co2_emissions = df_cap["co2_emissions"].notna()
    df_cap.loc[has_co2_emissions, "co2_cost"] = co2_cost

    # Set index back to name
    df_cap = df_cap.set_index("name")

    return df_cap


def generate_children_reverse_capacities(
    df_def: pd.DataFrame, df_cap: pd.DataFrame
) -> pd.DataFrame:
    """Generate children capacities for reverse-type parent capacities."""
    df_def_child = df_def[
        df_def["parent_carrier"].notna()
        & df_def["parent_type"].eq("reverse")
        & df_def["auto_generate"]
    ]
    # Validation: for reverse-type children, parents are of the same technology and
    # carrier
    if not (df_def_child["parent_carrier"] == df_def_child["carrier"]).all():
        raise pd.errors.DataError(
            "For reverse-type children, parent carrier must be the same as child carrier. Please check the input data."
        )

    reverse_techs = df_def_child["tech"].unique()

    df = df_cap[df_cap["tech"].isin(reverse_techs)]

    # Keep original name as parent
    df = df.drop(columns="parent").reset_index(names="parent")

    # Name of the child: parent + "|reverse"
    df["name"] = df["parent"] + "|reverse"
    df = df.set_index("name")

    # Nominal capacity is inherited without changes
    # Parent ratio is 1
    df["parent_ratio"] = 1

    # Inheritance rules: swap input bus with output bus; if location2 is defined, swap
    # location and location2
    df = df.rename(
        columns={
            "input_bus": "output_bus",
            "output_bus": "input_bus",
            "input": "output",
            "output": "input",
            "input_bus_tag": "output_bus_tag",
            "output_bus_tag": "input_bus_tag",
            "input_location": "output_location",
            "output_location": "input_location",
        }
    )
    has_location2 = df["location2"].ne("")
    df.loc[has_location2, ["location", "location2"]] = df.loc[
        has_location2, ["location2", "location"]
    ].values

    # Avoiding cost double counting: set overnight_cost and fom_cost to 0
    for cost_attr in [
        "overnight_cost",
        "fom_cost",
        "overnight_cost_per_km",
        "fom_cost_per_km",
    ]:
        if cost_attr in df.columns:
            df[cost_attr] = 0

    # Concatenate children with original capacities
    # However, do not overwrite automatically generated children with manually defined
    # capacities. In case of duplicate names, keep the original ones
    manually_defined_children = df_cap.index.intersection(df.index)
    df_cap = pd.concat([df_cap, df.drop(index=manually_defined_children)])
    if not manually_defined_children.empty:
        logger.debug(
            f"These reverse-type children capacities are defined manually: {manually_defined_children.tolist()}"
        )

    return df_cap


def set_column(df: pd.DataFrame, col: str, default_val: any) -> pd.DataFrame:
    if col not in df.columns:
        df[col] = default_val
    else:
        df[col] = df[col].fillna(default_val)
    return df


### === Functions for capacity attributes === ###


def set_generator_sign(df_cap: pd.DataFrame) -> pd.DataFrame:
    """Set positive sign for generators with output, set negative sign for generators
    with input.

    Args:
        df_cap: DataFrame of PyPSA capacities

    Returns:
        DataFrame of PyPSA capacities with changed sign of generators
    """

    # Sign for one bus components
    is_generator = df_cap["component"] == "Generator"
    has_input = df_cap["input_bus"].notna()
    has_output = df_cap["output_bus"].notna()
    df_cap.loc[is_generator & has_output, "sign"] = 1
    df_cap.loc[is_generator & has_input, "sign"] = -1

    return df_cap


def set_capacity_lifetime_attributes(
    df_cap: pd.DataFrame, config: SimulationConfig
) -> pd.DataFrame:
    """Fill missing values in cols: "from_year", "to_year" & "lifetime" in the df of
    capacities.

    Args:
        df_cap: DataFrame of PyPSA capacities
        config: SimulationConfig of the current run

    Returns:
        DataFrame of PyPSA capacities with filled attributes related to lifetime of
        capacity.
    """
    # Fill missing "from_time"
    df_cap["from_year"] = df_cap["from_year"].fillna(config.year)
    df_cap["from_year"] = df_cap["from_year"].astype(int)

    # Define masks
    has_lifetime = df_cap["lifetime"].notna()
    has_not_to_year = df_cap["to_year"].isna()
    mask = has_lifetime & has_not_to_year

    # Fill empty "to_year" where "lifetime" is available
    df_cap.loc[mask, "to_year"] = (
        df_cap.loc[mask, "from_year"] + df_cap.loc[mask, "lifetime"] - 1
    )
    # Fill rest of empty to_year with simulation year
    df_cap["to_year"] = df_cap["to_year"].fillna(config.year)
    df_cap["to_year"] = df_cap["to_year"].astype(int)
    # Fill empty lifetimes
    df_cap["lifetime"] = df_cap["lifetime"].fillna(
        df_cap["to_year"] - df_cap["from_year"] + 1
    )

    return df_cap


def set_default_capacity_attributes(
    df_cap: pd.DataFrame, config: SimulationConfig
) -> pd.DataFrame:
    """Set default values for capacity attributes, fill NaNs.
    Ensure that required columns are present.

    Args:
        df_cap: DataFrame of PyPSA capacities
        config: SimulationConfig of the current run

    Returns:
        DataFrame of PyPSA capacities with added default values
    """

    # *** Ensure required columns are present - if not, fill them with default values
    df_cap = set_column(df_cap, "efficiency", 1)
    df_cap = set_column(df_cap, "efficiency2", np.nan)
    df_cap = set_column(df_cap, "standing_loss", 0)
    df_cap = set_column(df_cap, "discount_rate", config.default_discount_rate)
    df_cap = set_column(df_cap, "vom_cost", 0)
    df_cap = set_column(df_cap, "fuel_cost", 0)
    df_cap = set_column(df_cap, "co2_emissions", 0)
    df_cap = set_column(df_cap, "fom_cost", 0)
    df_cap = set_column(df_cap, "overnight_cost", 0)
    df_cap = set_column(df_cap, "fom_cost_per_km", 0)
    df_cap = set_column(df_cap, "overnight_cost_per_km", 0)
    for col in ["p_min_pu", "e_min_pu"]:
        df_cap = set_column(df_cap, col, 0)
    for col in ["p_max_pu", "e_max_pu", "s_max_pu"]:
        df_cap = set_column(df_cap, col, 1)

    # CO2 cost calculation (per MWh of output)
    df_cap["co2_cost"] = (
        df_cap["co2_emissions"] / df_cap["efficiency"] * df_cap["co2_cost"]
    ).fillna(0)

    # Total marginal (variable) cost
    df_cap["marginal_cost"] = (
        df_cap["vom_cost"] + df_cap["fuel_cost"] + df_cap["co2_cost"]
    )

    # For capacities with length, add length-dependent costs to fixed costs
    has_length = df_cap["length"].notna()
    for cost_attr in ["fom_cost", "overnight_cost"]:
        df_cap.loc[has_length, cost_attr] += (
            df_cap.loc[has_length, cost_attr + "_per_km"]
            * df_cap.loc[has_length, "length"]
        )

    # For lines, set default line type if not defined
    is_line = df_cap["component"] == "Line"
    df_cap.loc[is_line, "line_type"] = DEFAULT_LINE_TYPE

    return df_cap


def fill_missing_nom(df_cap: pd.DataFrame) -> pd.DataFrame:
    """Fill missing `nom` with `nom_min` values.
    Crucial for `addition` capacity type.

    Args:
        df_cap: DataFrame of PyPSA capacities

    Returns:
        DataFrame of PyPSA capacities with filled `nom`
    """

    # Fill missing nom with nom_min
    missing_nom = df_cap["nom"].isna()
    if missing_nom.any():
        logger.debug(
            f"Filling empty 'nom' values with 'nom_min' for: {', '.join(df_cap[missing_nom].head().index.array)} and {len(df_cap[missing_nom]) - 5} more capacities."
        )
        df_cap.loc[missing_nom, "nom"] = df_cap.loc[df_cap["nom"].isna(), "nom_min"]

    return df_cap


def set_extendability(df_cap: pd.DataFrame, config: SimulationConfig) -> pd.DataFrame:
    """Enable model to extend (optimize) certain capacities.
    Add capacity constraints on specific tech (not carrier).

    Capacities with `addition` type will be expanded between nom_min and nom_max.
    Capacities with `existing` type will be optimized between nom and 0.

    Args:
        df_cap: DataFrame of PyPSA capacities
        config: SimulationConfig of the current run

    Returns:
        DataFrame of PyPSA capacities with extendable capacities
    """

    # Define masks
    is_active = df_cap["build_year"] == config.year
    is_addition = df_cap["capacity_type"] == "addition"
    is_existing = df_cap["capacity_type"] == "existing"
    is_to_invest = (
        df_cap["tech"].isin(config.investment_technologies) & is_addition & is_active
    )
    is_to_retire = (
        df_cap["tech"].isin(config.retirement_technologies) & is_existing & is_active
    )

    # remove CAPEX for existing capacities
    df_cap.loc[is_existing, "overnight_cost"] = 0.0
    df_cap.loc[is_existing, "overnight_cost_per_km"] = 0.0

    # Enable optimization for selected capacities
    df_cap["extendable"] = is_to_invest | is_to_retire

    # Define boundaries of capacity optimization
    df_cap.loc[is_to_invest, "nom_min"] = df_cap.loc[is_to_invest, "nom_min"].fillna(
        0.0
    )
    df_cap.loc[is_to_invest, "nom_max"] = df_cap.loc[is_to_invest, "nom_max"].fillna(
        np.inf
    )
    df_cap.loc[is_to_retire, "nom_min"] = 0
    df_cap.loc[is_to_retire, "nom_max"] = df_cap.loc[is_to_retire, "nom"]

    return df_cap


def check_nom(df_cap: pd.DataFrame):
    """Check if nom values are in line with nom_min and nom_max values

    Args:
        df_cap: DataFrame of PyPSA capacities

    Raises:
        pd.errors.DataError: nom is lower than nom_min
        pd.errors.DataError: nom is higher than nom_max
    """
    if (df_cap["nom_min"] > df_cap["nom"]).any():
        raise pd.errors.DataError(
            f"Declared nom is lower than nom_min! Correct following capacities: {', '.join(df_cap[df_cap['nom_min'] > df_cap['nom']].index)}"
        )

    if (df_cap["nom_max"] < df_cap["nom"]).any():
        raise pd.errors.DataError(
            f"Declared nom is higher than nom_max! Correct following capacities: {', '.join(df_cap[df_cap['nom_max'] < df_cap['nom']].index)}"
        )


def set_pypsa_attributes(
    df_cap: pd.DataFrame, config: SimulationConfig
) -> pd.DataFrame:
    """Set PyPSA attributes for capacities. Set default values. Validate data.

    Args:
        df_cap: DataFrame of PyPSA capacities
        config: SimulationConfig of the current run

    Returns:
        DataFrame of PyPSA capacities with set attributes.
    """

    # (A) Set sign of generator depending on input/output
    df_cap = set_generator_sign(df_cap)

    # (B) Fill missing values in "from_year", "to_year" & "lifetime"
    df_cap = set_capacity_lifetime_attributes(df_cap, config)

    # (C) Set PyPSA's build_year to from_year, which is the year when the capacity
    # becomes active
    df_cap["build_year"] = df_cap["from_year"]

    # (D) Set default values to attributes, ensure that certain columns are present.
    df_cap = set_default_capacity_attributes(df_cap, config)

    # (E) Fill missing `nom` values where `nom_min` is available.
    df_cap = fill_missing_nom(df_cap)

    # (F) Set capacities for expansion/retirement
    df_cap = set_extendability(df_cap, config)

    # (G) Check if `nom` values are in line with `nom_min` & `nom_max`
    check_nom(df_cap)

    return df_cap


def set_p_set_annual(
    df_cap: pd.DataFrame, df_vol_profile: pd.DataFrame
) -> pd.DataFrame:
    # Set p_set_annual for components based on profile-following annual energy volumes
    # Match capacities with annual energy volumes on carrier and location.
    # Ensure there is only one match per profile-following annual energy volume

    df = (
        df_cap[["carrier", "location"]]
        .reset_index(names="name")
        .merge(
            df_vol_profile[["carrier", "location", "value"]].rename(
                columns={"value": "profile_volume"}
            ),
            on=["carrier", "location"],
            how="inner",
        )
    )
    # Verify there is only one match per profile-following annual energy volume
    duplicates = df[df.duplicated(subset=["carrier", "location"], keep=False)]
    if not duplicates.empty:
        raise pd.errors.DataError(
            f"Found multiple capacities matching the same carrier and location, which leads to ambiguous attribution of profile-following annual energy volumes: {duplicates[['name', 'carrier', 'location']].to_dict(orient='records')}."
        )

    df = df.set_index("name")
    # p_set_annual [MW] = profile_volume [TWh] / 8760 [h] * 1e6
    df_cap.loc[df.index, "p_set_annual"] = df["profile_volume"].fillna(0) / 8760 * 1e6

    return df_cap


def set_custom_attributes(df: pd.DataFrame) -> pd.DataFrame:
    # *** Ensure is_synchronous column is present and is of boolean type (default value:
    # False) ***
    df = set_column(df, "is_synchronous", False)
    df["is_synchronous"] = df["is_synchronous"].astype(bool)

    # *** Set custom attributes to BEV batteries for custom SOC constraints ***
    # Assumes BEV count children are created automatically following predefined parent
    # ratios
    is_bev_battery = df["carrier"].str.contains("|".join(BEV_BATTERY_CARRIER_CONTAINS))
    df_bat = df.loc[is_bev_battery, ["parent"]].reset_index(names="name")

    # (1) Parent (BEV count) property: tech (flexible/inflexible) and flex_potential_per
    # vehicle (in kWh / vehicle)
    df_bat = df_bat.merge(
        df[["tech", "flex_potential_per_vehicle"]].reset_index(names="parent"),
        on="parent",
        how="left",
    )
    df_bat = df_bat.rename(columns={"tech": "parent_tech"})
    # If flexibility potential is not defined, assume that BEV charging is not flexible
    # at all
    df_bat["flex_potential_per_vehicle"] = df_bat["flex_potential_per_vehicle"].fillna(
        0
    )

    # (2) Parent's child (BEV electricity demand) property: parent_ratio_volume
    # (i.e. electricity demand in kWh / vehicle)
    is_bev_demand = df["carrier"] == BEV_ELECTRICITY_DEMAND_CARRIER_IS
    df_bat = df_bat.merge(
        df.loc[is_bev_demand, ["parent", "parent_ratio_volume"]],
        on="parent",
        how="left",
    )
    df_bat = df_bat.rename(columns={"parent_ratio_volume": "demand_per_vehicle"})
    # In case of missing electricity demand value, print error
    demand_is_na = df_bat["demand_per_vehicle"].isna()
    if demand_is_na.any():
        raise pd.errors.DataError(
            f"Those BEV batteries have undefined electricity demand per vehicle: {df_bat.loc[demand_is_na, 'name'].tolist()}. Fix the input data pipeline to provide those required values."
        )

    # Set custom attributes in the main df
    df_bat = df_bat.set_index("name")
    for attr in ["parent_tech", "flex_potential_per_vehicle", "demand_per_vehicle"]:
        df.loc[df_bat.index, attr] = df_bat[attr]

    return df


def process_capacity_data(
    config: SimulationConfig, inputs_static: dict[str, pd.DataFrame]
) -> dict[str, pd.DataFrame]:
    df_def = inputs_static["technology_carrier_definitions"]
    df_tech = inputs_static["technology_data"]
    df_fuel = inputs_static["fuel_data"]
    df_co2 = inputs_static["co2_cost"]
    df_cap = inputs_static["installed_capacity"]
    df_vol_profile = inputs_static["annual_energy_volumes_profiles"]

    # *** (1) Assign attributes from technology definitions ***
    df_cap = assign_technology_definitions(df_cap, df_def)

    # *** (2) Assign parents of "group" type to existing capacities ***
    df_cap = assign_parent_capacity_to_group(df_cap)

    # *** (3) Automatically generate children capacities of "group" type ***
    df_cap = generate_children_group_capacities(df_def, df_tech, df_cap)

    # *** (4) Assign input and output buses ***
    df_cap = assign_input_and_output_buses(df_cap)

    # *** (5) Automatically generate non-children capacities based on existing buses ***
    df_cap = generate_non_children_capacities(
        df_def, df_cap, simulation_year=config.year
    )

    # *** (6) Assign technological and cost parameters ***
    df_cap = assign_technological_and_cost_parameters(
        df_cap, df_tech, df_fuel, df_co2, simulation_year=config.year
    )

    # *** (7) Automatically generate children capacities of "reverse" type ***
    df_cap = generate_children_reverse_capacities(df_def, df_cap)

    # *** (8) Set remaining PyPSA attributes ***
    df_cap = set_pypsa_attributes(df_cap, config)

    # *** (8) Set p_set_annual for load-like components based on profile-following
    # annual energy volumes ***
    df_cap = set_p_set_annual(df_cap, df_vol_profile)

    # *** (9) Set special custom attributes needed for custom constraints ***
    df_cap = set_custom_attributes(df_cap)

    # *** (10) Sort by name ***
    df_cap = df_cap.sort_index()

    inputs_static["installed_capacity"] = df_cap
    return inputs_static
