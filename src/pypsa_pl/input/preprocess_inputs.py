from collections.abc import Callable
from typing import Sequence

import numpy as np
import pandas as pd

from pypsa_pl.config import SimulationConfig
from pypsa_pl.input.process_capacity_data import get_capacity_name
from pypsa_pl.utils import (
    change_nans_to_empty_strings,
    check_column_for_duplicate_rows,
    check_columns_for_nans,
)


def read_input_csv(config: SimulationConfig, name: str, table: str) -> pd.DataFrame:
    """Read input CSV table and return a DataFrame."""
    file_path = config.inputs_static_dir / f"{name}={table}.csv"
    try:
        return pd.read_csv(file_path)
    except FileNotFoundError as e:
        raise e(f"{file_path} not found!")


def concat_input_tables(
    config: SimulationConfig, input_name: str, table_list: list[str]
) -> pd.DataFrame:
    """Read and concatenate selected input tables into one DataFrame."""
    if not isinstance(table_list, list):
        table_list = [table_list]

    if len(table_list) == 0:
        raise FileNotFoundError(f"No input files could be loaded for '{input_name}'.")

    dfs = [read_input_csv(config, input_name, table) for table in table_list]
    dfs = [df for df in dfs if df is not None]

    if len(dfs) == 0:
        raise ValueError(f"Empty DataFrame for {input_name}, {table_list}")

    df = pd.concat(dfs, ignore_index=True)
    return df


def load_raw_inputs(config: SimulationConfig) -> dict[str, pd.DataFrame]:
    """Load all raw input tables configured in params."""
    return {
        name: concat_input_tables(config, name, getattr(config, name))
        for name in [
            "technology_carrier_definitions",
            "technology_data",
            "fuel_data",
            "installed_capacity",
            "capacity_addition_potentials",
            "annual_energy_volumes",
        ]
    }


def preprocess_definitions(df: pd.DataFrame) -> tuple[pd.DataFrame, set[str], set[str]]:
    """Validate technology/carrier definitions."""
    # Validation: check that there are no NaN values in required attributes
    input_data_name = "technology and carrier definitions"
    required_attributes = [
        "sector",
        "tech",
        "carrier",
        "component",
        "auto_generate",
        "color",
        "order",
    ]
    check_columns_for_nans(df, required_attributes, input_data_name)

    # For existing sectors, remove technologies that are sectoral interfaces
    all_sectors = df["sector"].unique()
    df = df[~df["coupled_sector"].isin(all_sectors)]

    # Validation: check that there are no duplicate techs
    check_column_for_duplicate_rows(df["tech"], input_data_name)

    # List all carriers and technologies defined in technology_carrier_definitions input
    # data
    all_techs = set(df["tech"])
    all_carriers = set(df["carrier"])

    # Validation: each carrier should have only one component type associated with it
    carrier_components = df[["carrier", "component"]].drop_duplicates()
    check_column_for_duplicate_rows(
        carrier_components["carrier"],
        input_data_name="carrier - component type mapping",
    )

    # Validation: parent carriers should be among defined carriers
    parent_carriers = set(df["parent_carrier"].dropna())
    if not parent_carriers.issubset(all_carriers):
        raise pd.errors.DataError(
            f"Parent carriers {parent_carriers - all_carriers} in technology and carrier definitions input data are not among defined carriers!"
        )

    return df, all_techs, all_carriers


def preprocess_tech_and_fuel_data(
    df_tech: pd.DataFrame,
    df_fuel: pd.DataFrame,
    all_tech_years: list[int],
    simulation_year: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Validate, expand, and pivot technology and fuel data tables."""
    # Validation: check that there are only non-NaN floats in the value columns
    # of technology_data and fuel_data
    dfs = {"technology_data": df_tech, "fuel_data": df_fuel}

    for name, df in dfs.items():
        for col in ["value", "value_high", "value_low"]:
            original = df[col]
            converted = pd.to_numeric(original, errors="coerce")
            invalid_mask = original.notna() & converted.isna()
            if invalid_mask.any():
                examples = original[invalid_mask].head(5).tolist()
                raise ValueError(
                    f"Non-numeric values found in column '{col}' of '{name}' input data, e.g. {examples}"
                )
            df[col] = converted
            if df[col].isna().any():
                raise pd.errors.DataError(
                    f"NaN values found in column '{col}' of '{name}' input data!"
                )
        dfs[name] = df

    # Limit df_tech to tech_years that exist in installed_capacity input data
    # Then, process values with no year specified: explode such rows by a full set
    # of years
    required_years = {
        "year": [simulation_year],
        "tech_year": all_tech_years,
    }
    for name, df in dfs.items():
        col = "tech_year" if name == "technology_data" else "year"
        df = df[df[col].isin(required_years[col]) | df[col].isna()].copy()
        df[col] = df[col].apply(lambda x: required_years[col] if pd.isna(x) else [x])  # noqa: B023
        df = df.explode(col).reset_index(drop=True)
        dfs[name] = df

    # TODO: allow for sensitivity analyses by selectively overwriting column "value"
    # with "value_high" or "value_low" based on params

    # Pivot df_tech and df_fuel to wide format
    for name, df in dfs.items():
        index_cols = (
            ["tech", "tech_year"] if name == "technology_data" else ["carrier", "year"]
        )
        duplicate_key_mask = df.duplicated(
            subset=index_cols + ["parameter"], keep=False
        )
        if duplicate_key_mask.any():
            duplicates = (
                df.loc[duplicate_key_mask, index_cols + ["parameter"]]
                .drop_duplicates()
                .head(10)
                .to_dict("records")
            )
            raise pd.errors.DataError(
                f"Duplicate rows found for pivot keys in '{name}' input data: {duplicates}"
            )

        df = df.pivot(
            index=index_cols,
            columns="parameter",
            values="value",
        ).reset_index()
        dfs[name] = df

    # Create extra input: co2_cost extracted from fuel_data
    if "co2_cost" not in dfs["fuel_data"].columns:
        raise pd.errors.DataError(
            "Missing required parameter 'co2_cost' in fuel_data input data."
        )

    df_co2 = dfs["fuel_data"][["year", "co2_cost"]].dropna().reset_index(drop=True)

    # Drop CO2 emissions from fuel inputs
    dfs["fuel_data"] = (
        dfs["fuel_data"][dfs["fuel_data"]["carrier"] != "co2_emissions"]
        .drop(columns="co2_cost")
        .reset_index(drop=True)
    )

    return dfs["technology_data"], dfs["fuel_data"], df_co2


def validate_noms(
    df: pd.DataFrame, nom_cols: Sequence[str] = ("nom", "nom_min", "nom_max")
):
    """Checks if there is a value in at least one of given cols.
    Throw error if there is a row with all values empty for given cols.

    Args:
        df: DataFrame of installed_capacity
        nom_cols: List of columns to check. Defaults to ["nom", "nom_min", "nom_max"].

    Raises:
        pd.errors.DataError: All given columns have empty values in affected rows.
    """
    empty_noms = df[nom_cols].isna().all(axis=1)
    if df[empty_noms].any().any():
        raise pd.errors.DataError(
            f"Only NaN values found in 'nom' attributes input data! Affected rows: \n {df[empty_noms]}"
        )


def preprocess_installed_capacity(
    df: pd.DataFrame, all_techs: set[str], simulation_year: int
) -> tuple[pd.DataFrame, set[str]]:
    """Validate and filter installed capacity for the simulation year.


    Args:
        df: DataFrame of installed_capacity
        all_techs: List of all techs
        simulation_year: A year of the run

    Returns:
        DataFrame of installed_capacity
        List of all tech years
    """
    # Validation: check that there are no NaN values in required attributes
    required_attributes = [
        "tech",
        "location",
        "tech_year",
        "capacity_type",
        "from_year",
    ]

    check_columns_for_nans(
        df, required_attributes, input_data_name="installed capacity"
    )

    # Check if there is a value in at least one of given cols
    nom_cols = ["nom", "nom_min", "nom_max"]
    validate_noms(df, nom_cols)

    # Change NaNs to empty strings in optional attributes to avoid merging issues later
    df = change_nans_to_empty_strings(
        df,
        cols=[
            "location2",
            "tag",
            "input_bus_tag",
            "output_bus_tag",
            "output2_bus_tag",
        ],
    )

    # Generate unique component names based on specific attribute subset
    df["name"] = get_capacity_name(df)

    # Validation: make sure there are no duplicated names
    check_column_for_duplicate_rows(df["name"], input_data_name="installed capacity")

    # Limit the inputs only to techs defined in technology_carrier_definitions
    df = df[df["tech"].isin(all_techs)]

    # Limit to capacities that exist in the simulation year
    df = df[
        (df["from_year"] <= simulation_year)
        & (simulation_year <= df["to_year"].fillna(np.inf))
    ]

    # List all tech years
    all_tech_years = df["tech_year"].dropna().unique().tolist()

    return df.set_index("name").sort_index(), all_tech_years


def preprocess_annual_energy_volumes(
    df: pd.DataFrame, all_carriers: set[str], simulation_year: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Validate and filter annual energy volume constraint."""
    # Validation: check that there are no NaN values in required attributes
    required_attributes = [
        "carrier",
        "location",
        "parameter",
        "type",
        "year",
        "value",
    ]
    check_columns_for_nans(
        df, required_attributes, input_data_name="annual energy volume"
    )

    # Create unique constraint names
    name_attributes = ["carrier", "location", "parameter", "type", "year"]
    df["name"] = df[name_attributes].astype(str).agg("|".join, axis=1)

    # Validation: make sure there are no duplicated constraint names
    check_column_for_duplicate_rows(
        df["name"], input_data_name="energy volume constraints"
    )

    # Limit to carriers defined in technology_carrier_definitions
    df = df[df["carrier"].isin(all_carriers)]

    # Limit to simulation year
    df = df[df["year"] == simulation_year]

    # Split volumes into those with a predefined fixed profile (profile_volume) and
    # those where only the total volume is fixed (volume, min_volume, max_volume)
    df_vol_profile = df[df["parameter"] == "profile_volume"].copy()
    df_vol_constraints = df[df["parameter"] != "profile_volume"].copy()

    return (
        df_vol_profile.set_index("name").sort_index(),
        df_vol_constraints.set_index("name").sort_index(),
    )


def preprocess_capacity_addition_potentials(
    df: pd.DataFrame, all_carriers: set[str], simulation_year: int
) -> pd.DataFrame:
    """Validate and filter capacity addition potential constraints."""
    # Validation: check that there are no NaN values in required attributes
    required_attributes = [
        "carrier",
        "location",
        "year",
        "attribute",
        "value",
    ]
    check_columns_for_nans(
        df, required_attributes, input_data_name="capacity addition potentials"
    )

    # Validation: check that attribute column contains only expected values
    expected_attributes = [
        "nom_max",
        "nom_min",
        "max_growth",
    ]
    if not set(df["attribute"].unique()).issubset(set(expected_attributes)):
        unexpected = set(df["attribute"].unique()) - set(expected_attributes)
        raise pd.errors.DataError(
            f"Unexpected attribute values found in capacity addition potentials input data: {unexpected}!"
        )

    # Create unique constraint names
    name_attributes = ["carrier", "location", "year", "attribute"]
    df["name"] = df[name_attributes].astype(str).agg("|".join, axis=1)

    # Validation: make sure there are no duplicated constraint names
    check_column_for_duplicate_rows(df["name"], input_data_name="capacity constraints")

    # Limit to carriers defined in technology_carrier_definitions
    df = df[df["carrier"].isin(all_carriers)]

    # Limit to simulation year
    df = df[df["year"] == simulation_year]

    return df.set_index("name").sort_index()


def load_and_preprocess_static_inputs(
    config: SimulationConfig, custom_operation: Callable | None = None
) -> dict[str, pd.DataFrame]:
    """Load and preprocess all model input tables."""
    inputs = load_raw_inputs(config)

    if custom_operation is not None:
        inputs = custom_operation(config, inputs)

    df_def, all_techs, all_carriers = preprocess_definitions(
        inputs["technology_carrier_definitions"]
    )

    df_cap, all_tech_years = preprocess_installed_capacity(
        inputs["installed_capacity"], all_techs, config.year
    )

    df_vol_profile, df_vol_constraints = preprocess_annual_energy_volumes(
        inputs["annual_energy_volumes"], all_carriers, config.year
    )

    df_pot = preprocess_capacity_addition_potentials(
        inputs["capacity_addition_potentials"], all_carriers, config.year
    )

    df_tech, df_fuel, df_co2 = preprocess_tech_and_fuel_data(
        inputs["technology_data"], inputs["fuel_data"], all_tech_years, config.year
    )

    inputs["technology_carrier_definitions"] = df_def
    inputs["technology_data"] = df_tech
    inputs["fuel_data"] = df_fuel
    inputs["co2_cost"] = df_co2
    inputs["installed_capacity"] = df_cap
    inputs["annual_energy_volumes_profiles"] = df_vol_profile
    inputs["annual_energy_volumes_constraints"] = df_vol_constraints
    inputs["capacity_addition_potentials"] = df_pot
    del inputs["annual_energy_volumes"]

    return inputs
