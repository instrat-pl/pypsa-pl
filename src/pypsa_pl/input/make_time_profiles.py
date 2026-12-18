import logging
from pathlib import Path

import numpy as np
import pandas as pd

from pypsa_pl.config import SimulationConfig
from pypsa_pl.define_time_dependent_attributes import BEV_ELECTRICITY_DEMAND_CARRIER_IS

logger = logging.getLogger(__name__)


def get_profile_filepath(config: SimulationConfig, filename: str) -> Path:
    return (
        config.inputs_dynamic_dir
        / config.timeseries
        / str(config.weather_year)
        / filename
    )


def set_snapshot_index(config: SimulationConfig, df: pd.DataFrame) -> pd.DataFrame:
    if "snapshot" not in df.columns:
        raise pd.errors.InvalidColumnName(
            "Dynamic input dataframe must contain 'snapshot' column"
        )

    df["snapshot"] = df["snapshot"].str.replace(
        str(config.weather_year), str(config.year)
    )
    df["snapshot"] = pd.to_datetime(df["snapshot"])
    df = df.set_index("snapshot")
    return df


def make_constant_load_profile(
    df: pd.DataFrame, snapshots: pd.DatetimeIndex, _
) -> pd.DataFrame:
    """
    Create load profiles for components with constant load profile
    df = dataframe with capacity units in rows and their attributes in columns
    required attribute: p_set
    df_t = dataframe with snapshots in rows and capacity unit names in columns
    """
    df_cap = df[["name", "p_set"]]
    df_t = df_cap.copy()
    df_t[snapshots] = df_t["p_set"].values[:, np.newaxis]
    df_t = df_t.drop(columns="p_set").set_index("name").transpose()
    return df_t


def make_constant_per_unit_load_profile(
    df: pd.DataFrame, snapshots: pd.DatetimeIndex, _
) -> pd.DataFrame:
    """
    Create load profiles for components with constant per unit load profile
    df = dataframe with capacity units in rows and their attributes in columns
    required attribute: p_set_pu
    df_t = dataframe with snapshots in rows and capacity unit names in columns
    """
    df_cap = df[["name", "p_set_pu"]]
    df_t = df_cap.copy()
    df_t[snapshots] = df_t["p_set_pu"].values[:, np.newaxis]
    df_t = df_t.drop(columns="p_set_pu").set_index("name").transpose()
    return df_t


def make_load_profile(
    config: SimulationConfig,
    df: pd.DataFrame,
    snapshots: pd.DatetimeIndex,
) -> pd.DataFrame:
    """
    Create load profiles for components with p_set_annual defined (i.e.
    profile-following annual energy volumes)
    Match capacities and time profiles on location and carrier
    df = dataframe with capacity units in rows and their attributes in columns
    required attribute: p_set_annual
    df_t = dataframe with snapshots in rows and capacity unit names in columns
    """

    # Keep only relevant columns in capacity data
    df_cap = df[["name", "location", "carrier", "p_set_annual"]]

    # Read and concatenate profiles for all carriers in the capacity data
    def read_and_process_profiles(carrier):
        filename = f"load_profile;carrier={carrier};year={config.weather_year}.csv"
        try:
            df_t = pd.read_csv(get_profile_filepath(config, filename))
            # Set snapshot index
            df_t = set_snapshot_index(
                config,
                df_t,
            ).loc[snapshots]
            # Normalize profile to have mean of 1 (i.e. be a per unit profile)
            df_t /= df_t.mean()
        except FileNotFoundError:
            # Fall back to a constant (flat) profile with mean = 1
            locations = df_cap.loc[df_cap["carrier"] == carrier, "location"].unique()
            df_t = pd.DataFrame(1.0, index=snapshots, columns=locations)
            df_t.index.name = "snapshot"
            logger.info(
                f"No load profile file found for carrier '{carrier}'. Assuming a constant (flat) profile."
            )
        # Transpose and assign carrier to facilitate merging with capacity data
        df_t = df_t.transpose().reset_index(names="location").assign(carrier=carrier)
        return df_t

    carriers_unique = df_cap["carrier"].drop_duplicates()
    df_t = pd.concat(
        [read_and_process_profiles(carrier) for carrier in carriers_unique],
        ignore_index=True,
    )

    # Merge capacity data with profiles based on location and carrier
    df_t = df_cap.merge(df_t, on=["location", "carrier"], how="inner").drop(
        columns=["location", "carrier"]
    )

    # Multiply the load profile by p_set_annual (i.e. the average load in MW)
    df_t[snapshots] *= df_t["p_set_annual"].values[:, np.newaxis]
    df_t = df_t.drop(columns="p_set_annual")

    # Convert to expected output format with snapshots in rows and capacity unit names
    # in columns
    df_t = df_t.set_index("name").transpose()

    return df_t


def make_price_profile(
    config: SimulationConfig,
    df: pd.DataFrame,
    snapshots: pd.DatetimeIndex,
) -> pd.DataFrame:
    """
    Create price profiles for purchase and sales components
    Match capacities and time profiles on location and carrier
    df = dataframe with capacity units in rows and their attributes in columns
    df_t = dataframe with snapshots in rows and capacity unit names in columns
    """

    # Keep only relevant columns in capacity data
    df_cap = df[["name", "location", "carrier", "sign"]]

    # Read and concatenate profiles for all carriers in the capacity data
    def read_and_process_profiles(carrier):
        filename = f"price_profile;carrier={carrier};year={config.weather_year}.csv"
        df_t = pd.read_csv(get_profile_filepath(config, filename))
        # Set snapshot index
        df_t = set_snapshot_index(config, df_t).loc[snapshots]
        # Transpose and assign carrier to facilitate merging with capacity data
        df_t = df_t.transpose().reset_index(names="location").assign(carrier=carrier)
        return df_t

    carriers_unique = df_cap["carrier"].drop_duplicates()
    df_t = pd.concat(
        [read_and_process_profiles(carrier) for carrier in carriers_unique],
        ignore_index=True,
    )

    # Merge capacity data with profiles based on location and carrier
    df_t = df_cap.merge(df_t, on=["location", "carrier"], how="inner").drop(
        columns=["location", "carrier"]
    )

    # Multiply the prices by sign (+1 for purchase, -1 for sales)
    df_t[snapshots] *= df_t["sign"].values[:, np.newaxis]
    df_t = df_t.drop(columns="sign")

    # Convert to expected output format with snapshots in rows and capacity unit names
    # in columns
    df_t = df_t.set_index("name").transpose()

    return df_t


def make_district_heating_load_profile(
    config: SimulationConfig,
    df: pd.DataFrame,
    snapshots: pd.DatetimeIndex,
) -> pd.DataFrame:
    """
    Create space-heating driven load profile for district heat demand components
    The share of constant load (baseload) is controlled by param
    share_constant_district_heating_demand
    Match capacities and time profiles on location
    df = dataframe with capacity units in rows and their attributes in columns
    required attribute: p_set_annual
    df_t = dataframe with snapshots in rows and capacity unit names in columns
    """

    # Keep only relevant columns in capacity data
    df_cap = df[["name", "location", "p_set_annual"]]

    # Read and process space heating demand profiles
    filename = (
        f"load_profile;carrier=space heating demand;year={config.weather_year}.csv"
    )
    df_t = pd.read_csv(get_profile_filepath(config, filename))
    df_t = set_snapshot_index(
        config,
        df_t,
    ).loc[snapshots]

    # Add constant load component to the space heating demand profile
    df_t = (
        config.share_constant_district_heating_demand
        + (1 - config.share_constant_district_heating_demand) * df_t / df_t.mean()
    )

    # Transpose and assign location to facilitate merging with capacity data
    df_t = df_t.transpose().reset_index(names="location")
    df_t = df_cap.merge(df_t, on="location", how="inner").drop(columns="location")

    # Multiply the load profile by p_set_annual (i.e. the average load in MW)
    df_t[snapshots] *= df_t["p_set_annual"].values[:, np.newaxis]
    df_t = df_t.drop(columns="p_set_annual")

    # Convert to expected output format with snapshots in rows and capacity unit names
    # in columns
    df_t = df_t.set_index("name").transpose()
    return df_t


def make_chp_min_output_pu_profile(
    config: SimulationConfig,
    df: pd.DataFrame,
    snapshots: pd.DatetimeIndex,
) -> pd.DataFrame:
    """
    Create space-heating driven p_min_pu profile for CHP components
    The share of constant load (baseload) is controlled by param
    share_constant_district_heating_demand
    Match capacities and time profiles on location
    df = dataframe with capacity units in rows and their attributes in columns
    df_t = dataframe with snapshots in rows and capacity unit names in columns
    """

    # Keep only relevant columns in capacity data
    df_cap = df[["name", "location"]]
    filename = (
        f"load_profile;carrier=space heating demand;year={config.weather_year}.csv"
    )
    # Read and process space heating demand profiles
    df_t = pd.read_csv(get_profile_filepath(config, filename))
    df_t = set_snapshot_index(
        config,
        df_t,
    ).loc[snapshots]

    # Add constant load component to the space heating demand profile
    df_t = (
        config.share_constant_district_heating_demand
        + (1 - config.share_constant_district_heating_demand) * df_t / df_t.mean()
    )

    # Transpose and assign location to facilitate merging with capacity data
    df_t = df_t.transpose().reset_index(names="location")
    df_t = df_cap.merge(df_t, on="location", how="inner").drop(columns="location")

    # Multiply the profile by the assumed annual p_min_pu
    p_min_pu_annual = config.p_min_pu_annual_chp
    df_t[snapshots] *= p_min_pu_annual

    # Make sure the resulting p_min_pu profile does not exceed p_max_pu
    df_t[snapshots] = df_t[snapshots].clip(upper=df["p_max_pu"], axis=0)

    # Check the actual annual p_min_pu resulting from this normalization and print
    # warning if it is different from the assumed one
    p_min_pu_annual_after_normalization = df_t[snapshots].mean().mean()
    if not np.isclose(p_min_pu_annual_after_normalization, p_min_pu_annual, rtol=0.001):
        logger.warning(
            f"Adopted p_min_pu_annual for CHP units ({p_min_pu_annual_after_normalization:.3f}) differs from p_min_pu_annual_chp parameter ({p_min_pu_annual:.3f}). Reduce p_min_pu_annual_chp or increase share_constant_district_heating_demand to achieve the desired p_min_pu_annual_chp."
        )

    # Convert to expected output format with snapshots in rows and capacity unit names
    # in columns
    df_t = df_t.set_index("name").transpose()
    return df_t


def modify_vres_availability_profile(
    profile, annual_availability_factor=None, annual_correction_factor=None
):
    """Modify a vRES availability profile by a fixed annual correction factor (a) or to
    match a target annual availability factor (ACF), preserving the profile shape within
    [0, 1] bounds.

    cf --> cf * f(cf), where f(cf) = a + (1 - a) * (2 * cf - 1)
    """
    assert (annual_availability_factor is None) or (annual_correction_factor is None)

    x = np.mean(profile, axis=0)
    y = np.mean(profile * (2 * profile - 1), axis=0)

    if annual_correction_factor is not None:
        annual_availability_factor = annual_correction_factor * x

    a = (annual_availability_factor - y) / (x - y)
    profile = profile * (a + (1 - a) * (2 * profile - 1))

    assert np.all(np.abs(np.mean(profile, axis=0) - annual_availability_factor) < 1e-5)

    return profile


def make_vres_availability_profile(
    config: SimulationConfig,
    df: pd.DataFrame,
    snapshots: pd.DatetimeIndex,
) -> pd.DataFrame:
    """
    Create availability profiles for vRES components
    Match capacities and time profiles on location, tech and tech year
    If no tech-year-specific profile is available, the profile with non-specified tech
    year is used
    df = dataframe with capacity units in rows and their attributes in columns
    optional attribute: availability_correction_factor
    df_t = dataframe with snapshots in rows and capacity unit names in columns
    """

    # Keep only relevant columns in capacity data
    df_cap = df[
        df.columns.intersection(
            [
                "name",
                "location",
                "tech",
                "tech_year",
                "availability_correction_factor",
            ]
        )
    ]
    # If availability_correction_factor is not provided, assume it is 1 (i.e. no
    # correction)
    if "availability_correction_factor" not in df.columns:
        df_cap["availability_correction_factor"] = 1.0

    # PV was above 12% for 2012
    df_cap.loc[
        df_cap["tech"].str.startswith("solar"), "availability_correction_factor"
    ] = 0.95

    # Read and concatenate profiles for all tech and tech year combinations in the
    # capacity data
    def read_and_process_profiles(tech, tech_year):
        # First try with tech_year
        filename = f"availability_profile;tech={tech};tech_year={tech_year};year={config.weather_year}.csv"
        filepath = get_profile_filepath(config, filename)
        try:
            # For most sources there is no tech_year specific profile. So exception is
            # rather a norm here, probably logic here needs some simplification
            df_t = pd.read_csv(filepath)
        except FileNotFoundError:
            # if failed, use without tech_year
            filename = (
                f"availability_profile;tech={tech};year={config.weather_year}.csv"
            )
            filepath = get_profile_filepath(config, filename)
            df_t = pd.read_csv(filepath)
        # Set snapshot index
        df_t = set_snapshot_index(
            config,
            df_t,
        ).loc[snapshots]
        logger.info(
            f"Loaded availability profile {tech} (tech year {tech_year}). Capacity factor: {(df_t['PL'].mean()):.2%}"
        )
        # Transpose and assign tech and tech year to facilitate merging with capacity
        # data
        df_t = (
            df_t.transpose()
            .reset_index(names="location")
            .assign(tech=tech, tech_year=tech_year)
        )
        return df_t

    tech_and_tech_years_unique = df_cap[["tech", "tech_year"]].drop_duplicates()
    df_t = pd.concat(
        [
            read_and_process_profiles(tech, tech_year)
            for tech, tech_year in tech_and_tech_years_unique.itertuples(index=False)
        ],
        ignore_index=True,
    )

    # Merge capacity data with profiles based on location, technology and tech year
    df_t = df_cap.merge(df_t, on=["location", "tech", "tech_year"], how="inner").drop(
        columns=["location", "tech", "tech_year"]
    )

    # Modify availability profiles s.t. they match the assumed annual availability
    # factors
    df_t.loc[:, snapshots] = modify_vres_availability_profile(
        df_t.loc[:, snapshots].values.transpose(),
        annual_correction_factor=df_t.loc[:, "availability_correction_factor"].values,
    ).transpose()
    df_t = df_t.drop(columns="availability_correction_factor")

    # Convert to expected output format with snapshots in rows and capacity unit names
    # in columns
    df_t = df_t.set_index("name").transpose()
    return df_t


def make_efficiency_profile(
    config: SimulationConfig,
    df: pd.DataFrame,
    snapshots: pd.DatetimeIndex,
) -> pd.DataFrame:
    """
    Create efficiency profiles for components with time-dependent efficiency
    Match capacities and time profiles on location and tech
    df = dataframe with capacity units in rows and their attributes in columns
    df_t = dataframe with snapshots in rows and capacity unit names in columns
    """

    # Keep only relevant columns in capacity data
    df_cap = df[["name", "location", "tech"]]

    # Read and concatenate profiles for all technologies in the capacity data
    def read_and_process_profiles(tech):
        filename = f"efficiency_profile;tech={tech};year={config.weather_year}.csv"
        df_t = pd.read_csv(get_profile_filepath(config, filename))
        # Set snapshot index
        df_t = set_snapshot_index(
            config,
            df_t,
        ).loc[snapshots]
        # Transpose and assign tech to facilitate merging with capacity data
        df_t = df_t.transpose().reset_index(names="location").assign(tech=tech)
        return df_t

    techs_unique = df_cap["tech"].drop_duplicates()
    df_t = pd.concat(
        [read_and_process_profiles(tech) for tech in techs_unique],
        ignore_index=True,
    )

    # Merge capacity data with profiles based on location and tech
    df_t = df_cap.merge(df_t, on=["location", "tech"], how="inner").drop(
        columns=["location", "tech"]
    )

    # Convert to expected output format with snapshots in rows and capacity unit names
    # in columns
    df_t = df_t.set_index("name").transpose()
    return df_t


def make_heat_pump_max_output_pu_profile(
    config: SimulationConfig,
    df: pd.DataFrame,
    snapshots: pd.DatetimeIndex,
) -> pd.DataFrame:
    """
    Create COP-driven p_max_pu profiles for heat pump components
    Match capacities and time profiles on location and tech
    df = dataframe with capacity units in rows and their attributes in columns
    required attribute: efficiency (= nominal COP)
    df_t = dataframe with snapshots in rows and capacity unit names in columns
    """

    # Keep only relevant columns in capacity data
    df_cap = df[["name", "location", "tech", "efficiency"]]

    # Read and concatenate COP profiles for all heat pump techs in the capacity data
    def read_and_process_profiles(tech):
        filename = f"efficiency_profile;tech={tech};year={config.weather_year}.csv"
        df_t = pd.read_csv(get_profile_filepath(config, filename))
        # Set snapshot index
        df_t = set_snapshot_index(
            config,
            df_t,
        ).loc[snapshots]
        # Transpose and assign tech to facilitate merging with capacity data
        df_t = df_t.transpose().reset_index(names="location").assign(tech=tech)
        return df_t

    techs_unique = df_cap["tech"].drop_duplicates()
    df_t = pd.concat(
        [read_and_process_profiles(tech) for tech in techs_unique],
        ignore_index=True,
    )

    # Merge capacity data with profiles based on location and tech
    df_t = df_cap.merge(df_t, on=["location", "tech"], how="inner").drop(
        columns=["location", "tech"]
    )

    # Divide the actual hourly COP by the nominal COP to obtain p_max_pu
    df_t[snapshots] /= df_t["efficiency"].values[:, np.newaxis]
    # p_max_pu is limited to 1
    df_t[snapshots] = df_t[snapshots].clip(upper=1)
    df_t = df_t.drop(columns="efficiency")

    # Convert to expected output format with snapshots in rows and capacity unit names
    # in columns
    df_t = df_t.set_index("name").transpose()
    return df_t


def make_bev_charger_max_output_pu_profile(
    config: SimulationConfig,
    df: pd.DataFrame,
    snapshots: pd.DatetimeIndex,
) -> pd.DataFrame:
    """
    Create traffic-driven p_max_pu profiles for BEV charger components
    Method based on PyPSA-Eur approach
    https://github.com/PyPSA/pypsa-eur/blob/v0.11.0/scripts/build_transport_demand.py#L120
    Match capacities and time profiles on location
    df = dataframe with capacity units in rows and their attributes in columns
    df_t = dataframe with snapshots in rows and capacity unit names in columns
    """

    # Keep only relevant columns in capacity data
    df_cap = df[["name", "location"]]

    # Read and process BEV electricity demand profiles (proxy for road traffic)
    filename = f"load_profile;carrier={BEV_ELECTRICITY_DEMAND_CARRIER_IS};year={config.weather_year}.csv"
    df_t = pd.read_csv(get_profile_filepath(config, filename))
    df_t = set_snapshot_index(
        config,
        df_t,
    ).loc[snapshots]
    df_t = df_t.transpose().reset_index(names="location")

    # Merge capacity data with profiles based on location
    df_t = df_cap.merge(df_t, on="location", how="inner").drop(columns="location")

    # Transform the (proxy) traffic profile to generate BEV charger availability profile
    # Defaults: do not limit availability
    traffic_min = df_t[snapshots].min(axis=1).values[:, np.newaxis]
    traffic_mean = df_t[snapshots].mean(axis=1).values[:, np.newaxis]
    df_t[snapshots] = config.bev_availability_max - (
        config.bev_availability_max - config.bev_availability_mean
    ) * (df_t[snapshots] - traffic_min) / (traffic_mean - traffic_min)
    # Ensure the resulting availability profile is between 0 and 1
    df_t[snapshots] = df_t[snapshots].clip(0, 1)

    # Convert to expected output format with snapshots in rows and capacity unit names
    # in columns
    df_t = df_t.set_index("name").transpose()
    return df_t


def make_bev_battery_max_soc_profile(
    config: SimulationConfig,
    df: pd.DataFrame,
    snapshots: pd.DatetimeIndex,
) -> pd.DataFrame:
    """
    Calculate maximum state of charge (e_max_pu) profiles for BEV battery storage
    components
    Based on normalized (inflexible) charging and discharging profiles
    df = dataframe with capacity units in rows and their attributes in columns
    required attributes: parent_tech, parent_ratio, demand_per_vehicle
    df_t = dataframe with snapshots in rows and capacity unit names in columns
    """
    df_cap = df[
        ["name", "location", "parent_tech", "parent_ratio", "demand_per_vehicle"]
    ]

    # (A) Read and concatenate inflexible charging profiles for all parent techs in the
    # capacity data
    def read_and_process_profiles(parent_tech):
        filename = f"inflexible_charging_profile;parent_tech={parent_tech};year={config.weather_year}.csv"
        df_t = pd.read_csv(get_profile_filepath(config, filename))
        # Set snapshot index
        df_t = set_snapshot_index(
            config,
            df_t,
        ).loc[snapshots]
        # Transpose and assign parent_tech to facilitate merging with capacity data
        df_t = (
            df_t.transpose()
            .reset_index(names="location")
            .assign(parent_tech=parent_tech)
        )
        return df_t

    parent_techs_unique = df_cap["parent_tech"].drop_duplicates()
    df_t_charge = pd.concat(
        [read_and_process_profiles(parent_tech) for parent_tech in parent_techs_unique],
        ignore_index=True,
    )

    # Merge capacity data with charging profiles based on location and parent_tech
    df_t_charge = (
        df_cap[["name", "location", "parent_tech"]]
        .merge(df_t_charge, on=["location", "parent_tech"], how="inner")
        .drop(columns=["location", "parent_tech"])
    )

    # (B) Read and process BEV electricity demand (i.e. discharging) profiles
    filename = f"load_profile;carrier={BEV_ELECTRICITY_DEMAND_CARRIER_IS};year={config.weather_year}.csv"
    df_t_discharge = pd.read_csv(get_profile_filepath(config, filename))
    df_t_discharge = set_snapshot_index(config, df_t_discharge).loc[snapshots]
    df_t_discharge = df_t_discharge.transpose().reset_index(names="location")

    # Merge capacity data with discharging profiles based on location
    df_t_discharge = (
        df_cap[["name", "location"]]
        .merge(df_t_discharge, on="location", how="inner")
        .drop(columns=["location"])
    )

    # (1) We assume the following relation for the state of charge of the BEV battery
    # (dt = 1h):
    # (see storage consistency equation https://docs.pypsa.org/v1.2.1/user-guide/optimization/storage/#stores)
    #   e(t) - e(t-1) = p_charge(t) - p_discharge(t)
    # (2) Both p_charge(t) and p_discharge(t) summed over snapshots t should equal the
    # assumed annual electricity demand of BEVs (because of the cyclicity condition for
    # e):
    #   p_charge(t) = charge_profile(t) * annual_BEV_electricity_demand / 8760
    #   p_discharge(t) = discharge_profile(t) * annual_BEV_electricity_demand / 8760
    # (3) Hence, the change in state of charge per unit of battery capacity
    # (e_pu = e / e_nom):
    #   e_pu(t) - e_pu(t-1) = (charge_profile(t) - discharge_profile(t))
    #   * annual_BEV_electricity_demand / (8760 * e_nom)
    # (4) The ratio of annual BEV electricity demand to battery capacity e_nom is
    # determined by the assumed parent ratios:
    #   e_nom = BEV number * parent_ratio[BEV battery]
    #   annual_BEV_electricity_demand = BEV number
    #   * parent_ratio[BEV electricity demand]
    # (5) Combining the above, we get:
    #   e_pu(t) - e_pu(t-1) = A * (charge_profile(t) - discharge_profile(t))
    #   A = parent_ratio[BEV electricity demand] / parent_ratio[BEV battery] / 8760
    # (6) Finally, we can calculate e_pu(t) by calculating a cumulative sum over
    # snapshots, and fixing the constant term by the condition on the maximum e_pu over
    # the year:
    #   e_pu(t) = A * sum_{t' <= t} (charge_profile(t') - discharge_profile(t')) + const
    #   max_t e_pu(t) = soc_max

    # Set index to name to facilitate the subsequent calculations
    df_t_charge = df_t_charge.set_index("name")
    df_t_discharge = df_t_discharge.set_index("name")

    # Normalize both profiles to have mean of 1
    df_t_charge /= df_t_charge.mean(axis=1).values[:, np.newaxis]
    df_t_discharge /= df_t_discharge.mean(axis=1).values[:, np.newaxis]

    # Calculate net cumulative charging
    df_t = (df_t_charge - df_t_discharge).cumsum(axis=1)

    # Reset index to name to facilitate subsequent merging with capacity data
    df_t = df_t.reset_index(names="name")

    # Calculate the A coefficient from capacity data
    df_cap["A"] = df_cap["demand_per_vehicle"] / df_cap["parent_ratio"] / 8760
    df_t = df_t.merge(df_cap[["name", "A"]], on="name", how="inner")

    # Multiply the net cumulative charging by the A coefficient to obtain the state of
    # charge profile up to a constant term
    df_t[snapshots] = df_t["A"].values[:, np.newaxis] * df_t[snapshots]
    df_t = df_t.drop(columns="A")

    # Normalize the profile such that the maximum state of charge equals the assumed
    # soc_max
    df_t[snapshots] += (
        config.bev_battery_max_soc - df_t[snapshots].max(axis=1)
    ).values[:, np.newaxis]

    # Convert to expected output format with snapshots in rows and capacity unit names
    # in columns
    df_t = df_t.set_index("name").transpose()

    return df_t


def make_bev_battery_min_soc_profile(
    config: SimulationConfig,
    df: pd.DataFrame,
    snapshots: pd.DatetimeIndex,
) -> pd.DataFrame:
    """
    Calculate minimum state of charge (e_min_pu) profiles for BEV battery storage
    components
    Based on the assumed flexibility potential profile of BEV battery state of charge
    Method inspired by Muessel et al. 2023 (https://doi.org/10.1016/j.isci.2023.107816)
    df = dataframe with capacity units in rows and their attributes in columns
    required attributes: parent_tech, parent_ratio, demand_per_vehicle,
    flex_potential_per_vehicle
    df_t = dataframe with snapshots in rows and capacity unit names in columns
    """

    # (A) Generate maximum state of charge profile (e_max_pu_t)
    df_t_max = make_bev_battery_max_soc_profile(config, df, snapshots)

    # (B) Generate flexibility profile (e_flex_pu_t, s.t. e_min_pu_t = e_max_pu_t
    # - e_flex_pu_t)

    # Keep only relevant columns in capacity data
    df_cap = df[["name", "location", "parent_ratio", "flex_potential_per_vehicle"]]

    # Read and process BEV electricity demand profiles (assumed to be in relation with
    # flexibility potential profiles)
    # Note: the same file is also read inside make_bev_battery_max_soc_profile (for the
    # discharge profile)
    filename = f"load_profile;carrier={BEV_ELECTRICITY_DEMAND_CARRIER_IS};year={config.weather_year}.csv"
    df_t_flex = pd.read_csv(get_profile_filepath(config, filename))
    df_t_flex = set_snapshot_index(config, df_t_flex).loc[snapshots]
    df_t_flex = df_t_flex.transpose().reset_index(names="location")

    # Merge capacity data with profiles based on location
    df_t_flex = df_cap.merge(df_t_flex, on="location", how="inner").drop(
        columns="location"
    )

    # "flex_potential_per_vehicle" is the assumed mean flexibility potential per BEV in
    # kWh
    # Convert it to per unit of battery capacity (battery capacity per vehicle in kWh
    # = parent ratio)
    df_t_flex["e_flex_pu_mean"] = (
        df_t_flex["flex_potential_per_vehicle"] / df_t_flex["parent_ratio"]
    )
    df_t_flex = df_t_flex.drop(columns=["parent_ratio", "flex_potential_per_vehicle"])

    # The ratio of mean to max flexibility is assumed to be globally fixed and is
    # specified by the user
    # Default ratio (1.33) stems from Muessel et al. 2023 (https://doi.org/10.1016/j.isci.2023.107816)
    # It was based on daily variability, while here it is applied to annual means
    df_t_flex["e_flex_pu_max"] = (
        config.bev_flex_potential_max_to_mean_ratio * df_t_flex["e_flex_pu_mean"]
    )

    # Calculate e_flex_pu_t assuming it is related to BEV battery consumption
    # i.e. the higher the consumption, the lower the flexibility
    demand_min = df_t_flex[snapshots].min(axis=1).values[:, np.newaxis]
    demand_mean = df_t_flex[snapshots].mean(axis=1).values[:, np.newaxis]
    e_flex_pu_mean = df_t_flex["e_flex_pu_mean"].values[:, np.newaxis]
    e_flex_pu_max = df_t_flex["e_flex_pu_max"].values[:, np.newaxis]

    df_t_flex[snapshots] = e_flex_pu_max - (e_flex_pu_max - e_flex_pu_mean) * (
        df_t_flex[snapshots] - demand_min
    ) / (demand_mean - demand_min)

    df_t_flex = df_t_flex.drop(columns=["e_flex_pu_mean", "e_flex_pu_max"])

    # Convert to expected output format with snapshots in rows and capacity unit names
    # in columns
    df_t_flex = df_t_flex.set_index("name").transpose()

    # (C) Generate minimum state of charge profile (e_p_min_pu_t = e_p_max_pu_t -
    # e_flex_pu_t)
    df_t = df_t_max - df_t_flex

    # Ensure the resulting e_min_pu profile is between 0 and 1
    df_t = df_t.clip(0, 1)

    return df_t


MAKE_TIME_PROFILE_FUNCS = {
    "constant load profile": make_constant_load_profile,
    "constant per unit load profile": make_constant_per_unit_load_profile,
    "carrier-specific load profile": make_load_profile,
    "carrier-specific price profile": make_price_profile,
    "district heating load profile": make_district_heating_load_profile,
    "CHP min output pu profile": make_chp_min_output_pu_profile,
    "tech- and tech year-specific availability profile": make_vres_availability_profile,
    "tech-specific efficiency profile": make_efficiency_profile,
    "tech-specific heat pump max output pu profile": make_heat_pump_max_output_pu_profile,
    "BEV charger max output pu profile": make_bev_charger_max_output_pu_profile,
    "parent tech-specific BEV battery min SOC profile": make_bev_battery_min_soc_profile,
    "parent tech-specific BEV battery max SOC profile": make_bev_battery_max_soc_profile,
}


def get_make_time_profile_func(profile_type):
    if profile_type not in MAKE_TIME_PROFILE_FUNCS:
        raise NotImplementedError(f"Profile type '{profile_type}' is not recognized.")
    return MAKE_TIME_PROFILE_FUNCS[profile_type]
