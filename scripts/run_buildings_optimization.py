import os

import pandas as pd

from pypsa_pl.build_network import build_network
from pypsa_pl.config import SimulationConfig, configure_environment
from pypsa_pl.output.containers import NetworkOutput
from pypsa_pl.output.report import REPORT
from pypsa_pl.output.study import Study, StudyConfig
from pypsa_pl.run_simulation import run_simulation

# Set to False to reuse the cached study (complete_study.pickle) if it exists
RERUN_SIMULATION = True


base_config = SimulationConfig(
    scenario_name="buildings_reference",
    year=2025,
    # Input data - static
    technology_carrier_definitions=["buildings"],
    technology_data="instrat_2026",
    fuel_data="instrat_2026",
    installed_capacity=["historical"],
    annual_energy_volumes=["historical"],
    capacity_addition_potentials=["instrat_projection"],
    # Input data - dynamic (time series)
    timeseries="mini",
    weather_year=2025,
    # CO2 emissions constraint
    co2_emissions=None,
    # Other assumptions
    default_discount_rate=0.045,
    # set is true by default, but should be explicit.
    use_multi_investment_periods=True,
    use_capacity_constraints_on_carriers=False,
    investment_technologies=[],
    retirement_technologies=[],
    reoptimize_with_fixed_capacities=False,
    # Custom constraint on minimum synchronous generation
    p_min_synchronous=0,  # MW
    # Custom district heating constraint
    share_constant_district_heating_demand=0.3,
    p_min_pu_annual_chp=0.25,
    # Solver
    solver="highs",
    solver_tolerance=1e-6,
    solver_extra_options={},
)


def custom_input_operation(
    config: SimulationConfig, inputs: dict[str, pd.DataFrame]
) -> dict[str, pd.DataFrame]:
    return inputs


def patch_config(base_config: SimulationConfig, scenario_name: str) -> SimulationConfig:
    config = base_config.model_copy()
    config.scenario_name = scenario_name
    return config


def patch_default_report():
    """Modify the default REPORT, according to custom needs.

    Returns:
        updated REPORT
    """

    custom_report = {}
    for output_type, output_def in REPORT.items():
        if output_type in [
            NetworkOutput.ELECTRICITY_INSTALLED_CAPACITY,
            NetworkOutput.ANNUAL_ELECTRICITY_DEMAND,
            NetworkOutput.ANNUAL_ELECTRICITY_GENERATION,
            NetworkOutput.ELECTRICITY_BALANCE_AT_PEAK_TOTAL_LOAD_HOURS,
            NetworkOutput.HOURLY_ELECTRICITY,
            NetworkOutput.ANNUAL_COST,
            NetworkOutput.ANNUAL_COST_BY_TYPE,
        ]:
            custom_report[output_type] = output_def

    return custom_report


if __name__ == "__main__":
    configure_environment()

    scenario_name = base_config.scenario_name

    # Set up and run simulation
    config = patch_config(base_config, scenario_name)

    # Outputs go to $STUDY_OUTPUT_ROOT if set, otherwise to data/outputs_reduced
    study_config = StudyConfig(
        study_name=config.scenario_name,
        output_root=(
            None if os.getenv("STUDY_OUTPUT_ROOT") else config.outputs_reduced_dir
        ),
    )

    # Reuse cached study unless a rerun is requested (or no cache exists)
    study = (
        None
        if RERUN_SIMULATION
        else Study.from_pickle(
            study_config.output_dir / study_config.full_study_pickle_filename
        )
    )
    if study is None:
        study = Study(study_config)
        network = build_network(config, custom_input_operation=custom_input_operation)
        network = run_simulation(network, config)
        study.add_network(network, config)
        study.to_pickle()

    study.save_outputs(report=patch_default_report())
