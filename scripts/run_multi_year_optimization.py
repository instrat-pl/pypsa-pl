import os
from dataclasses import replace

from pypsa_pl.build_network import build_network
from pypsa_pl.config import SimulationConfig, configure_environment
from pypsa_pl.output.containers import NetworkOutput
from pypsa_pl.output.plot.config import LabelSpec
from pypsa_pl.output.report import REPORT
from pypsa_pl.output.study import Study, StudyConfig
from pypsa_pl.run_simulation import run_simulation
from pypsa_pl.override_capacities import copy_optimized_capacities


def patch_default_report():
    """Modify the default REPORT, according to custom needs.

    Returns:
        updated REPORT
    """
    other = "other demand"
    carrier_groups = {
        "solar PV small": "solar PV",
        "solar PV utility": "solar PV",
        "battery small dispatch": "battery dispatch",
        "battery utility dispatch": "battery dispatch",
        "battery small charge": "battery charge",
        "battery utility charge": "battery charge",
        "electric boiler small backup": other,
        "heat pump small": other,
        "electrolyser": other,
        "heat storage small dispatch": other,
        "electric boiler utility": "electric district heating",
        "heat pump utility": "electric district heating",
        "electricity demand buildings": "electricity demand",
        "electricity demand HMV": "electricity demand",
        "electricity demand LV": "electricity demand",
        "natural gas power CCGT": "natural gas power",
        "natural gas power OCGT": "natural gas power",
        "distribution EHV-HMV": "distribution",
        "distribution HMV-LV": "distribution",
        "other renewable power": "other power",
    }
    general_patch = {
        # "figsize": (20, 6),
        # "category_groups": carrier_groups,
        "labels": LabelSpec(threshold=2.5),
        "xticks_rotation": 90,
        # "gap_every": 4,
    }
    hourly_electricity_patch = {
        # figsize for single sub-plot, multiplied by number of scenarios
        "figsize": (8, 2),
        "category_groups": carrier_groups,
        # use scenario to split data into sub-plots
        "facet": "scenario",
    }
    custom_report = {}
    for output_type, output_def in REPORT.items():
        if output_type == NetworkOutput.HOURLY_ELECTRICITY:
            custom_report[output_type] = replace(
                output_def,
                spec=output_def.spec.model_copy(update=hourly_electricity_patch),
            )
        else:
            custom_report[output_type] = replace(
                output_def, spec=output_def.spec.model_copy(update=general_patch)
            )
    return custom_report


base_config = SimulationConfig(
    scenario_name="WA_opt",
    year=2025,
    # Input data - static
    technology_carrier_definitions=[
        "power grid",
        "district heating",
        "buildings",
        "industry",
    ],
    technology_data="instrat_2026",
    fuel_data="instrat_2026",
    installed_capacity=["WA", "coal_opt"],
    annual_energy_volumes=["PSE"],
    capacity_addition_potentials=["instrat_projection"],
    # Input data - dynamic (time series)
    timeseries="mini",
    weather_year=2012,
    # CO2 emissions constraint
    co2_emissions=None,
    # Other assumptions
    default_discount_rate=0.045,
    # use_multi_investment_periods is true by default, but should be explicit.
    use_multi_investment_periods=True,
    use_capacity_constraints_on_carriers=False,
    investment_technologies=[
        "distribution EHV-HMV",
        "distribution HMV-LV",
        ### NATURAL GAS
        "natural gas CHP CCGT",
        "natural gas CHP engine",
        "natural gas boiler utility",
        "natural gas power CCGT",
        "natural gas power OCGT",
        ### RES
        "wind onshore",
        "wind offshore",
        "solar PV small",
        "solar PV utility",
    ],
    retirement_technologies=[
        "lignite power non-SC",
        "lignite power SC",
        "hard coal power non-SC",
        "hard coal power SC",
        "hard coal CHP",
        "hard coal boiler utility",
    ],
    reoptimize_with_fixed_capacities=False,
    # Custom constraint on minimum synchronous generation
    p_min_synchronous=5000,  # MW
    # Custom district heating constraint
    share_constant_district_heating_demand=0.3,
    p_min_pu_annual_chp=0.25,
    # Solver
    solver="highs",
    solver_tolerance=1e-5,
    solver_extra_options={},
)


if __name__ == "__main__":
    configure_environment()
    study_config = StudyConfig(
        study_name="Instrat_multi_year",
        output_root=(
            None if os.getenv("STUDY_OUTPUT_ROOT") else base_config.outputs_reduced_dir
        ),
    )
    study = Study(study_config)

    years = [2025, 2030, 2035, 2040]

    for year in years:
        config = base_config.model_copy()
        config.year = year
        config.scenario_name = f"{base_config.scenario_name}_{config.year}"
        config.output_dir_name = config.scenario_name

        if year == 2025:
            config.investment_technologies = []

        if year <= 2030:
            config.retirement_technologies = []

        if year == 2030:
            config.p_min_synchronous = 4500
        elif year > 2030:
            config.p_min_synchronous = 0

        network = build_network(config)

        # Capacities are optimized only for the simulation year
        # copy_optimized_capacities() copies only optimized capacities
        # In order co copy optimized capacities from all previous years we must run
        # a loop. For 2040, we copy opt capacities from 2025, 2030, and so on.
        base_year = years[0]
        while base_year < year:
            base_network = study.load_network(
                f"{base_config.scenario_name}_{base_year}"
            )
            network = copy_optimized_capacities(
                source_network=base_network, target_network=network
            )
            """
            network = copy_capacities(
                source_network=base_network, 
                target_network=network, 
                carriers=["solar PV small", "solar PV utility"], 
                build_year=base_year
            )
            """
            base_year += 5

        network = run_simulation(network, config)

        study.add_network(network, config)

    study.save_outputs(report=patch_default_report())
