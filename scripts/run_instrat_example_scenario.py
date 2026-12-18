from pypsa_pl.build_network import build_network
from pypsa_pl.config import SimulationConfig, configure_environment
from pypsa_pl.output.process_output_network import generate_outputs
from pypsa_pl.run_simulation import run_simulation


config = SimulationConfig(
    scenario_name="Instrat_example",
    year=2035,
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
    timeseries="mini",  # or "full"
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
        ### Batteries
        "battery small dispatch",
        "battery small storage",
        "battery small",
        "battery utility dispatch",
        "battery utility storage",
        "battery utility",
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
    p_min_synchronous=0,  # MW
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
    network = build_network(config)
    network = run_simulation(network, config)
    generate_outputs(network, config)
