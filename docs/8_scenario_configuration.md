# 8. Scenario configuration

**LEGACY FILE: to be updated**.

Scenarios are configured via a `SimulationConfig` object (see `src/pypsa_pl/config.py` and `scripts/run_instrat_example_scenario.py`).

## 8.1. Identity and paths

| Parameter | Type | Description |
|---|---|---|
| `scenario` | str | Unique scenario identifier |
| `year` | int | Simulation year |
| `weather_year` | int | Weather year for time-series profiles (default: `2025`) |
| `project_root` | Path | Root of the project (default: inferred from package location) |

Output is written to `data/outputs_full/pypsa_pl;scenario={scenario};year={year}/`.

## 8.2. Static input data

| Parameter | Type | Description |
|---|---|---|
| `technology_carrier_definitions` | list[str] | Tables of technology/carrier definitions to load (e.g. `["power grid", "district heating", "buildings", "industry"]`) |
| `technology_data` | list[str] | Technology cost data table (e.g. `"instrat_2026"`) |
| `fuel_data` | list[str] | Fuel cost and emissions data table (e.g. `"instrat_2026"`) |
| `installed_capacity` | list[str] | Installed capacity tables to load and concatenate (e.g. `["historical", "candidate"]`) |
| `annual_energy_volumes` | list[str] | Annual energy volume constraint tables (e.g. `["historical", "constraints"]`) |
| `capacity_addition_potentials` | list[str] | Capacity potential tables (e.g. `["instrat_projection"]`) |

## 8.3. Time-series input data

| Parameter | Type | Description |
|---|---|---|
| `timeseries` | str | Time-series variant subdirectory (e.g. `"mini"`, `"full"`) |
| `weather_year` | int | Year used to select weather-year-specific profile files |

## 8.4. Optimisation control

| Parameter | Type | Description |
|---|---|---|
| `investment_technologies` | list[str] | Technologies eligible for capacity expansion (`capacity_type="addition"`) |
| `retirement_technologies` | list[str] | Technologies eligible for capacity retirement (`capacity_type="total"`) |
| `co2_emissions` | float or None | CO₂ cap in MtCO₂; `None` = no cap (default: `None`) |
| `default_discount_rate` | float | Discount rate for annuity calculation (default: `0.045`) |

## 8.5. Sector parameters

| Parameter | Type | Description |
|---|---|---|
| `p_min_synchronous` | int or None | Minimum synchronous generation in MW; `None` or `0` = no constraint |
| `share_constant_district_heating_demand` | float | Share of district heating demand modelled as a flat (constant) load profile (default: `0.3`) |
| `p_min_pu_annual_chp` | float | Minimum annual capacity factor for CHPs; used to construct `p_min_pu` CHP profiles (default: `0.25`) |

## 8.6. BEV parameters

| Parameter | Type | Description |
|---|---|---|
| `bev_availability_max` | float | Maximum BEV grid availability (share connected, 0–1) |
| `bev_availability_mean` | float | Mean BEV grid availability (0–1) |
| `bev_flex_potential_max_to_mean_ratio` | float | Max-to-mean ratio of flexible BEV charging profile (default: `1.33`) |
| `bev_battery_max_soc` | float | Maximum assumed state of charge of the BEV fleet (0–1, default: `0.8`) |

## 8.7. Solver

| Parameter | Type | Description |
|---|---|---|
| `solver` | str | Solver name: `"gurobi"`, `"highs"`, or `"mosek"` |
| `solver_n_threads` | int | Number of solver threads (default: `2`) |
| `solver_tolerance` | float | Solver convergence tolerance (default: `1e-5`) |
| `solver_extra_options` | dict | Additional solver-specific key-value options |

## 8.8. Output

| Parameter | Type | Description |
|---|---|---|
| `network_file_format` | `FileFormat` | `FileFormat.CSV` or `FileFormat.NC` (NetCDF) |
| `network_name` | str | Base name for network output files (default: `"network"`) |