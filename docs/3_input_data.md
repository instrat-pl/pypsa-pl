# 3. Input data

## 3.1. Input files

Static input data reside in `data/inputs_static/`. File names follow the convention `{name}={table}.csv`, where `{table}` identifies the variant or dataset. Multiple tables for the same input type can be loaded and concatenated.

Time-series data reside in `data/inputs_dynamic/{timeseries}/{weather_year}`.

| Input category | File name prefix | Description |
|---|---|---|
| Technology and carrier definitions | `technology_carrier_definitions` | Maps technologies to sectors, carriers, bus carriers, input/output carriers, PyPSA component types, parent relationships, etc. |
| Technology data | `technology_data` | Technology-specific parameters indexed by `(tech, parameter, tech_year)`: efficiency, investment cost, O&M cost, lifetime, parent ratios, etc. |
| Fuel data | `fuel_data` | Fuel-specific parameters indexed by `(carrier, parameter, year)`: fuel cost, CO₂ emission factor, CO₂ price |
| Installed capacity | `installed_capacity` | Capacity data for all assets: location, technology, tags, build/retire years, capacity type, nominal capacity, length |
| Annual energy volumes | `annual_energy_volumes` | Annual energy production or consumption constraints per location and carrier (in TWh) |
| Capacity addition potentials | `capacity_addition_potentials` | Maximum (or minimum) capacity per location and carrier, plus maximum growth rates |
| Time series | `{timeseries}/{profile_name};...;year={weather_year}.csv` | Hourly profiles: electricity demand, wind/solar availability, heating demand, BEV charging, etc. |

## 3.2. Technology and carrier definitions

**Files**: `technology_carrier_definitions={sector}.csv` (one file per sector, e.g. `power grid`, `district heating`, `buildings`, `industry`)

| Column | Description |
|---|---|
| `sector` | Sector the technology belongs to |
| `tech` | Unique technology identifier |
| `carrier` | PyPSA's carrier of the technology |
| `parent_carrier` | Carrier of the parent technology |
| `parent_type` | `"group"` (e.g. storage unit groups) or `"reverse"` (i.e. parent carrier = carrier) |
| `input` | Carrier of the input bus (for `Link` and `Line`) |
| `output` | Carrier of the output bus |
| `output2` | Carrier of the secondary output bus (for CHPs) |
| `component` | PyPSA component type: `Generator`, `Link`, `Line`, or `Store` |
| `auto_generate` | Boolean: if `True`, this technology's capacities can be auto-generated and do not have to be explicitly provided |
| `coupled_sector` | Sector this technology couples to (used to filter definitions when only a subset of sectors is modelled) |
| `color` | Hex colour for plots |
| `order` | Display order for plots |

The `parent_carrier` + `parent_type` columns define parent–child relationships:

1. **Group** (`parent_type="group"`): E.g. multi-component storage systems (e.g. battery charger and storage → parent: battery dispatch). Children's capacities are linked via `parent_ratio`.
2. **Reverse** (`parent_type="reverse"`): E.g. distribution components: distribution HMV->EHV is the reverse of distribution EHV->HMV. The reverse child is auto-generated with swapped buses and zero investment cost to avoid double-counting.

## 3.3. Installed capacity

**Files**: `installed_capacity={table}.csv`

| Column | Description |
|---|---|
| `sector` | Sector the capacity belongs to |
| `tech` | Technology identifier (must match definitions file) |
| `location` | Primary geographical location (e.g. `PL`, `PL dolnośląskie`, `DE`) |
| `location2` | Secondary location for assets connecting two areas (e.g. interconnectors) |
| `tag` | Additional tag distinguishing deployments of the same technology (e.g. `flexible`, `inflexible`) |
| `tech_year` | Technology vintage year for cost parameter lookup (must match an entry in `technology_data`) |
| `capacity_type` | `"existing"` = total installed capacity at this year; `"addition"` = capacity added in this year |
| `from_year` | Year the capacity becomes available |
| `to_year` | Year the capacity is retired (optional; derived from `from_year + lifetime - 1` if absent) |
| `input_bus_tag` | Tag appended to the input bus name |
| `output_bus_tag` | Tag appended to the output bus name |
| `output2_bus_tag` | Tag appended to the secondary output bus name |
| `nom` | Nominal capacity in MW (or MWh for stores, MVA for lines) (used in `"existing"` capacity type)  |
| `nom_min` | Nominal minimal capacity in MW (or MWh for stores, MVA for lines) (used in `"addition"` capacity type) |
| `nom_max` | Nominal maximal capacity in MW (or MWh for stores, MVA for lines) (used in `"addition"` capacity type) |
| `length` | Length in km (for AC lines and DC links) |

The `name` column is **auto-generated** from the key attributes during preprocessing. The generation formula is:

```
{tech}|{location}|{location2}|{tag}|{tech_year}|{capacity_type}|{from_year}
```

Note: Capacity values (`nom`, `nom_min` & `nom_max`) are primary output capacity values: 
e.g. capacity of a heat pump is thermal capacity, capacity of CHP is electrical capacity.

### Bus name construction

Bus names are pipe-separated strings constructed as:

```
{bus_carrier}|{location}|{bus_tag}
```

For **private buses** (used by `Store` components), the name additionally includes the capacity-specific attributes `tag`, `tech_year`, and `from_year` to ensure uniqueness.

### Capacity types

- **Existing** (`capacity_type="existing"`): Represents the total installed capacity at the given `from_year`. Such capacities may be subject to **retirement** optimisation (reducing capacity from `nom` down to 0).
- **Addition** (`capacity_type="addition"`): Represents a capacity addition in the given `from_year`. Such capacities may be subject to **investment** optimisation (expanding capacity from 0 or `nom_min` up to `nom_max` or infinity). Investment costs are applied only to addition-type capacities.

## 3.4. Technology data

**File**: `technology_data={table}.csv`

Long-format file with columns: `sector`, `tech`, `parameter`, `tech_year`, `value`, `value_low`, `value_high`.

Key parameters:

| Parameter | Unit | Description |
|---|---|---|
| `efficiency` | – | Conversion efficiency (output to input) |
| `efficiency2` | – | Secondary output efficiency (for CHPs) |
| `vom_cost` | PLN/MWh | Variable O&M cost |
| `overnight_cost` | PLN/MW | Overnight investment cost |
| `overnight_cost_per_km` | PLN/MWkm | Length-dependent overnight investment cost (for lines) |
| `fom_cost` | PLN/MW/yr | Fixed annual O&M cost |
| `fom_cost_per_km` | PLN/MWkm/yr | Length-dependent fixed O&M cost (for lines) |
| `lifetime` | years | Economic lifetime |
| `parent_ratio` | – | Ratio of child capacity to parent capacity |
| `parent_ratio_volume` | MWh/MW | Ratio of child energy demand to parent capacity |
| `p_max_pu` | – | Maximum per-unit output (static upper bound on dispatch) |
| `standing_loss` | 1/h | Hourly standing loss for stores |
| `is_synchronous` | bool | Whether the technology provides synchronous generation |
| `flex_potential_per_vehicle` | kWh/vehicle | BEV flexibility potential per vehicle |

The `tech_year` column is provided explicitly in the installed capacity data and determines which row of `technology_data` to use for cost parameter lookup.

## 3.5. Fuel data

**File**: `fuel_data={table}.csv`

Long-format file with columns: `carrier`, `parameter`, `year`, `value`, `value_low`, `value_high`.

| Parameter | Unit | Description |
|---|---|---|
| `fuel_cost` | PLN/MWh | Fuel price per MWh of energy content |
| `co2_emissions` | tCO₂/MWh | CO₂ emission factor per MWh of energy content |
| `co2_cost` | PLN/tCO₂ | System-wide CO₂ price (defined for the synthetic `co2_emissions` carrier) |

Fuel data is indexed by `year` (the simulation year) rather than `tech_year`. The CO₂ price is extracted from the `co2_emissions` carrier row and applied uniformly to all technologies based on their emission factor.

## 3.6. Annual energy volumes

**Files**: `annual_energy_volumes={table}.csv`

| Column | Description |
|---|---|
| `carrier` | Energy carrier |
| `location` | Geographical location |
| `parameter` | `volume` (exact), `min_volume`, `max_volume`, or `profile_volume` |
| `type` | `inflow` or `outflow` |
| `year` | Year |
| `value` | Annual energy in TWh |

The `name` column is auto-generated from `{carrier}|{location}|{parameter}|{type}|{year}`.

- Constraints with `parameter` in `{volume, min_volume, max_volume}` set hard bounds on total annual energy flows.
- Constraints with `parameter="profile_volume"` define the total annual volume consumed by a profile-following load (e.g. electricity demand), which is used to scale the normalised load profile to physical units.

## 3.7. Capacity addition potentials

**Files**: `capacity_addition_potentials={table}.csv`

| Column | Description |
|---|---|
| `carrier` | Energy carrier |
| `location` | Geographical location |
| `year` | Year |
| `attribute` | `nom_max`, `nom_min`, or `max_growth` |
| `value` | Capacity limit in MW or maximum annual growth rate |

The `name` column is auto-generated from `{carrier}|{location}|{year}|{attribute}`.

- `max_growth` limits year-over-year capacity additions,
- `nom_max` / `nom_min` set per-location upper/lower bounds on total installed capacity. (NOT USED)

**NOTE:** Capacity constraints are on carrier not tech.