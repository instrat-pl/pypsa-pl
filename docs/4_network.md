# 4. Network construction pipeline

**LEGACY FILE: to be updated**.

The model is built through the following sequence of steps (defined in `run_simulation.py`, `preprocess_inputs.py`, `process_capacity_data.py`, and `build_network.py`):

1. **`load_and_preprocess_static_inputs()`**: Reads and concatenates all static input CSV files. Validates required columns. Auto-generates constraint names. Pivots cost data to wide format. Extracts CO₂ price from fuel data. Filters data to the simulation year.

2. **`process_capacity_data()`**: The main capacity processing pipeline:
   - **I.** Merges technology definitions with capacity data (`assign_technology_definitions()`).
   - **II.** Assigns parents of `"group"` type to existing capacities (`assign_parents_group()`).
   - **III.** Auto-generates children capacities of `"group"` type from parent capacities and `parent_ratio` in technology data (`generate_children_group_capacities()`).
   - **IV.** Determines input and output buses for each capacity (`assign_input_and_output_buses()`).
   - **V.** Auto-generates non-child capacities (fuel supply, final use, grid) from existing buses (`generate_non_children_capacities()`).
   - **VI.** Merges with technology and fuel cost parameters (`assign_technological_and_cost_parameters()`).
   - **VII.** Auto-generates children capacities of `"reverse"` type (bidirectional links) with swapped buses and zero investment cost (`generate_children_reverse_capacities()`).
   - **VIII.** Sets PyPSA attributes: sign, lifetime, extendability, cost components, marginal cost (`set_pypsa_attributes()`).
   - **IX.** Sets `p_set_annual` for profile-following loads from `profile_volume` constraints (`set_p_set_annual()`).
   - **X.** Sets custom attributes for BEV flexibility modelling (`set_custom_attributes()`).

3. **`build_network()`** calls:
   - **`create_network()`**: Creates a PyPSA network with custom line types and network metadata.
   - **`add_snapshots()`**: Sets the snapshot index from an electricity demand profile. Adjusts snapshot weightings for normalisation (`8760 / n_snapshots` for generators; `1` for stores).
   - **`add_carriers()`**: Adds component carriers (with CO₂ emission factors, colours, order) and bus carriers.
   - **`add_buses()`**: Determines all unique buses from capacity data and adds them to the network with voltage levels.
   - **`define_time_dependent_attributes()`**: Identifies which components need time-dependent profiles and their profile types.
   - **`add_capacities()`**: Adds all components to the network, reading time-series profiles on the fly.
   - **`add_energy_volume_constraints()`**: *(Planned)* Adds annual energy volume constraints.
   - **`add_capacity_constraints()`**: *(Planned)* Adds per-location nominal capacity constraints and carrier max-growth constraints.

## 4.1. Auto-generation of children capacities (group type)

For technologies with `parent_type="group"` and `auto_generate=True` in the definitions file, child capacity rows are generated automatically if not already present in the input data. The generation logic:

1. Finds all parent capacities in `df_cap` whose carrier matches a child's `parent_carrier`.
2. Inherits `location`, `location2`, `tag`, `tech_year`, `capacity_type`, `from_year`, `length` from the parent.
3. Sets `nom = parent_nom × parent_ratio` (from technology data).
4. Inherits bus tags by matching bus carriers from the parent.
5. Manually defined children override auto-generated ones.

## 4.2. Auto-generation of non-child structural capacities

Technologies with `auto_generate=True` and no `parent_carrier` (e.g. fuel supply generators, final use generators, grid links) are auto-generated based on which buses already exist in the network:

1. Lists all buses in the network derived from manually defined capacities.
2. For each auto-generate technology, checks if its input or output bus carrier matches an existing bus.
3. Generates a capacity row with `nom=inf` (effectively unconstrained) for each matching bus.
4. Manually defined capacities override auto-generated ones.

## 4.3. Auto-generation of reverse links

Technologies with `parent_type="reverse"` and `auto_generate=True` generate a reverse-direction counterpart for each existing parent capacity. The reverse child:

- Swaps `input_bus` and `output_bus` (and `location`/`location2` if applicable).
- Sets `overnight_cost` and `fom_cost` to 0 (cost attributed to the parent only).
- Is named `{parent_name}|reverse`.
