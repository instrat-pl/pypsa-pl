# 6. Custom constraints

PyPSA-PL implements custom constraint types beyond what standard PyPSA provides. All are defined in `custom_constraints.py` and invoked from `optimise_network.py` via `define_custom_constraints()`.

## 6.1. Annual capacity utilisation constraints (`define_annual_capacity_utilisation_constraints`)

*(Currently a stub — implementation pending)*

**Purpose**: Enforces minimum or maximum annual capacity utilisation factors for generators and links.

**Applies to**: Components with `p_min_pu_annual` or `p_max_pu_annual` attributes.

**Mechanism**: Constrains `sum(p) {<=, >=} p_nom × utilisation_factor × N_snapshots`.

## 6.2. Parent–children capacity constraints (`define_parent_children_capacity_constraints`)

**Purpose**: Links the nominal capacity of child components (e.g. battery charger, storage tank) to their parent component's capacity via a fixed ratio.

**Applies to**: Extendable components with a non-empty `parent` attribute pointing to another extendable component.

**Mechanism**: For all extendable children, enforces `nom_child == parent_ratio × nom_parent`. Collects all extendable nominal capacity variables across `Generator`, `Link`, and `Store` component types, then adds a single vectorised equality constraint.

**Examples**:
| Child | Parent | Ratio |
|---|---|---|
| battery small charge | battery small dispatch | 0.9 |
| battery small storage | battery small dispatch | varies |
| BEV battery | BEV count | varies |
| distribution HMV-EHV | distribution EHV-HMV | 1.0 |

## 6.3. Minimum synchronous generation (`define_minimum_synchronous_generation_constraint`)

**Purpose**: Enforces a minimum level of synchronous (dispatchable) generation at every hour, emulating physical power system inertia requirements.

**Applies to**: All snapshots when `p_min_synchronous > 0` in the network metadata.

**Mechanism**: Sums hourly production from generators (with `sign > 0`) and links whose `is_synchronous` attribute is `True`, and constrains the total to be at least `p_min_synchronous` (in MW) at every snapshot.
