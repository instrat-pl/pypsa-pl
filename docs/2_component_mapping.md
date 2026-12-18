# 2. PyPSA component mapping

PyPSA-PL maps energy system assets to four core PyPSA component types:

| PyPSA component | Used for |
|---|---|
| `Generator` | Positive generators (e.g. electricity supply from wind and solar, fuel supply); negative generators (final use demand) |
| `Link` | Two-port or three-port converters: CHPs, heat pumps, electrolysers, distribution components, charging/discharging components of storage units |
| `Line` | AC transmission lines |
| `Store` | Energy storage: batteries, pumped hydro storage, hydrogen storage, heat storage tanks, BEV batteries |

## 2.1. Custom attributes

PyPSA-PL extends standard PyPSA component attributes:

| Component(s) | Attribute | Description |
|---|---|---|
| Generator, Link, Line, Store | `sector` | Sector the asset belongs to (e.g. `power grid`, `district heating`) |
| Generator, Link, Line, Store | `tech` | Specific technology name |
| Bus, Generator, Link, Line, Store | `location` | Primary geographical location of the asset |
| Link, Line | `location2` | Secondary location (destination) for assets connecting two areas |
| Bus, Generator, Link, Line, Store | `tag` | Extra tag distinguishing deployments of the same technology (e.g. `inflexible`, `flexible`) |
| Generator, Link, Line, Store | `tech_year` | Technology vintage year used for cost parameter lookup |
| Generator, Link, Line, Store | `capacity_type` | `"existing"` (cumulative, existing, total) or `"addition"` (incremental, expansion candidate) |
| Generator, Link, Line, Store | `build_year` | Year the capacity becomes active (equals `from_year`) |
| Generator, Link, Line, Store | `lifetime` | Economic lifetime in years |
| Generator, Link, Line, Store | `parent` | Name of the parent component (for linkage in parent-child capacity constraints) |
| Generator, Link, Line, Store | `parent_ratio` | Ratio of asset's capacity to parent's capacity |
| Generator, Link, Store | `vom_cost` | Variable O&M cost (PLN/MWh) |
| Generator, Link, Store | `fuel_cost` | Fuel cost component of variable cost (PLN/MWh) |
| Generator, Link, Store | `co2_cost` | CO₂ cost component of variable cost (PLN/MWh) |
| Generator, Link, Store | `fom_cost` | Fixed annual O&M cost per MW (PLN/MW/yr) |
| Generator, Link, Store | `overnight_cost` | Total overnight investment cost per MW (PLN/MW) |
| Generator, Link | `is_synchronous` | Boolean flag for synchronous generation (used in minimum synchronous generation constraint) |
| Carrier | `order` | Rank for ordering in plots |

## 2.2. Link convention: reverse mode

PyPSA-PL assumes that the links are reversed. This means that buses are swapped and efficiency is inverted (`bus0` = output, `bus1` = input). This makes custom constraint implementation easier and `p_nom` measures output capacity (electrical capacity in case of thermal power plants).
