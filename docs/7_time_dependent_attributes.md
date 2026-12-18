# 7. Time-dependent attributes

Time-dependent profiles are assigned in `define_time_dependent_attributes.py` and constructed in `make_time_profiles.py`. Profile assignment is driven by a rule set defined in `define_time_dependent_attribute_rules()`:

| Rule | Profile type | Attribute | Trigger |
|---|---|---|---|
| Load profile | `carrier-specific load profile` | `p_set` | Component has `p_set_annual` defined |
| District heating load | `district heating load profile` | `p_set` | Carrier contains `"heat demand DH"` or `"other heat utility"` |
| vRES availability | `tech- and tech year-specific availability profile` | `p_max_pu` | Carrier contains `"wind"` or `"solar"` |
| Heat pump COP | `tech-specific efficiency profile` | `efficiency` | Carrier contains `"heat pump"` |
| Heat pump max output | `tech-specific heat pump max output pu profile` | `p_max_pu` | Carrier contains `"heat pump"` |
| BEV charger availability | `BEV charger max output pu profile` | `p_max_pu` | Carrier contains `"BEV charger"` |
| BEV battery min SOC | `parent tech-specific BEV battery min SOC profile` | `e_min_pu` | Carrier contains `"BEV battery"` |
| BEV battery max SOC | `parent tech-specific BEV battery max SOC profile` | `e_max_pu` | Carrier contains `"BEV battery"` |
| CHP min output | `CHP min output pu profile` | `p_min_pu` | Carrier contains `"CHP"` (when `p_min_pu_annual_chp` is set) |

Time-series files in `data/inputs_dynamic/{timeseries}/` follow a naming convention with `key=value` pairs, e.g.:
- `load_profile;carrier=electricity demand HMV;year=2025.csv`
- `availability_profile;tech=wind onshore;year=2025.csv`
- `efficiency_profile;tech=heat pump small AW;year=2025.csv`

The snapshot index is built from the `snapshot` column of the electricity demand profile, with the `weather_year` replaced by the simulation `year`.