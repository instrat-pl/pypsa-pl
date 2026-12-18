# 9. Glossary

| Term | Definition |
|---|---|
| **Location** | Geographical region: a Polish voivodeship (e.g. `PL dolnośląskie`) or a country code (e.g. `DE`, `PL`) |
| **Carrier** | Type of energy flowing through a bus or high-level technology name (e.g. `electricity EHV`, `heat produced`, `hydrogen`, `hard coal power`) |
| **Technology (tech)** | Specific asset type (e.g. `hard coal power SC`, `battery small dispatch`, `heat pump utility AW`) |
| **Sector** | Model sector the technology belongs to (e.g. `power grid`, `district heating`, `buildings`, `industry`) |
| **Tag** | Extra attribute distinguishing deployments of the same technology (e.g. `flexible`, `inflexible`) |
| **Bus tag** | Suffix added to bus names to create separate sub-buses (e.g. tag `flexible` creates bus `BEV charger|PL|flexible`) |
| **Tech year** | Technology vintage year: the year used to look up cost parameters from `technology_data` |
| **Total capacity** (`capacity_type="existing"`) | Cumulative installed capacity at a given year (subject to retirement optimisation) |
| **Addition capacity** (`capacity_type="addition"`) | Capacity added in a given year (subject to investment optimisation) |
| **Parent** | Reference component whose capacity determines children's capacities via `parent_ratio` |
| **Group parent** | Parent in a storage system group (e.g. `battery small dispatch` is parent of `battery small charge` and `battery small storage`) |
| **Private bus** | Bus private to a specific capacity group (used for `Store` components; includes `tag`, `tech_year`, `from_year` in its name) |
| **Profile volume** | Annual energy total (TWh) used to scale a normalised load profile to physical units |