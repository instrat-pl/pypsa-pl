# 1. Overview
## 1.1. Sectors modelled

| Sector | Scope |
|---|---|
| Power grid | electricity EHV, electricity HMV, electricity LV |
| District heating | electricity HMV, heat centralised |
| Buildings | electricity LV, heat decentralised, BEV |
| Industry | electricity HMV, hydrogen |


## 1.2. Spatial resolution

The spatial mode of the model is determined by the input data. At the moment, default input data for PyPSA-PL v4 support only copper plate mode, i.e. all the model buses represent the entire country.

## 1.3. Temporal resolution

The model can be run with full hourly resolution (8760 hours) or with reduced time series (e.g. `mini` variants). Snapshot weightings are adjusted to normalise to a full year (`8760 / n_snapshots`).

## 1.4. Optimisation modes

1. **Capacity expansion + dispatch**: The optimizer jointly determines how much capacity to build (or retire) and how to dispatch it hour-by-hour.
2. **Dispatch-only**: The optimizer determines only the optimal dispatch of fixed capacities hour-by-hour. This mode might give more accurate marginal prices, if it is assumed that they are determined by variable costs only.