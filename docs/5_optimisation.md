# 5. Optimisation

## 5.1. Solver configuration

The model supports HiGHS, Gurobi, and MOSEK solvers, all configured to use the interior point method (IPM/barrier) without crossover. The number of threads is set via `solver_n_threads`.

## 5.2. Network output

After successful optimisation, the network is saved to `data/outputs_full/pypsa_pl;scenario={scenario};year={year}/`. The output path and filename are controlled by `network_file_format` (`CSV` or `NC`) and `network_name` parameters.