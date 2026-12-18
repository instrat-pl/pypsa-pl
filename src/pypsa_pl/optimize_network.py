import linopy
import pypsa

from pypsa_pl.config import SimulationConfig
from pypsa_pl.custom_constraints import define_custom_constraints


def get_solver_options(config: SimulationConfig) -> dict:
    # Set the number of threads to be used by the solver to 75% of available cores, but
    # never more than 8
    match config.solver:
        case "highs":
            return {
                "threads": config.solver_n_threads,
                "solver": "ipm",
                "run_crossover": "off",
                "small_matrix_value": 1e-7,
                "large_matrix_value": 1e12,
                "ipm_optimality_tolerance": config.solver_tolerance,
                "dual_feasibility_tolerance": config.solver_tolerance,
                "primal_feasibility_tolerance": config.solver_tolerance * 10,
                "parallel": "on",
                "random_seed": 0,
                **config.solver_extra_options,
            }
        case "gurobi":
            return {
                "Threads": config.solver_n_threads,
                "Method": 2,  # barrier (IPM)
                "Crossover": 0,
                "BarConvTol": config.solver_tolerance,
                "FeasibilityTol": config.solver_tolerance * 10,
                # Those help to stabilize the solver in the final iterations
                "NumericFocus": 1,
                "BarCorrectors": 1,
                # Those help reduce memory consumption in pre-solve step & speeds up the
                # whole optimization
                "AggFill": 0,
                "PreDual": 0,
                # ***
                "Seed": 0,
                "LogFile": str(config.outputs_full_dir / "gurobi_solver.log"),
                **config.solver_extra_options,
            }
        case "mosek":
            return {
                "MSK_IPAR_NUM_THREADS": config.solver_n_threads,
                "MSK_IPAR_OPTIMIZER": "MSK_OPTIMIZER_INTPNT",
                "MSK_DPAR_INTPNT_TOL_PFEAS": config.solver_tolerance * 10,
                "MSK_DPAR_INTPNT_TOL_DFEAS": config.solver_tolerance,
                "MSK_DPAR_INTPNT_TOL_REL_GAP": config.solver_tolerance,
                "MSK_DPAR_INTPNT_TOL_INFEAS": config.solver_tolerance / 10,
                **config.solver_extra_options,
            }
        case _:
            raise NotImplementedError("Solver not recognized")


def create_and_solve_model(
    network: pypsa.Network, config: SimulationConfig
) -> tuple[linopy.Model, str]:

    if config.use_multi_investment_periods:
        network.set_investment_periods([config.year])

    network.optimize.create_model(
        multi_investment_periods=config.use_multi_investment_periods,
        transmission_losses=0,
        linearized_unit_commitment=False,
    )

    define_custom_constraints(network, network.snapshots)

    network.consistency_check(check_dtypes=True)

    status, condition = network.optimize.solve_model(
        solver_name=config.solver, solver_options=get_solver_options(config)
    )

    if status == "ok":
        return

    msg = f"Solver returned status '{status}' - '{condition}'. Check the log file at {config.outputs_full_dir} for details."
    # check format_infeasibilities in https://linopy.readthedocs.io/en/latest/api/model/
    if config.debug and "infeasible" in status and config.solver in ["gurobi", "highs"]:
        infeasibilities = network.model.format_infeasibilities()
        raise RuntimeError(msg, infeasibilities)
    raise RuntimeError(msg)
