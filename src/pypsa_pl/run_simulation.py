import pypsa

from pypsa_pl.build_network import save_network
from pypsa_pl.config import SimulationConfig
from pypsa_pl.optimize_network import create_and_solve_model


def run_simulation(
    network: pypsa.Network,
    config: SimulationConfig,
) -> pypsa.Network:
    """Run network building and simulation based on config and input data.

    Args:
        network: a PyPSA Network filled with values
        config: simulation config

    Returns:
        solved network ready for output processing
    """
    if config.save_network_before_optimization:
        save_network(network, config, name="network_before_optimization")
    create_and_solve_model(network, config)
    if config.save_optimized_network:
        save_network(network, config)
    return network
