from collections.abc import Callable

import pandas as pd

from pypsa_pl.config import SimulationConfig
from pypsa_pl.input.preprocess_inputs import load_and_preprocess_static_inputs
from pypsa_pl.input.process_capacity_data import process_capacity_data


def process_inputs(
    config: SimulationConfig, custom_input_operation: Callable | None = None
) -> dict[str, pd.DataFrame]:
    """Aggregates loading and processing of input data for network simulation.

    Args:
        config: simulation config
        custom_input_operation: custom callable to process raw inputs. Defaults to None.

    Returns:
        A set of processed network inputs.
    """
    inputs_static = load_and_preprocess_static_inputs(
        config, custom_operation=custom_input_operation
    )
    inputs_static = process_capacity_data(config, inputs_static)
    return inputs_static
