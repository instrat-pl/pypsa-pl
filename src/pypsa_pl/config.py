import locale
import logging
import os
from enum import Enum, auto
from hashlib import sha256
from pathlib import Path

import pypsa
from pydantic import BaseModel, Field
from pydantic.types import StrictBool, StrictFloat, StrictInt


class FileFormat(Enum):
    def _generate_next_value_(name, start, count, last_values):
        return name.lower()

    CSV = auto()
    NC = auto()


logger = logging.getLogger(__name__)


def zero_one_float(default: float):
    return Field(default, ge=0.0, le=1.0)


class SimulationConfig(BaseModel):
    # Identity
    scenario_name: str
    year: StrictInt

    # Static input data
    technology_data: str = "instrat_2026"
    fuel_data: str = "instrat_2026"
    technology_carrier_definitions: list[str] = Field(
        default_factory=lambda: ["power grid"], strict=True
    )
    installed_capacity: list[str] = Field(
        default_factory=lambda: ["historical", "candidate"], strict=True
    )
    annual_energy_volumes: list[str] = Field(
        default_factory=lambda: ["historical", "constraints"], strict=True
    )
    capacity_addition_potentials: list[str] = Field(
        default_factory=lambda: ["instrat_projection"], strict=True
    )

    # Time-series inputs
    timeseries: str = "mini"
    weather_year: StrictInt = 2025

    # Model
    reverse_links: StrictBool = True
    use_multi_investment_periods: StrictBool = True
    use_capacity_constraints_on_carriers: StrictBool = False

    # Model assumptions
    co2_emissions: StrictFloat | None = None
    default_discount_rate: StrictFloat = zero_one_float(default=0.045)
    investment_technologies: list[str] = Field(default_factory=list)
    retirement_technologies: list[str] = Field(default_factory=list)
    reoptimize_with_fixed_capacities: StrictBool = False
    p_min_synchronous: StrictInt | None = None
    share_constant_district_heating_demand: StrictFloat = Field(0.3, ge=0, le=1)
    p_min_pu_annual_chp: StrictFloat = zero_one_float(default=0.25)

    # BEV
    bev_availability_max: StrictFloat = zero_one_float(default=1.0)
    bev_availability_mean: StrictFloat = zero_one_float(default=1.0)
    bev_flex_potential_max_to_mean_ratio: StrictFloat = 1.33
    # Assume certain max state of charge level of the BEV fleet - if high enough, it
    # will not influence the result
    bev_battery_max_soc: StrictFloat = zero_one_float(default=0.8)

    # Solver
    solver: str = "highs"
    solver_n_threads: StrictInt = 2
    solver_tolerance: StrictFloat = 1e-5
    solver_extra_options: dict = Field(default_factory=dict)

    # Output
    save_network_before_optimization: bool = False
    save_optimized_network: bool = True
    # by default f"{year}_{scenario_name}" used in outputs_full_dir etc.
    output_dir_name: str | None = None
    network_file_format: FileFormat = FileFormat.CSV
    network_file_name: str = "network"
    debug: bool = False

    # Paths
    project_root: Path = Field(default_factory=lambda: Path(__file__).parents[2])

    @property
    def data_root(self) -> Path:
        return self.project_root / "data"

    @property
    def inputs_static_dir(self) -> Path:
        return self.data_root / "inputs_static"

    @property
    def inputs_dynamic_dir(self) -> Path:
        return self.data_root / "inputs_dynamic"

    @property
    def _output_dir_name(self) -> str:
        return (
            f"{self.year}_{self.scenario_name}"
            if self.output_dir_name is None
            else self.output_dir_name
        )

    @property
    def outputs_full_dir(self) -> Path:
        return self.data_root / "outputs_full" / self._output_dir_name

    @property
    def outputs_reduced_dir(self) -> Path:
        return self.data_root / "outputs_reduced" / self._output_dir_name

    @property
    def sha256(self) -> str:
        return sha256(self.model_dump_json().encode("utf-8")).hexdigest()


def local_sort(val):
    if isinstance(val, str):
        return locale.strxfrm(val)
    else:
        # vectorized version
        return [locale.strxfrm(x) for x in val]


def configure_logging(level: int | str = "INFO") -> None:
    """Configure logging for pypsa-pl. The root logger is kept at WARNING.

    Args:
        level: logging level to use. Defaults to "INFO".
    """
    if level in ["DEBUG", 10]:
        format = "%(asctime)s [%(levelname)-s] %(name)s: %(message)s"
    else:
        format = "%(asctime)s [%(levelname)-s]: %(message)s"

    logging.basicConfig(
        format=format,
        level=logging.WARNING,
        datefmt="%Y-%m-%d %H:%M:%S",
        force=True,
    )
    logging.getLogger("pypsa_pl").setLevel(level)


def set_locale():
    try:
        locale.setlocale(locale.LC_COLLATE, "pl_PL.UTF-8")
    except locale.Error:
        logger.warning("Could not set locale to pl_PL.UTF-8")


def configure_pypsa():
    pypsa.options.params.optimize.include_objective_constant = False
    pypsa.options.api.new_components_api = True

    if os.getenv("DEBUG"):
        pypsa.options.debug.runtime_verification = True
        pypsa.options.warnings.attribute_typos = False


def configure_environment(logging_level: int | str = "INFO"):
    """
    Basic setup of the modelling environment.

    Args:
        logging_level: logging level to use. Defaults to "INFO".
    """
    configure_logging(logging_level)
    set_locale()
    configure_pypsa()
