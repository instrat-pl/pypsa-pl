import logging
import os
import pickle
import time
from datetime import datetime
from pathlib import Path
from typing import Union

import pandas as pd
import pypsa
from matplotlib import pyplot as plt
from pydantic.dataclasses import dataclass

from pypsa_pl.config import SimulationConfig
from pypsa_pl.output.containers import NetworkOutput
from pypsa_pl.output.plot.palette import Palette
from pypsa_pl.output.report import OutputDef
from pypsa_pl.output.result import Result
from pypsa_pl.output.save import save_csv, save_fig

logger = logging.getLogger(__name__)


@dataclass
class StudyConfig:
    study_name: str
    output_root: Path | None = None
    tmp_cache_pickle_filename: str = "tmp_cache.pickle"
    full_study_pickle_filename: str = "full_study.pickle"

    @property
    def output_dir(self) -> Path:
        if self.output_root is not None:
            dir_path = self.output_root.expanduser() / self.study_name
        elif output_root := os.getenv("STUDY_OUTPUT_ROOT"):
            dir_path = Path(output_root).expanduser() / self.study_name
        else:
            raise RuntimeError(
                "Neither StudyConfig.output_root, nor $STUDY_OUTPUT_ROOT are available. Please set."
            )
        dir_path.mkdir(parents=True, exist_ok=True)
        return dir_path

    @property
    def networks_dir(self) -> Path:
        dir_path = self.output_dir / "networks"
        dir_path.mkdir(parents=True, exist_ok=True)
        return dir_path


class Study:
    """Accumulates one or more networks identified by scenario. The unified outputs are
    calculated during save_outputs, so it's possible to modify the report requirements
    e.g. choice of single week for plots, without recalculating the networks.
    """

    def __init__(self, config: StudyConfig):
        self.output_dir = config.output_dir
        self.networks_dir = config.networks_dir
        self.tmp_cache_pickle_filename = config.tmp_cache_pickle_filename
        self.full_study_pickle_filename = config.full_study_pickle_filename
        self.scenarios: dict[str, str] = {}

        self._results = None
        self._carrier_tables: dict[str, pd.DataFrame] = {}
        self._skip = {}

    def add_network(self, network: pypsa.Network, config: SimulationConfig, skip=None):
        scenario_name = config.scenario_name
        if scenario_name in self.scenarios:
            if self.scenarios[scenario_name] == config.sha256:
                raise ValueError(
                    f"scenario {scenario_name} was already added to this Study"
                )
            else:
                logger.debug(
                    f"{scenario_name} already present in the study, but the config has changed. Overwriting."
                )

        if skip is not None:
            self._skip[scenario_name] = skip

        with (self.networks_dir / f"{scenario_name}.pickle").open("wb") as f:
            pickle.dump(network, f)

        # scenario is added only once the network save is successful
        self.scenarios[scenario_name] = config.sha256

    def load_network(self, scenario: str) -> pypsa.Network:
        with (self.networks_dir / f"{scenario}.pickle").open("rb") as f:
            return pickle.load(f)

    def result(self, output_type: NetworkOutput) -> Result:
        return Result.concat(self._results[output_type])

    def palette(self) -> Palette:
        return Palette.from_carrier_tables(self._carrier_tables.values())

    def _generate_results(self, report: dict[NetworkOutput, OutputDef]):
        t0 = time.perf_counter()
        logger.info("Generating study outputs...")
        results = {}
        for scenario in self.scenarios:
            t1 = time.perf_counter()
            network = self.load_network(scenario)
            self._carrier_tables[scenario] = network.carriers.static[
                ["order", "color"]
            ].copy()
            for output_type, output_def in report.items():
                if output_type in self._skip.get(scenario, []):
                    continue
                t2 = time.perf_counter()
                result = output_def.metric(network, scenario=scenario)
                result.prepare_output_values(
                    output_def.epsilon, output_def.rounding_precision
                )
                results.setdefault(output_type, []).append(result)
                logger.debug(
                    f"Results added for {output_type.name}. It took {time.perf_counter() - t2:.2f} s."
                )
            logger.info(
                f"Outputs generated for {scenario}. It took {time.perf_counter() - t1:.2f} s."
            )
        self._results = results
        logger.info(
            f"Generating study outputs... DONE. It took {time.perf_counter() - t0:.2f} s."
        )

    def save_outputs(
        self,
        report: dict[NetworkOutput, OutputDef],
        force_output_generation: bool = False,
        scenarios: list | None = None,
        scenario_rename_map: dict | None = None,
    ) -> dict[NetworkOutput, Result]:
        """Write `<output_dir>/csv/<name>.csv` and `<output_dir>/fig/<name>.png`
        for every computed output.

        Args:
            report: definition of the outputs to save.
            force_output_generation: if the outputs should be generated again, even if
            available.
            scenarios: list of scenarios to save. Can be used to get outputs for a
            subset of scenarios. Defaults to None - all scenarios.
            scenario_rename_map: a dictionary used to rename the scenarios. Whole names
            but also substrings can be used. Defaults to None.

        Returns:
            Result for each output produced, keyed by NetworkOutput - the same values
            that were saved to CSV.
        """
        if self._results is None or force_output_generation:
            self._generate_results(report)
            self.to_pickle()
        palette = self.palette()

        for output_type, output_def in report.items():
            result = self.result(output_type)

            if scenarios:
                result.df = result.df[result.df.scenario.isin(scenarios)]
            if result.df.empty:
                continue
            if scenario_rename_map:
                result.df.scenario = result.df.scenario.str.replace(
                    pat=scenario_rename_map
                )

            spec = output_def.spec
            if spec.palette is None:
                spec = spec.model_copy(update={"palette": palette})

            save_csv(result.df, self.output_dir / "csv", output_type.file_name + ".csv")

            fig = output_def.plot(result, spec)
            save_fig(fig, self.output_dir / "fig", output_type.file_name + ".png")
            plt.close(fig)

        logger.info(f"Reduced outputs saved to {self.output_dir}.")

    def to_pickle(self, filename: str | None = None, include_datetime: bool = False):
        """Pickles study itself. Used for saving of the final state, as well as
        intermediate cache.

        Args:
            filename: pickle filename. Defaults to "complete_study.pickle".
            include_datetime: whether to include YY-MM-DD_hh:mm timestamp. Defaults
            to False.
        """
        if not filename:
            filename = self.full_study_pickle_filename
        if include_datetime:
            date_time = datetime.now().astimezone().strftime("%Y-%m-%d_%H:%M")
            filename = f"{date_time}_{filename}"
        with (self.output_dir / filename).open("wb") as f:
            pickle.dump(self, f)

    @classmethod
    def from_pickle(cls, file_path: Path) -> Union["Study", None]:
        """Unpickle complete study for post-processing. Also used to restart running
        study from cache.

        Args:
            file_path: complete path to the pickle file to open

        Returns:
            study or None if the path is non existent
        """
        if file_path.exists():
            with file_path.open("rb") as f:
                return pickle.load(f)
        return None

    def load_networks(self) -> dict[str, pypsa.Network]:
        t1 = time.perf_counter()
        networks = {x: self.load_network(x) for x in self.scenarios}
        logger.debug(f"Loading networks took {time.perf_counter() - t1}")
        return networks
