import pypsa

from pypsa_pl.config import SimulationConfig
from pypsa_pl.output.containers import NetworkOutput
from pypsa_pl.output.report import REPORT
from pypsa_pl.output.result import Result
from pypsa_pl.output.study import Study, StudyConfig


def generate_outputs(
    network: pypsa.Network, config: SimulationConfig
) -> dict[NetworkOutput, Result]:
    """Compute and save the standard PyPSA-PL report (see
    `pypsa_pl.output.report.REPORT`) for one network: a CSV and a PNG per
    `NetworkOutput`, written under `config.outputs_reduced_dir`.

    To report on several scenarios together (a comparison), don't call this
    per network - build one `Study`, `.add()` every network to it, and call
    `.save()` once; see `pypsa_pl.output.report.Study`.
    """
    study_config = StudyConfig(
        study_name=config.scenario_name, output_root=config.outputs_reduced_dir
    )
    study = Study(config=study_config)
    study.add_network(network, config)
    return study.save_outputs(REPORT)
