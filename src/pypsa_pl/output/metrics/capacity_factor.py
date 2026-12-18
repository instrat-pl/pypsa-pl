from pypsa_pl.output.containers import NetworkOutput
from pypsa_pl.output.study import Study


def calculate_and_save_capacity_factor(study: Study):
    """Calculates capacity factor table with scenarios as columns, carriers as
    rows. Saves to csv.

    Args:
        study: complete study
    """
    (study.output_dir / "csv").mkdir(exist_ok=True, parents=True)
    generation = study.result(NetworkOutput.ANNUAL_ELECTRICITY_GENERATION).df.set_index(
        ["scenario", "carrier"]
    )
    installed_capacity = study.result(
        NetworkOutput.ELECTRICITY_INSTALLED_CAPACITY
    ).df.set_index(["scenario", "carrier"])
    cf = (generation.value * 1000 / (installed_capacity.value * 8760) * 100).round(2)
    cf.unstack("scenario").to_csv(study.output_dir / "csv" / "00_cf.csv")
