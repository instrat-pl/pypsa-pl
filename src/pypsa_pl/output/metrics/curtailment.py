import pypsa

from pypsa_pl.output.containers import UnitPrefix
from pypsa_pl.output.metrics.utils import aggregate_duplicates, convert_unit_prefix
from pypsa_pl.output.result import Result
from pypsa_pl.output.tidy import network_year, tidy


def curtailment(network: pypsa.Network, scenario: str | None = None):
    raw = network.statistics.curtailment()

    df = tidy(raw, scenario=scenario, year=network_year(network))
    mask = df["carrier"].str.startswith(("wind", "solar"))
    df = df[mask]
    df = convert_unit_prefix(df, UnitPrefix.MEGA, UnitPrefix.TERA)
    df = aggregate_duplicates(df)
    return Result(df=df, label="Curtailment", unit="TWh")
