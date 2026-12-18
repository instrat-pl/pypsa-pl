import pypsa

from pypsa_pl.output.containers import EnergyUnit
from pypsa_pl.output.metrics.utils import aggregate_duplicates, convert_energy_unit
from pypsa_pl.output.result import Result
from pypsa_pl.output.tidy import network_year, tidy


def fuel_consumption(
    network: pypsa.Network,
    carriers: str | list[str] | None = None,
    groupby: str | list[str] = "bus_carrier",
    energy_unit: EnergyUnit = EnergyUnit.PJ,
    scenario: str | None = None,
) -> Result:
    """Annual fuel consumption, read off the Generators that inject fuel carriers
    (e.g. "hard coal", "natural gas") - see `output/consts.py::FOSSIL_FUEL_CARRIERS`.

    Args:
        network: optimized pypsa.Network.
        carriers: fuel carrier(s) to include, e.g. FOSSIL_FUEL_CARRIERS.
        groupby: how to group the result - "bus_carrier" (fuel type @ sector)
        energy_unit: output energy unit.
        scenario: scenario label for the result. Defaults to
            `str(network.meta["year"])`.

    Returns:
        Result with one row per (<groupby>, year, scenario).
    """
    scenario = scenario if scenario is not None else str(network_year(network))

    raw = network.statistics.energy_balance(
        components=["Generator"], groupby=groupby, carrier=carriers
    )
    df = tidy(raw, scenario=scenario, year=network_year(network))
    df = convert_energy_unit(df, energy_unit)
    df = aggregate_duplicates(df)

    return Result(df=df, label="Fuel consumption", unit=energy_unit.value)
