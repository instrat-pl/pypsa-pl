import pypsa

from pypsa_pl.output.containers import UnitPrefix
from pypsa_pl.output.metrics.utils import aggregate_duplicates, convert_unit_prefix
from pypsa_pl.output.result import Result
from pypsa_pl.output.tidy import network_year, tidy


def emissions(
    network: pypsa.Network, groupby: str = "bus_carrier", scenario: str | None = None
) -> Result:
    """Annual CO2 emissions [Mt], computed as generator output multiplied by
    each carrier's `co2_emissions` factor.

    Args:
        network: optimized pypsa.Network. Requires `new_components_api=True`
            (see `pypsa_pl.config.configure_pypsa`) for `network.carriers.static`.
        groupby: how to group the result in addition to "carrier" - typically
            "bus_carrier" (e.g. which sector the emissions belong to).
        scenario: scenario label for the result. Defaults to
            `str(network.meta["year"])`.

    Returns:
        Result with one row per (carrier, <groupby>, year, scenario).
    """
    scenario = scenario if scenario is not None else str(network_year(network))

    # carrier needed for easy multiplication with carrier_emissions
    energy_balance = network.statistics.energy_balance(
        components="Generator", groupby=["carrier", groupby]
    )
    energy_balance = energy_balance[energy_balance > 0]

    carrier_emissions = network.carriers.static["co2_emissions"]
    carrier_emissions = carrier_emissions[carrier_emissions > 0]
    carrier_emissions.index.name = "carrier"

    emissions = energy_balance.mul(carrier_emissions, axis=0).dropna()
    emissions = emissions.droplevel("carrier")

    df = tidy(emissions, scenario=scenario, year=network_year(network))
    df = convert_unit_prefix(df, UnitPrefix.NONE, UnitPrefix.MEGA)
    df = aggregate_duplicates(df)

    return Result(df=df, label="Annual CO₂ emissions", unit="Mt")
