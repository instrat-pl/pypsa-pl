import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import partial

import matplotlib.pyplot as plt

from pypsa_pl.output.consts import (
    DISTRIBUTION_CARRIERS,
    ELECTRICITY_BUS_CARRIERS,
    EPSILON,
    FOSSIL_FUEL_CARRIERS,
    HEAT_CENTRALISED_BUS_CARRIERS,
    ROUNDING_PRECISION,
    VIRTUAL_CARRIER_PREFIXES,
    VIRTUAL_CARRIERS,
)
from pypsa_pl.output.containers import (
    CapacityType,
    FlowType,
    LoadType,
    NetworkOutput,
)
from pypsa_pl.output.metrics import (
    capacity_additions,
    curtailment,
    emissions,
    energy_balance,
    fuel_consumption,
    installed_capacity,
    marginal_price,
    one_week_hourly_energy_balance,
    one_week_hourly_marginal_price,
    peak_load_balance,
    system_cost,
)
from pypsa_pl.output.metrics.cost import electricity_unit_cost_split_opex
from pypsa_pl.output.plot import PlotSpec, area, bar, line
from pypsa_pl.output.result import Result

logger = logging.getLogger(__name__)


Metric = Callable[..., Result]
Plot = Callable[[Result, PlotSpec], plt.Figure]


@dataclass
class OutputDef:
    metric: Metric
    plot: Plot
    spec: PlotSpec = field(default_factory=PlotSpec)
    epsilon: float = EPSILON
    rounding_precision: int = ROUNDING_PRECISION


REPORT: dict[NetworkOutput, OutputDef] = {
    NetworkOutput.ELECTRICITY_INSTALLED_CAPACITY: OutputDef(
        metric=partial(installed_capacity, bus_carriers=ELECTRICITY_BUS_CARRIERS),
        plot=bar,
        spec=PlotSpec(
            title="Installed electricity generation capacity [GW]",
            drop=VIRTUAL_CARRIERS,
            drop_prefixes=VIRTUAL_CARRIER_PREFIXES,
            figsize=(4, 6),
        ),
    ),
    NetworkOutput.DISTRIBUTION_INSTALLED_CAPACITY: OutputDef(
        metric=partial(
            installed_capacity,
            kind=CapacityType.CONSUMPTION,
            carriers=DISTRIBUTION_CARRIERS,
        ),
        plot=bar,
        spec=PlotSpec(
            title="Installed distribution capacity [GW]",
            figsize=(4, 6),
        ),
    ),
    NetworkOutput.ANNUAL_ELECTRICITY_DEMAND: OutputDef(
        metric=partial(
            energy_balance, bus_carriers=ELECTRICITY_BUS_CARRIERS, flow=FlowType.DEMAND
        ),
        plot=bar,
        spec=PlotSpec(title="Electricity demand [TWh]", figsize=(4, 6)),
    ),
    NetworkOutput.ANNUAL_DISTRICT_HEATING: OutputDef(
        metric=partial(
            energy_balance,
            bus_carriers=HEAT_CENTRALISED_BUS_CARRIERS,
            flow=FlowType.BOTH,
        ),
        plot=bar,
        spec=PlotSpec(title="District heating [TWh]", figsize=(4, 6)),
    ),
    NetworkOutput.ANNUAL_ELECTRICITY_GENERATION: OutputDef(
        metric=partial(
            energy_balance,
            bus_carriers=ELECTRICITY_BUS_CARRIERS,
            flow=FlowType.GENERATION,
        ),
        plot=bar,
        spec=PlotSpec(title="Electricity generation [TWh]", figsize=(4, 6)),
    ),
    NetworkOutput.HOURLY_ELECTRICITY: OutputDef(
        metric=partial(
            one_week_hourly_energy_balance, bus_carriers=ELECTRICITY_BUS_CARRIERS
        ),
        plot=area,
        spec=PlotSpec(
            x="snapshot",
            title="Hourly electricity generation [GW]",
            zero_line=True,
            figsize=(8, 6),
        ),
    ),
    NetworkOutput.HOURLY_DISTRICT_HEATING: OutputDef(
        metric=partial(
            one_week_hourly_energy_balance, bus_carriers=HEAT_CENTRALISED_BUS_CARRIERS
        ),
        plot=area,
        spec=PlotSpec(
            x="snapshot",
            title="Hourly district heating generation [GW]",
            zero_line=True,
            figsize=(8, 6),
        ),
    ),
    NetworkOutput.ANNUAL_FUEL_CONSUMPTION: OutputDef(
        metric=partial(fuel_consumption, carriers=FOSSIL_FUEL_CARRIERS),
        plot=bar,
        spec=PlotSpec(
            category="bus_carrier", title="Fuel consumption [PJ]", figsize=(4, 6)
        ),
    ),
    NetworkOutput.ANNUAL_COST: OutputDef(
        metric=system_cost,
        plot=bar,
        # system_cost()'s Result also carries "sector" and "cost_type" - bar()
        # sums over whichever dimensions aren't `x`/`category` (see its
        # pivot_table), so the default chart is the total cost by carrier
        # exactly like the pre-refactor plot; pass category="cost_type" for
        # the breakdown that plot could not show.
        spec=PlotSpec(
            title="Annual system cost [GPLN]", zero_line=True, figsize=(4, 6)
        ),
    ),
    NetworkOutput.ANNUAL_COST_BY_TYPE: OutputDef(
        metric=system_cost,
        plot=bar,
        spec=PlotSpec(
            category="cost_type",
            title="Annual system cost split by type [GPLN]",
            zero_line=True,
            figsize=(4, 6),
        ),
    ),
    NetworkOutput.ELECTRICITY_UNIT_COST: OutputDef(
        # use `mwh_unit_price_simple_opex` for single opex instead of (co2, fuel, vom)
        metric=electricity_unit_cost_split_opex,
        plot=bar,
        spec=PlotSpec(
            title="Electricity cost [PLN / MWh]",
            figsize=(4, 6),
            category="complex_category",
            colors={
                "distribution fom": "#2e9995",
                "distribution capex": "#1f6664",
                "generation co2": "#212121",
                "generation fuel": "#c1843d",
                "generation vom": "#375ccc",
                "generation opex": "#375ccc",
                "generation fom": "#294599",
                "generation capex": "#1c2e66",
            },
        ),
    ),
    NetworkOutput.ANNUAL_EMISSIONS: OutputDef(
        metric=emissions,
        plot=bar,
        spec=PlotSpec(category="bus_carrier", zero_line=True, figsize=(4, 6)),
    ),
    NetworkOutput.CURTAILMENT: OutputDef(
        metric=curtailment,
        plot=bar,
        spec=PlotSpec(title="Curtailment [TWh]", zero_line=True, figsize=(4, 6)),
    ),
    NetworkOutput.ANNUAL_ELECTRICITY_MARGINAL_PRICE: OutputDef(
        metric=partial(marginal_price, bus_carrier="electricity EHV"),
        plot=bar,
        spec=PlotSpec(
            category="location",
            title="Electricity EHV marginal price [PLN / MWh]",
            figsize=(4, 6),
        ),
    ),
    NetworkOutput.HOURLY_ELECTRICITY_MARGINAL_PRICE: OutputDef(
        metric=partial(one_week_hourly_marginal_price, bus_carrier="electricity EHV"),
        plot=line,
        spec=PlotSpec(
            x="snapshot",
            category="scenario",
            title="Hourly electricity EHV marginal price [PLN / MWh]",
            figsize=(8, 4),
        ),
    ),
}


REPORT_DEV: dict[NetworkOutput, OutputDef] = {
    NetworkOutput.ELECTRICITY_INSTALLED_CAPACITY: OutputDef(
        metric=partial(installed_capacity, bus_carriers=ELECTRICITY_BUS_CARRIERS),
        plot=bar,
        spec=PlotSpec(
            title="Installed electricity generation capacity [GW]",
            drop=VIRTUAL_CARRIERS,
            drop_prefixes=VIRTUAL_CARRIER_PREFIXES,
            figsize=(4, 6),
        ),
    ),
    NetworkOutput.ELECTRICITY_CAPACITY_ADDITIONS: OutputDef(
        metric=partial(
            capacity_additions,
            bus_carriers=ELECTRICITY_BUS_CARRIERS,
        ),
        plot=bar,
        spec=PlotSpec(
            title="Electricity generation capacity additions [GW]",
            drop=VIRTUAL_CARRIERS,
            drop_prefixes=VIRTUAL_CARRIER_PREFIXES,
            zero_line=True,
            figsize=(4, 4),
        ),
    ),
    NetworkOutput.DISTRIBUTION_INSTALLED_CAPACITY: OutputDef(
        metric=partial(
            installed_capacity,
            kind=CapacityType.CONSUMPTION,
            carriers=DISTRIBUTION_CARRIERS,
        ),
        plot=bar,
        spec=PlotSpec(
            title="Installed distribution capacity [GW]",
            figsize=(4, 6),
        ),
    ),
    NetworkOutput.DISTRIBUTION_CAPACITY_ADDITIONS: OutputDef(
        metric=partial(
            capacity_additions,
            kind=CapacityType.CONSUMPTION,
            carriers=DISTRIBUTION_CARRIERS,
        ),
        plot=bar,
        spec=PlotSpec(
            title="Distribution capacity additions [GW]",
            figsize=(4, 6),
        ),
    ),
    NetworkOutput.ANNUAL_ELECTRICITY_DEMAND: OutputDef(
        metric=partial(
            energy_balance, bus_carriers=ELECTRICITY_BUS_CARRIERS, flow=FlowType.DEMAND
        ),
        plot=bar,
        spec=PlotSpec(title="Electricity demand [TWh]", figsize=(4, 6)),
    ),
    NetworkOutput.ANNUAL_DISTRICT_HEATING: OutputDef(
        metric=partial(
            energy_balance,
            bus_carriers=HEAT_CENTRALISED_BUS_CARRIERS,
            flow=FlowType.BOTH,
        ),
        plot=bar,
        spec=PlotSpec(title="District heating [TWh]", figsize=(4, 6)),
    ),
    NetworkOutput.ANNUAL_ELECTRICITY_GENERATION: OutputDef(
        metric=partial(
            energy_balance,
            bus_carriers=ELECTRICITY_BUS_CARRIERS,
            flow=FlowType.GENERATION,
        ),
        plot=bar,
        spec=PlotSpec(title="Electricity generation [TWh]", figsize=(4, 6)),
    ),
    NetworkOutput.ELECTRICITY_BALANCE_AT_PEAK_TOTAL_LOAD_HOURS: OutputDef(
        metric=partial(
            peak_load_balance, bus_carriers=ELECTRICITY_BUS_CARRIERS, peak_hours=40
        ),
        plot=bar,
        spec=PlotSpec(
            title="Electricity balance at 40 peak total load hours [GW]",
            zero_line=True,
            figsize=(4, 6),
        ),
    ),
    NetworkOutput.ELECTRICITY_BALANCE_AT_PEAK_RESIDUAL_LOAD_HOURS: OutputDef(
        metric=partial(
            peak_load_balance,
            bus_carriers=ELECTRICITY_BUS_CARRIERS,
            peak_hours=40,
            load_type=LoadType.RESIDUAL,
        ),
        plot=bar,
        spec=PlotSpec(
            title="Electricity balance at 40 peak residual load hours [GW]",
            zero_line=True,
            figsize=(4, 6),
        ),
    ),
    NetworkOutput.ELECTRICITY_BALANCE_AT_PEAK_VRES_GENERATION_HOURS: OutputDef(
        metric=partial(
            peak_load_balance,
            bus_carriers=ELECTRICITY_BUS_CARRIERS,
            peak_hours=40,
            load_type=LoadType.vRES,
        ),
        plot=bar,
        spec=PlotSpec(
            title="Electricity balance at 40 peak VRES generation hours [GW]",
            zero_line=True,
            figsize=(4, 6),
        ),
    ),
    NetworkOutput.HOURLY_ELECTRICITY: OutputDef(
        metric=partial(
            one_week_hourly_energy_balance, bus_carriers=ELECTRICITY_BUS_CARRIERS
        ),
        plot=area,
        spec=PlotSpec(
            x="snapshot",
            title="Hourly electricity generation [GW]",
            zero_line=True,
            figsize=(8, 6),
        ),
    ),
    NetworkOutput.HOURLY_DISTRICT_HEATING: OutputDef(
        metric=partial(
            one_week_hourly_energy_balance, bus_carriers=HEAT_CENTRALISED_BUS_CARRIERS
        ),
        plot=area,
        spec=PlotSpec(
            x="snapshot",
            title="Hourly district heating generation [GW]",
            zero_line=True,
            figsize=(8, 6),
        ),
    ),
    NetworkOutput.ANNUAL_FUEL_CONSUMPTION: OutputDef(
        metric=partial(fuel_consumption, carriers=FOSSIL_FUEL_CARRIERS),
        plot=bar,
        spec=PlotSpec(
            category="bus_carrier", title="Fuel consumption [PJ]", figsize=(4, 6)
        ),
    ),
    NetworkOutput.ANNUAL_COST: OutputDef(
        metric=system_cost,
        plot=bar,
        # system_cost()'s Result also carries "sector" and "cost_type" - bar()
        # sums over whichever dimensions aren't `x`/`category` (see its
        # pivot_table), so the default chart is the total cost by carrier
        # exactly like the pre-refactor plot; pass category="cost_type" for
        # the breakdown that plot could not show.
        spec=PlotSpec(
            title="Annual system cost [GPLN]", zero_line=True, figsize=(4, 6)
        ),
    ),
    NetworkOutput.ANNUAL_COST_BY_TYPE: OutputDef(
        metric=system_cost,
        plot=bar,
        spec=PlotSpec(
            category="cost_type",
            title="Annual system cost split by type [GPLN]",
            zero_line=True,
            figsize=(4, 6),
        ),
    ),
    NetworkOutput.ELECTRICITY_UNIT_COST: OutputDef(
        # use `mwh_unit_price_simple_opex` for single opex instead of (co2, fuel, vom)
        metric=electricity_unit_cost_split_opex,
        plot=bar,
        spec=PlotSpec(
            title="Electricity cost [PLN / MWh]",
            figsize=(4, 6),
            category="complex_category",
            colors={
                "distribution fom": "#2e9995",
                "distribution capex": "#1f6664",
                "generation co2": "#212121",
                "generation fuel": "#c1843d",
                "generation vom": "#375ccc",
                "generation opex": "#375ccc",
                "generation fom": "#294599",
                "generation capex": "#1c2e66",
            },
        ),
    ),
    NetworkOutput.ANNUAL_EMISSIONS: OutputDef(
        metric=emissions,
        plot=bar,
        spec=PlotSpec(category="bus_carrier", zero_line=True, figsize=(4, 6)),
    ),
    NetworkOutput.CURTAILMENT: OutputDef(
        metric=curtailment,
        plot=bar,
        spec=PlotSpec(title="Curtailment [TWh]", zero_line=True, figsize=(4, 6)),
    ),
    NetworkOutput.ANNUAL_ELECTRICITY_MARGINAL_PRICE: OutputDef(
        metric=partial(marginal_price, bus_carrier="electricity EHV"),
        plot=bar,
        spec=PlotSpec(
            category="location",
            title="Electricity EHV marginal price [PLN / MWh]",
            figsize=(4, 6),
        ),
    ),
    NetworkOutput.HOURLY_ELECTRICITY_MARGINAL_PRICE: OutputDef(
        metric=partial(one_week_hourly_marginal_price, bus_carrier="electricity EHV"),
        plot=line,
        spec=PlotSpec(
            x="snapshot",
            category="scenario",
            title="Hourly electricity EHV marginal price [PLN / MWh]",
            figsize=(8, 4),
        ),
    ),
}
