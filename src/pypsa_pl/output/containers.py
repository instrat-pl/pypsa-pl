from dataclasses import dataclass
from enum import Enum, auto


class NetworkState(Enum):
    INITIAL = auto()
    FINAL = auto()


class CapacityType(Enum):
    CONSUMPTION = auto()
    GENERATION = auto()
    DISTRIBUTION = auto()


class Resolution(Enum):
    ANNUAL = auto()
    HOURLY = auto()


class LoadType(Enum):
    TOTAL = auto()
    RESIDUAL = auto()
    vRES = auto()
    DISTRIBUTION = auto()
    FINAL_USE = auto()
    HEATING = auto()


class EnergyUnit(Enum):
    GWH = "GWh"
    PJ = "PJ"
    TWH = "TWh"


class PriceUnit(Enum):
    PLN_PER_MWH = "PLN / MWh"


class UnitPrefix(Enum):
    NONE = 1
    KILO = 1e3
    MEGA = 1e6
    GIGA = 1e9
    TERA = 1e12


class FlowType(Enum):
    DEMAND = "demand"
    GENERATION = "generation"
    BOTH = "generation/demand"


@dataclass(frozen=True)
class CostDefinition:
    name: str
    is_variable: bool


class CostType(Enum):
    CAPEX = CostDefinition("capex", is_variable=False)
    FOM = CostDefinition("fom_cost", is_variable=False)
    VOM = CostDefinition("vom_cost", is_variable=True)
    FUEL = CostDefinition("fuel_cost", is_variable=True)
    CO2 = CostDefinition("co2_cost", is_variable=True)
    DYNAMIC = CostDefinition("dynamic_cost", is_variable=True)

    @property
    def is_variable(self):
        return self.value.is_variable

    @property
    def pypsa_name(self):
        return self.value.name


class NetworkOutput(Enum):
    HOURLY_ELECTRICITY = auto()
    HOURLY_DISTRICT_HEATING = auto()
    ELECTRICITY_BALANCE_AT_PEAK_TOTAL_LOAD_HOURS = auto()
    ELECTRICITY_BALANCE_AT_PEAK_RESIDUAL_LOAD_HOURS = auto()
    ELECTRICITY_BALANCE_AT_PEAK_VRES_GENERATION_HOURS = auto()
    ANNUAL_ELECTRICITY_DEMAND = auto()
    ANNUAL_ELECTRICITY_GENERATION = auto()
    ANNUAL_DISTRICT_HEATING = auto()
    ELECTRICITY_INSTALLED_CAPACITY = auto()
    ELECTRICITY_CAPACITY_ADDITIONS = auto()
    DISTRIBUTION_INSTALLED_CAPACITY = auto()
    DISTRIBUTION_CAPACITY_ADDITIONS = auto()
    ANNUAL_FUEL_CONSUMPTION = auto()
    ANNUAL_EMISSIONS = auto()
    ANNUAL_COST = auto()
    ANNUAL_COST_BY_TYPE = auto()
    ELECTRICITY_UNIT_COST = auto()
    CURTAILMENT = auto()
    ANNUAL_ELECTRICITY_MARGINAL_PRICE = auto()
    HOURLY_ELECTRICITY_MARGINAL_PRICE = auto()

    @property
    def file_name(self):
        return f"{self.value:02}_{self.name.lower()}"
