RESULT_COLUMN_NAME = "value"
ROUNDING_PRECISION = 4
EPSILON = 1e-3

FOSSIL_FUEL_CARRIERS = ("lignite", "hard coal", "natural gas")
COAL_CARRIERS = ("lignite", "hard coal")
BATTERY_CARRIERS = ("battery small", "battery utility", "hydro PSH")

# Costs
COST_INDEX = ("sector", "carrier")
ELECTRICITY_DEMAND_CARRIERS_REGEX = (
    "electricity demand.*",
    "BEV charger",
    "electric boiler.*",
    "heat pump.*",
    "electrolyser",
)
MWH_COST_GROUPBY = ("sector", "carrier", "bus_carrier")
MWH_COST_COMPONENT_TYPE_MAPPING = {
    "battery": "generation",
    "hydro PSH": "generation",
    "distribution": "distribution",
    "CHP": "generation",
    "generation": "generation",
}
# Virtual/bookkeeping carriers with no physical capacity of their own
VIRTUAL_CARRIERS = ("hydrogen", "light vehicle mobility", "electricity grid")
VIRTUAL_CARRIER_PREFIXES = ("transformation", "connection", "distribution")
ELECTRICITY_BUS_CARRIERS = ("electricity EHV", "electricity HMV", "electricity LV")
DISTRIBUTION_CARRIERS = ("distribution EHV-HMV", "distribution HMV-LV")
HEAT_CENTRALISED_BUS_CARRIERS = ("heat produced", "heat consumed")
HEAT_DECENTRALISED_BUS_CARRIERS = "heat decentralised"
BEV_BUS_CARRIERS = "BEV battery"
HYDROGEN_BUS_CARRIERS = "hydrogen"

# Carrier-name conventions used to identify which rows count as "load" for each LoadType
VRES_PREFIXES = ("solar", "wind", "hydro ROR")
DISTRIBUTION_PREFIX = "distribution grid"
HEATING_SUFFIXES = ("space heating", "water heating", "other heating")
FINAL_USE_SUFFIX = "final use"
