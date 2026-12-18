import logging

import pandas as pd

from pypsa_pl.config import SimulationConfig

logger = logging.getLogger(__name__)

# Carrier match tokens used by attribute_contains rules
# Tokens are matched via pandas str.contains on the carrier column
# Keep them aligned with carrier names from input data!
DISTRICT_HEATING_DEMAND_LIKE_CARRIER_CONTAINS = ["heat demand DH", "other heat utility"]
VRES_CARRIER_CONTAINS = ["wind", "solar"]
HEAT_PUMP_CARRIER_CONTAINS = ["heat pump"]
CHP_CARRIER_CONTAINS = ["CHP"]
BEV_CHARGER_CARRIER_CONTAINS = ["BEV charger"]
BEV_BATTERY_CARRIER_CONTAINS = ["BEV battery"]
PURCHASE_SALES_CARRIER_CONTAINS = ["purchase", "sales"]

# Used in SOC constraints for BEV battery
BEV_ELECTRICITY_DEMAND_CARRIER_IS = "BEV electricity demand"


def define_time_dependent_attribute_rules(config: SimulationConfig) -> list[dict]:
    rule_definitions = [
        # (1) Load profiles determined by the existence of p_set_annual - p_set
        {
            "mode": "attribute_notna",
            "attribute": "p_set_annual",
            "attributes": [{"p_set": "carrier-specific load profile"}],
        },
        # (2) District heating demand-like profiles - p_set (overrides 3)
        {
            "mode": "attribute_contains",
            "attribute": "carrier",
            "contains": DISTRICT_HEATING_DEMAND_LIKE_CARRIER_CONTAINS,
            "attributes": [{"p_set": "district heating load profile"}],
        },
        # (3) vRES availability profiles - p_max_pu
        {
            "mode": "attribute_contains",
            "attribute": "carrier",
            "contains": VRES_CARRIER_CONTAINS,
            "attributes": [
                {"p_max_pu": "tech- and tech year-specific availability profile"}
            ],
        },
        # (4) COP and max output profiles for heat pumps - efficiency / p_max_pu
        {
            "mode": "attribute_contains",
            "attribute": "carrier",
            "contains": HEAT_PUMP_CARRIER_CONTAINS,
            "attributes": [
                {"efficiency": "tech-specific efficiency profile"},
                {"p_max_pu": "tech-specific heat pump max output pu profile"},
            ],
        },
        # (5) Availability of BEV charger / V2G
        {
            "mode": "attribute_contains",
            "attribute": "carrier",
            "contains": BEV_CHARGER_CARRIER_CONTAINS,
            "attributes": [
                {"p_max_pu": "BEV charger max output pu profile"},
            ],
        },
        # (6) Max and min state of charge for BEV battery (linked to BEV flexibility
        # potential)
        {
            "mode": "attribute_contains",
            "attribute": "carrier",
            "contains": BEV_BATTERY_CARRIER_CONTAINS,
            "attributes": [
                {"e_min_pu": "parent tech-specific BEV battery min SOC profile"},
                {"e_max_pu": "parent tech-specific BEV battery max SOC profile"},
            ],
        },
    ]

    if config.p_min_pu_annual_chp is not None:
        # (7) CHP generation following heat final use load profile - p_min_pu
        rule_definitions.append(
            {
                "mode": "attribute_contains",
                "attribute": "carrier",
                "contains": CHP_CARRIER_CONTAINS,
                "attributes": [{"p_min_pu": "CHP min output pu profile"}],
            }
        )

    # (8) Purchase and sales components with time-dependent prices - price_profile
    rule_definitions.append(
        {
            "mode": "attribute_contains",
            "attribute": "carrier",
            "contains": PURCHASE_SALES_CARRIER_CONTAINS,
            "attributes": [{"marginal_cost": "carrier-specific price profile"}],
        }
    )

    return rule_definitions


def apply_time_dependent_attribute_rules(df: pd.DataFrame, rules) -> pd.DataFrame:
    merge_keys = ["carrier", "tech", "tag"]
    output_columns = merge_keys + ["attribute", "profile_type"]

    matched_rule_frames = []
    for priority, rule in enumerate(rules):
        if rule["mode"] == "attribute_contains":
            assert "attribute" in rule
            assert "contains" in rule
            assert rule["attribute"] in df.columns
            is_match = df[rule["attribute"]].str.contains("|".join(rule["contains"]))
            matching_keys = df.loc[is_match, merge_keys].drop_duplicates()
        elif rule["mode"] == "attribute_notna":
            assert "attribute" in rule
            assert rule["attribute"] in df.columns
            matching_keys = df.loc[
                df[rule["attribute"]].notna(), merge_keys
            ].drop_duplicates()
        else:
            logger.warning(f"Unknown rule mode '{rule['mode']}' in rule: {rule}")
            continue

        if matching_keys.empty:
            continue

        attribute_pairs = [
            (attribute, profile_type)
            for attr_map in rule["attributes"]
            for attribute, profile_type in attr_map.items()
        ]
        attribute_df = pd.DataFrame(
            attribute_pairs, columns=["attribute", "profile_type"]
        )
        matched_rule_df = matching_keys.merge(attribute_df, how="cross")
        matched_rule_df["priority"] = priority
        matched_rule_frames.append(matched_rule_df)

    if not matched_rule_frames:
        return pd.DataFrame(columns=output_columns)

    return (
        pd.concat(matched_rule_frames, ignore_index=True)
        .sort_values("priority")
        .drop_duplicates(subset=merge_keys + ["attribute"], keep="last")
        .drop(columns="priority")
        .reset_index(drop=True)
    )


def define_time_dependent_attributes(
    config: SimulationConfig, df: pd.DataFrame
) -> pd.DataFrame:
    rule_definitions = define_time_dependent_attribute_rules(config)
    return apply_time_dependent_attribute_rules(df, rule_definitions)
