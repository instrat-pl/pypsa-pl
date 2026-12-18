import logging

import pypsa
from pypsa.descriptors import nominal_attrs

logger = logging.getLogger(__name__)


def override_capacities(source_network: pypsa.Network, target_network: pypsa.Network):
    """Override capacities of a network with capacities of solved network. Copied
    capacities are frozen, i.e. not optimized. Works only for capacities present in both
    networks.

    Args:
        source_network: source, solved PyPSA Network
        target_network: target PyPSA Network

    Returns:
        target_network: target network with overridden capacities
    """
    source_network.optimize.fix_optimal_capacities()

    # Iterate through all components: Generators, Links, etc.
    for c, attr in nominal_attrs.items():
        src = source_network.components[c]
        tgt = target_network.components[c]

        common = tgt.static.index.intersection(src.static.index)
        tgt.static.loc[common, attr] = src.static.loc[common, attr]
        tgt.static.loc[common, f"{attr}_extendable"] = False

    target_network.optimize.fix_optimal_capacities()
    logger.info(
        f"Capacities in {target_network.name} overridden by capacities from {source_network.name}"
    )

    return target_network


def copy_optimized_capacities(
    source_network: pypsa.Network,
    target_network: pypsa.Network,
):
    """Copies values of expanded capacities of a network with optimized capacities of
    solved network. Works only for capacities present in both networks. Copied capacity
    won't be optimized again in target_network.

    Args:
        source_network: source, solved PyPSA Network
        target_network: target PyPSA Network

    Returns:
        target_network: target network with overridden capacities
    """

    for c, attr in nominal_attrs.items():
        src = source_network.components[c]
        tgt = target_network.components[c]

        is_extendable = src.static.loc[:, f"{attr}_extendable"]

        # Intersection is required not to duplicate existing coal power plants more than
        # once. The consequence of this is that only capacities present at both networks
        # are copied.
        common = tgt.static.index.intersection(src.static.loc[is_extendable].index)
        tgt.static.loc[common, f"{attr}"] = round(src.static.loc[common, f"{attr}_opt"])
        tgt.static.loc[common, f"{attr}_extendable"] = False
        if common.any():
            logger.debug(
                f"{c}s optimized in {source_network.name} copied to {target_network.name}: \n{', \n'.join(tgt.static.loc[common].index)}"
            )

    logger.info(
        f"Capacities optimized in {source_network.name} successfully copied to {target_network.name}"
    )

    return target_network


def copy_capacities(
    source_network: pypsa.Network,
    target_network: pypsa.Network,
    carriers: list[str],
    build_year: int,
):
    """Copies values from source network (solved) to target networks. Copies capacities
    for given carriers and build_year. E.g. solar PV small & solar PV utility from 2030.
    Works only for capacities present in both networks.

    Args:
        source_network: source, solved PyPSA Network
        target_network: target PyPSA Network
        carriers: list of carriers to copy
        build_year: year when capacity is built

    Returns:
        target_network: target network with overridden capacities
    """
    source_network.optimize.fix_optimal_capacities()

    for c in ["Generator", "Link", "Store"]:
        src = source_network.components[c]
        tgt = target_network.components[c]
        attr = nominal_attrs[c]

        is_build_year = src.static.loc[:, "build_year"] == build_year
        is_carrier = src.static.loc[:, "carrier"].isin(carriers)
        mask = is_build_year & is_carrier

        # Intersection is required not to duplicate existing coal power plants more than
        # once. The consequence of this is that only capacities present at both networks
        # are copied.
        common = tgt.static.index.intersection(src.static.loc[mask].index)
        tgt.static.loc[common, f"{attr}"] = round(src.static.loc[common, f"{attr}"])
        tgt.static.loc[common, f"{attr}_extendable"] = False
        if common.any():
            logger.debug(
                f"{c}s from {source_network.name} copied to {target_network.name}: \n{', \n'.join(tgt.static.loc[common].index)}"
            )

    logger.info(
        f"Capacities from {source_network.name} successfully copied to {target_network.name}"
    )

    return target_network
