import pandas as pd
import pypsa
from linopy.expressions import merge


def define_parent_children_capacity_constraints(network: pypsa.Network):
    # Fix ratio of parent and children capacities
    # This constraint is effective only if both parent and child capacities are
    # extendable

    m = network.model

    nom_attrs = {
        "Generator": "p_nom",
        "Link": "p_nom",
        "Store": "e_nom",
    }

    # Gather all nominal capacities of potential parent and children components
    nom = []
    for c, nom_attr in nom_attrs.items():
        if f"{c}-{nom_attr}" not in m.variables:
            continue
        expr = m.variables[f"{c}-{nom_attr}"].to_linexpr()
        nom.append(expr)
    if len(nom) == 0:
        return
    nom = merge(nom, dim="name")

    # Identify children and formulate constraints
    lhs = []
    for c, nom_attr in nom_attrs.items():
        df = network.static(c)
        children = df[
            df[f"{nom_attr}_extendable"]
            & (df[f"{nom_attr}_max"] > df[f"{nom_attr}_min"])
            & df["parent"].isin(nom.coords["name"].values)
        ].index

        if children.empty:
            continue

        nom_child = nom.loc[children]
        nom_parent = nom.loc[df.loc[children, "parent"].values].assign_coords(
            {"name": children.rename("name")}
        )
        parent_ratio = df.loc[children, "parent_ratio"].rename_axis("name").to_xarray()
        expr = nom_child - parent_ratio * nom_parent
        lhs.append(expr)

    if len(lhs) == 0:
        return

    lhs = merge(lhs, dim="name")

    m.add_constraints(
        lhs, "==", 0, name="Component-ext-child-parent_children_capacity_constraint"
    )


def define_minimum_synchronous_generation_constraint(
    network: pypsa.Network, snapshots: pd.DatetimeIndex
):
    p_min_synchronous = network.meta.get("p_min_synchronous", 0)

    if p_min_synchronous == 0:
        return

    m = network.model
    lhs = []
    # Find components supplying to electricity buses (Stores not included)
    for component in ["Generator", "Link"]:
        df = network.static(component)
        df = df[df["is_synchronous"]]
        if df.empty:
            lhs.append(0)
            continue
        if component == "Generator":
            sign = 1
            df = df[df["sign"] > 0]
        elif component == "Link":
            # because reverse_links is True
            sign = -1
        p = sign * m[f"{component}-p"].loc[snapshots, df.index].sum("name")
        lhs.append(p)

    if not any(lhs):
        raise ValueError(
            f"p_min_synchronous={p_min_synchronous}, but no synchronous components were found"
        )

    m.add_constraints(
        sum(lhs), ">=", p_min_synchronous, name="synchronous_generation_constraint"
    )


def define_custom_constraints(network: pypsa.Network, snapshots: pd.DatetimeIndex):
    define_parent_children_capacity_constraints(network)
    define_minimum_synchronous_generation_constraint(network, snapshots)
