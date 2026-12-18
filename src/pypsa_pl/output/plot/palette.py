from collections.abc import Iterable
from dataclasses import dataclass

import pandas as pd
import pypsa


@dataclass(frozen=True)
class Palette:
    order: pd.Index
    colors: dict[str, str]

    @classmethod
    def from_network(cls, network: pypsa.Network) -> "Palette":
        return cls.from_carrier_tables([network.carriers.static[["order", "color"]]])

    @classmethod
    def from_networks(cls, networks: Iterable[pypsa.Network]) -> "Palette":
        """Union of carriers across several networks, ordered by each
        carrier's minimum `order` value across them.

        Use this (rather than `from_network` on just one of the networks)
        when comparing scenarios: different runs can have different
        carriers (e.g. retired or newly-built technologies), and picking
        one network's table arbitrarily risks missing or misordering a
        carrier that only appears in another scenario.
        """
        return cls.from_carrier_tables(
            n.carriers.static[["order", "color"]] for n in networks
        )

    @classmethod
    def from_carrier_tables(cls, tables: Iterable[pd.DataFrame]) -> "Palette":
        """Like `from_networks`, but from already-extracted
        `network.carriers.static[["order", "color"]]` tables rather than
        whole networks - e.g. `Study` keeps only this tiny table per
        scenario rather than holding every solved network in memory for
        the study's lifetime just to be able to build a palette later.
        """
        df = pd.concat(tables)
        grouped = df.groupby(df.index)
        df = pd.DataFrame(
            {"order": grouped["order"].min(), "color": grouped["color"].first()}
        )
        df = df.sort_values("order")
        return cls(order=df.index, colors=df["color"].to_dict())
