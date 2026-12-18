"""Declarative plot configuration.

`PlotSpec` (plus `LabelSpec`/`LegendSpec`) is what replaces the long,
drifting parameter lists of the pre-refactor `plotting/*.py` functions
(`x_var`, `cat_var`, `cat_order`, `cat_colors`, `label_digits`,
`label_threshold`, `label_commas`, `show_total_label`, `bar_width`,
`figsize`, `ylim`, ...). Every plot function in `output.plot` takes exactly
one `Result` and one `PlotSpec`; defaults come from the spec, overrides are
a matter of constructing a different spec rather than adding a new
parameter.
"""

from pydantic import BaseModel, ConfigDict, Field

from pypsa_pl.output.plot.palette import Palette


class LabelSpec(BaseModel):
    show: bool = True
    show_total: bool = True
    digits: int = 1
    # Bars/segments smaller than this (in data units) get no value label -
    # avoids clutter from near-invisible slivers. 0 shows every label.
    threshold: float = 0.0
    decimal_comma: bool = False


class LegendSpec(BaseModel):
    show: bool = True
    # Pad every legend to roughly this many characters wide so that, when a
    # figure has two legends (positive/negative stacks), both end up the
    # same width instead of the plot area jumping around between them.
    max_characters: int = 30


class PlotSpec(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    # Data mapping. `category` is the default stacked/colored dimension
    # because "carrier" is by far the most common one in PyPSA-PL outputs;
    # override per-plot for e.g. system_cost's "cost_type" breakdown.
    x: str = "scenario"
    category: str = "carrier"
    # One subplot per distinct value of this dimension, e.g. facet="year" to
    # compare a scenario axis within each year as separate panels. This is
    # what makes a comparison the *same* bar()/area() call as a single plot -
    # only the spec changes, not the function. Panels share one legend.
    facet: str | None = None

    # Labelling. None means "derive from the Result" at plot time.
    title: str | None = None
    x_label: str | None = ""
    y_label: str | None = None

    # Category styling. `palette`, if given, supplies `order`/`colors`
    # unless they are set explicitly. Build one with Palette.from_network()
    # (single scenario) or Palette.from_networks() (comparison, so a
    # carrier that only exists in some scenarios is still placed and
    # colored consistently).
    palette: Palette | None = None
    order: list[str] | None = None
    colors: dict[str, str] | None = None
    # Category values to exclude, e.g. virtual/bookkeeping carriers such as
    # "electricity grid" or "hydrogen".
    drop: list[str] = Field(default_factory=list)
    # Category values whose name *starts with* one of these are also
    # excluded, e.g. "distribution" to drop "distribution EHV-HMV" and
    # "distribution HMV-LV" without enumerating every such carrier.
    drop_prefixes: tuple[str, ...] = Field(default_factory=tuple)
    # Merge specific category values into one, for this plot only - e.g.
    # {"solar PV small": "solar PV", "solar PV utility": "solar PV"} draws
    # a single "solar PV" stack segment/legend entry summing both. The
    # underlying Result (and its CSV) is untouched - only this plot's totals
    # are aggregated; build the mapping with `category_groups()` below if
    # writing it the other way around ({"solar PV": [...members...]}) reads
    # more naturally. A category value absent from this mapping keeps its
    # own name.
    category_groups: dict[str, str] = Field(default_factory=dict)

    # Layout.
    figsize: tuple[float, float] = (5, 7)
    ylim: tuple[float, float] | None = None
    bar_width: float = 0.8
    xticks_rotation: float = 0.0
    # Dashed horizontal line at y=0 - useful whenever the data can be
    # negative (capacity additions, peak-load balance, ...).
    zero_line: bool = False

    # bar() only: break up many x categories (e.g. a 12-scenario sweep) into
    # visually separated clusters on the *same* axes - a lighter-weight
    # alternative to `facet` (which gives each cluster its own subplot, its
    # own y-axis gridlines, and needs a legend-placement choice). Set at
    # most one of the two:
    #   gap_every=4      -> a gap after every 4th x category
    #   gap_by="year"    -> a gap wherever the next x category has a
    #                       different value of this column (e.g. group a
    #                       "scenario" axis visually by "year")
    gap_every: int | None = None
    gap_by: str | None = None
    gap_width: float = 0.5

    labels: LabelSpec = Field(default_factory=LabelSpec)
    legend: LegendSpec = Field(default_factory=LegendSpec)

    def resolved_order(self) -> list[str] | None:
        if self.order is not None:
            order = self.order
        elif self.palette is not None:
            order = list(self.palette.order)
        else:
            return None
        return (
            _grouped_order(order, self.category_groups)
            if self.category_groups
            else order
        )

    def resolved_colors(self) -> dict[str, str]:
        if self.colors is not None:
            colors = self.colors
        elif self.palette is not None:
            colors = self.palette.colors
        else:
            colors = {}
        return (
            _grouped_colors(colors, self.category_groups)
            if self.category_groups
            else colors
        )

    def filter_categories(self, df):
        """`df` with rows dropped per `drop`/`drop_prefixes`."""
        if not self.drop and not self.drop_prefixes:
            return df
        values = df[self.category].astype(str)
        keep = ~values.isin(self.drop)
        if self.drop_prefixes:
            keep &= ~values.str.startswith(self.drop_prefixes)
        return df[keep]

    def remap_categories(self, df):
        """`df` with `category` values relabelled per `category_groups` -
        rows that land on the same group name are then summed together
        wherever a plot function pivots/aggregates by `category` (each
        already sums via `pivot_table`, so this is the only change needed).
        """
        if not self.category_groups:
            return df
        df = df.copy()
        df[self.category] = df[self.category].map(
            lambda value: self.category_groups.get(value, value)
        )
        return df


def category_groups(groups: dict[str, list[str]]) -> dict[str, str]:
    """Build a `PlotSpec.category_groups` mapping from the more natural
    {group_name: [member, ...]} shape, e.g.:

        category_groups({"solar PV": ["solar PV utility", "solar PV small"]})
        == {"solar PV utility": "solar PV", "solar PV small": "solar PV"}
    """
    return {member: group for group, members in groups.items() for member in members}


def _grouped_order(order: list[str], groups: dict[str, str]) -> list[str]:
    seen = set()
    result = []
    for value in order:
        group = groups.get(value, value)
        if group not in seen:
            seen.add(group)
            result.append(group)
    return result


def _grouped_colors(colors: dict[str, str], groups: dict[str, str]) -> dict[str, str]:
    result = {}
    for value, color in colors.items():
        result.setdefault(groups.get(value, value), color)
    return result
