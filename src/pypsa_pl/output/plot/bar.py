"""Stacked bar chart: one function, driven entirely by `PlotSpec`.

Replaces the ~7 near-identical `plot_*` functions in `output/plotting/`
(installed capacity, capacity additions, annual energy flow, fuel
consumption, system cost, emissions, peak-load balance) - each ended with
the same get_order_and_colors -> plot_bar -> set_xlabel -> set_ylim ->
axhline sequence, differing only in which columns and thresholds they used.
That difference is now what `PlotSpec` carries.

Faceting (`spec.facet`) replaces splitting a comparison into separate
subplots: pass a `Result` covering several scenarios and set `facet` to
whichever dimension should get its own panel. `spec.gap_every`/`gap_by`
replace `plot_multi_bar`'s ad-hoc pixel-math x-tick gap-insertion for the
lighter-weight case - clustering many x categories with visual breaks on
one shared axes instead of separate panels.
"""

import matplotlib as mpl
import matplotlib.pyplot as plt

from pypsa_pl.output.consts import RESULT_COLUMN_NAME
from pypsa_pl.output.plot._annotate import add_bar_value_labels, add_split_legend
from pypsa_pl.output.plot._util import (
    ordered_unique,
    resolve_category_order,
    resolve_plot_colors,
)
from pypsa_pl.output.plot.config import PlotSpec
from pypsa_pl.output.plot.style import mpl_style
from pypsa_pl.output.result import Result


@mpl.rc_context(mpl_style)
def bar(result: Result, spec: PlotSpec | None = None) -> mpl.figure.Figure:
    spec = spec if spec is not None else PlotSpec()
    df = spec.filter_categories(result.df)
    df = spec.remap_categories(df)

    y_label = spec.y_label if spec.y_label is not None else result.unit

    if spec.facet:
        fig = _bar_faceted(df, result, spec, y_label)
    else:
        fig, ax = plt.subplots(figsize=spec.figsize)
        _draw_bar(ax, df, spec)
        _finish_axes(ax, spec, title=spec.title or result.title, y_label=y_label)

    return fig


def _bar_faceted(df, result: Result, spec: PlotSpec, y_label: str) -> mpl.figure.Figure:
    facet_values = ordered_unique(df[spec.facet])
    n = max(len(facet_values), 1)
    fig, axes = plt.subplots(
        1, n, figsize=(spec.figsize[0] * n, spec.figsize[1]), sharey=True, squeeze=False
    )
    axes = axes[0]

    for i, (ax, value) in enumerate(zip(axes, facet_values)):
        sub_df = df[df[spec.facet] == value]
        _draw_bar(ax, sub_df, spec, show_legend=(i == len(facet_values) - 1))
        _finish_axes(ax, spec, title=str(value), y_label=y_label if i == 0 else None)

    fig.suptitle(spec.title or result.title)
    fig.tight_layout()
    return fig


def _draw_bar(ax: mpl.axes.Axes, df, spec: PlotSpec, show_legend: bool = True) -> None:
    category_order = resolve_category_order(df, spec.category, spec.resolved_order())
    colors = spec.resolved_colors()

    pivot = df.pivot_table(
        index=spec.x,
        columns=spec.category,
        values=RESULT_COLUMN_NAME,
        aggfunc="sum",
        fill_value=0,
    )
    pivot = pivot.reindex(index=ordered_unique(df[spec.x]), columns=category_order)
    boundaries = _gap_boundaries(df, list(pivot.index), spec)

    cats = {
        "+": pivot.columns[(pivot > 0).any()],
        "-": pivot.columns[(pivot < 0).any()],
    }
    n_cat = {sign: len(cats[sign]) for sign in ("+", "-")}

    for sign in ("+", "-"):
        subdf = pivot[cats[sign]].copy()
        if subdf.empty:
            continue
        subdf[subdf < 0 if sign == "+" else subdf > 0] = 0

        n_containers_before = len(ax.containers)
        subdf.plot.bar(
            stacked=True,
            ax=ax,
            color=resolve_plot_colors(colors, subdf.columns),
            linewidth=mpl_style["patch.linewidth"],
            edgecolor=mpl_style["patch.edgecolor"],
            width=spec.bar_width,
            rot=0,
            legend=True,
        )
        # Shift this sign's bars into their gapped positions *before*
        # labeling: ax.bar_label() (inside add_bar_value_labels) reads each
        # patch's current x/width to place its annotation, so labels only
        # land on their bars if the shift happens first.
        _shift_patches(
            ax.containers[n_containers_before:],
            spec.bar_width,
            boundaries,
            spec.gap_width,
        )

        if spec.labels.show:
            add_bar_value_labels(
                ax,
                sign,
                n_cat,
                digits=spec.labels.digits,
                threshold=spec.labels.threshold,
                decimal_comma=spec.labels.decimal_comma,
                show_total=spec.labels.show_total,
            )
        if spec.legend.show and show_legend:
            add_split_legend(ax, sign, n_cat, spec.legend.max_characters)
        elif ax.get_legend() is not None:
            ax.get_legend().remove()

    ax.grid(axis="y")
    ax.spines["left"].set_visible(False)

    _shift_ticks(ax, boundaries, spec.gap_width)
    _rotate_xticks(ax, spec.xticks_rotation)


def _gap_boundaries(df, x_order: list, spec: PlotSpec) -> list[int]:
    """Indices into `x_order` after which a visual gap should be opened."""
    if spec.gap_every:
        return list(range(spec.gap_every - 1, len(x_order) - 1, spec.gap_every))
    if spec.gap_by:
        value_of = df.drop_duplicates(subset=[spec.x]).set_index(spec.x)[spec.gap_by]
        values = [value_of[x] for x in x_order]
        return [i for i in range(len(values) - 1) if values[i] != values[i + 1]]
    return []


def _shift_patches(
    containers, bar_width: float, boundaries: list[int], gap_width: float
) -> None:
    """Shift `containers`' bars past each boundary index by `gap_width`,
    opening a visual gap there. Bars sit at the same integer x positions
    pandas assigned the categories (0, 1, 2, ...); `_shift_ticks` applies
    the identical shift to the tick marks once all bars are placed.
    """
    if not boundaries:
        return
    for container in containers:
        for patch in container.patches:
            center = round(patch.get_x() + bar_width / 2)
            patch.set_x(
                patch.get_x() + gap_width * sum(1 for b in boundaries if b < center)
            )


def _rotate_xticks(ax: mpl.axes.Axes, rotation: float):
    if rotation < 1:
        return
    ticks = ax.get_xticks()
    tick_labels = [label.get_text() for label in ax.get_xticklabels()]
    ax.set_xticks(ticks, tick_labels, rotation=rotation)


def _shift_ticks(ax: mpl.axes.Axes, boundaries: list[int], gap_width: float) -> None:
    if not boundaries:
        return

    def shift_for(position: float) -> float:
        return gap_width * sum(1 for b in boundaries if b < round(position))

    ticks = ax.get_xticks()
    tick_labels = [label.get_text() for label in ax.get_xticklabels()]
    ax.set_xticks([tick + shift_for(tick) for tick in ticks], tick_labels)

    xmin, xmax = ax.get_xlim()
    ax.set_xlim(xmin, xmax + gap_width * len(boundaries))


def _finish_axes(
    ax: mpl.axes.Axes, spec: PlotSpec, title: str, y_label: str | None
) -> None:
    ax.set_title(title)
    ax.set_xlabel(spec.x_label)
    ax.set_ylabel(y_label)
    if spec.ylim is not None:
        ax.set_ylim(*spec.ylim)
    if spec.zero_line:
        ax.axhline(
            y=0,
            linestyle="--",
            color=mpl_style["axes.edgecolor"],
            linewidth=mpl_style["axes.linewidth"],
        )
