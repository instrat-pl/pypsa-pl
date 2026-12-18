"""Stacked area chart: one function, driven entirely by `PlotSpec`.

Replaces `plot_hourly_generation`/`plot_area` (single scenario) and
`plot_multi_area` (comparison - one vertically-stacked panel per scenario,
via `spec.facet`) with the same call.
"""

import matplotlib as mpl
import matplotlib.pyplot as plt
import pandas as pd

from pypsa_pl.output.consts import RESULT_COLUMN_NAME
from pypsa_pl.output.plot._annotate import add_split_legend
from pypsa_pl.output.plot._util import (
    ordered_unique,
    resolve_category_order,
    resolve_plot_colors,
)
from pypsa_pl.output.plot.config import PlotSpec
from pypsa_pl.output.plot.style import default_size, mpl_style
from pypsa_pl.output.result import Result

# Fraction of the figure width left of which faceted panels are laid out,
# with the figure-level legend starting right at this boundary (see
# _area_faceted) - shared so the two stay in sync and no gap opens up
# between the panels and the legend.
_FACETED_PANEL_RIGHT = 0.78


@mpl.rc_context(mpl_style)
def area(result: Result, spec: PlotSpec | None = None) -> mpl.figure.Figure:
    spec = spec if spec is not None else PlotSpec()
    df = spec.filter_categories(result.df)
    df = spec.remap_categories(df)

    y_label = spec.y_label if spec.y_label is not None else result.unit
    ylim = spec.ylim if spec.ylim is not None else _auto_ylim(df, spec)

    if spec.facet:
        fig = _area_faceted(df, result, spec, y_label, ylim)
    else:
        fig, ax = plt.subplots(figsize=spec.figsize)
        _draw_area(ax, df, spec, ylim, show_legend=spec.legend.show)
        ax.set_title(spec.title or result.title)
        ax.set_xlabel(spec.x_label)
        ax.set_ylabel(y_label)
        if spec.zero_line:
            _zero_line(ax)
        _format_x_axis(ax, df[spec.x])

    return fig


def _area_faceted(
    df, result: Result, spec: PlotSpec, y_label: str, ylim
) -> mpl.figure.Figure:
    facet_values = ordered_unique(df[spec.facet])
    n = max(len(facet_values), 1)
    # Not sharex=True: facets being compared can be different *years* (e.g.
    # facet="scenario" across a multi-year sweep), so each panel's snapshots
    # can span an entirely different, non-overlapping calendar range - each
    # needs its own independent, correctly-ticked x-axis.
    fig, axes = plt.subplots(
        n, 1, figsize=(spec.figsize[0], spec.figsize[1] * n), squeeze=False
    )
    axes = axes[:, 0]
    legend_idx = len(facet_values) // 2

    for i, (ax, value) in enumerate(zip(axes, facet_values)):
        sub_df = df[df[spec.facet] == value]
        _draw_area(
            ax,
            sub_df,
            spec,
            ylim,
            show_legend=(spec.legend.show and i == legend_idx),
            # Host the split legend on the whole Figure, not this one panel's
            # Axes: a short panel (small spec.figsize) otherwise bounds the
            # legend's available height and compresses/overlaps its entries,
            # regardless of how tall the overall figure is.
            legend_host=fig,
            legend_anchor_x=_FACETED_PANEL_RIGHT,
        )
        ax.set_ylabel(str(value))
        ax.set_xlabel(None)
        if spec.zero_line:
            _zero_line(ax)
        _format_x_axis(ax, sub_df[spec.x])

    fig.suptitle(spec.title or result.title, fontsize=default_size + 4)
    fig.supylabel(y_label)
    # Reserve the right ~22% of the figure for the figure-level legend -
    # tight_layout() has no visibility into a Figure-hosted legend (unlike
    # one added to an Axes via add_artist), so it wouldn't otherwise leave
    # any room for it and the legend would overlap the rightmost panel.
    right = _FACETED_PANEL_RIGHT if spec.legend.show else 1
    fig.tight_layout(rect=(0, 0, right, 1))
    return fig


def _draw_area(
    ax: mpl.axes.Axes,
    df,
    spec: PlotSpec,
    ylim,
    show_legend: bool,
    legend_host: mpl.axes.Axes | mpl.figure.Figure | None = None,
    legend_anchor_x: float = 1.0,
) -> None:
    category_order = resolve_category_order(df, spec.category, spec.resolved_order())
    colors = spec.resolved_colors()

    pivot = df.pivot_table(
        index=spec.x,
        columns=spec.category,
        values=RESULT_COLUMN_NAME,
        aggfunc="sum",
        fill_value=0,
    )
    pivot = pivot.sort_index().reindex(columns=category_order)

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

        subdf.plot.area(
            ax=ax,
            color=resolve_plot_colors(colors, subdf.columns),
            ylim=ylim,
            linewidth=0,
            legend=True,
        )

        if show_legend:
            add_split_legend(
                ax,
                sign,
                n_cat,
                spec.legend.max_characters,
                host=legend_host,
                anchor_x=legend_anchor_x,
            )
            # plot.area(..., legend=True) leaves its own default legend on
            # `ax`; when hosting the real one elsewhere, drop that leftover
            # so it doesn't show up as a second, unstyled legend on top.
            if (
                legend_host is not None
                and legend_host is not ax
                and ax.get_legend() is not None
            ):
                ax.get_legend().remove()
        elif ax.get_legend() is not None:
            ax.get_legend().remove()

    ax.grid(axis="y")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="x", which="major", bottom=True)


def _auto_ylim(df, spec: PlotSpec) -> tuple[float, float]:
    # Facets can share the same x value (e.g. facet="scenario" with several
    # scenarios in the same year, all plotted over the same May 14-21 week):
    # index on facet too, or pivot_table's aggfunc="sum" would silently add
    # those scenarios' values together and wildly inflate the shared ylim.
    index = [spec.facet, spec.x] if spec.facet else spec.x
    pivot = df.pivot_table(
        index=index,
        columns=spec.category,
        values=RESULT_COLUMN_NAME,
        aggfunc="sum",
        fill_value=0,
    )
    neg_min = pivot[pivot < 0].sum(axis=1).min()
    pos_max = pivot[pivot > 0].sum(axis=1).max()
    # -23.5 // 5 * 5 = -25 ; (23.5 // 5 + 1) * 5 = 25 - round outward to a
    # multiple of 5 so the stacked total never touches the frame.
    ylim_min = 0.0 if pd.isna(neg_min) else neg_min // 5 * 5
    ylim_max = 0.0 if pd.isna(pos_max) else (pos_max // 5 + 1) * 5
    return ylim_min, ylim_max


def _zero_line(ax: mpl.axes.Axes) -> None:
    ax.axhline(
        y=0,
        linestyle="--",
        color=mpl_style["axes.edgecolor"],
        linewidth=mpl_style["axes.linewidth"],
    )


def _format_x_axis(ax: mpl.axes.Axes, x: pd.Series) -> None:
    """Tick a datetime x-axis at midnight boundaries, formatted "dd.mm".

    Replaces matplotlib's default datetime ticks. No time-of-day part: every
    tick is midnight by construction, so "00:00" would be redundant. A no-op
    when `x` isn't a datetime axis.

    Args:
        ax: axes whose x-axis is reformatted.
        x: the plotted x values.
    """
    if not pd.api.types.is_datetime64_any_dtype(x):
        return
    values = pd.DatetimeIndex(sorted(x.unique()))
    ticks = values[values.hour == 0]
    if len(ticks) == 0:
        return
    ax.set_xticks(ticks)
    ax.set_xticklabels(ticks.strftime("%d.%m"))
