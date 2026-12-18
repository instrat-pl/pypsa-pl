"""Simple (non-stacked) line chart, for quantities that aren't naturally a
sum of categories - e.g. a price or a shadow price over time."""

import matplotlib as mpl
import matplotlib.pyplot as plt

from pypsa_pl.output.consts import RESULT_COLUMN_NAME
from pypsa_pl.output.plot._util import resolve_category_order
from pypsa_pl.output.plot.config import PlotSpec
from pypsa_pl.output.plot.style import default_palette, mpl_style
from pypsa_pl.output.result import Result


@mpl.rc_context(mpl_style)
def line(result: Result, spec: PlotSpec | None = None) -> mpl.figure.Figure:
    spec = spec if spec is not None else PlotSpec()
    df = spec.filter_categories(result.df)
    df = spec.remap_categories(df)

    y_label = spec.y_label if spec.y_label is not None else result.unit
    colors = spec.resolved_colors()

    fig, ax = plt.subplots(figsize=spec.figsize)

    if spec.category in df.columns and df[spec.category].nunique() > 1:
        category_order = resolve_category_order(
            df, spec.category, spec.resolved_order()
        )
        pivot = df.pivot_table(
            index=spec.x, columns=spec.category, values=RESULT_COLUMN_NAME
        )
        pivot = pivot.sort_index().reindex(columns=category_order)
        pivot.plot.line(ax=ax)
        for handle, category in zip(ax.get_lines(), pivot.columns):
            handle.set_color(colors.get(category, default_palette[0]))
    else:
        series = df.set_index(spec.x)[RESULT_COLUMN_NAME].sort_index()
        ax.plot(series.index, series.to_numpy(), color=default_palette[0])

    ax.set_title(spec.title or result.title)
    ax.set_xlabel(spec.x_label)
    ax.set_ylabel(y_label)
    if spec.ylim is not None:
        ax.set_ylim(*spec.ylim)
    ax.grid(axis="y")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="x", which="major", bottom=True)

    return fig
