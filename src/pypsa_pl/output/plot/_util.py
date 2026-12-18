from itertools import cycle

import pandas as pd

from pypsa_pl.output.plot.style import default_palette


def ordered_unique(series: pd.Series) -> list:
    """Distinct values of `series` in order of first appearance."""
    return list(dict.fromkeys(series))


def resolve_category_order(
    df: pd.DataFrame, category: str, order: list[str] | None
) -> list[str]:
    """The category values actually present in `df`, in `order` if given
    (filtered down to what's present), else in order of first appearance."""
    present = set(df[category])
    if order is not None:
        ordered = [c for c in order if c in present]
        # Any present value the given order doesn't know about is appended
        # rather than silently dropped.
        ordered += [c for c in ordered_unique(df[category]) if c not in set(ordered)]
        return ordered
    return ordered_unique(df[category])


def resolve_plot_colors(colors: dict[str, str], columns) -> dict[str, str] | None:
    """A color for every one of `columns`, safe to pass straight to
    `DataFrame.plot.bar/area(color=...)`.

    pandas treats an empty *or* partial `color` dict as "the user wants
    per-column colors" and raises `KeyError` for any column missing from it,
    rather than falling back to the default cycle - so an empty `colors`
    (no Palette/explicit colors given) must become `None` here, and a
    partial one must have its gaps filled, or plotting a Result with no
    styling configured would crash.
    """
    if not colors:
        return None
    fallback = cycle(default_palette)
    return {col: colors[col] if col in colors else next(fallback) for col in columns}
