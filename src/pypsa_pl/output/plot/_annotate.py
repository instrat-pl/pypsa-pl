"""Shared bar/area annotation helpers: value labels, totals, and the
split positive/negative legend. Private to `output.plot` - `bar()` and
`area()` both stack a "+" group of categories and a "-" group separately
(so a chart with both supply and demand carriers reads top-down as supply,
bottom-down as demand), and these functions know how to label and legend
that specific two-stack layout.

Ported from the pre-refactor `output/plotting/utils.py`.
"""

from collections.abc import Callable

import matplotlib as mpl

from pypsa_pl.output.plot.style import dark_color, default_size


def format_label(digits: int, decimal_comma: bool, threshold: float) -> Callable:
    def fmt(val: float) -> str:
        if abs(val) < threshold:
            return ""
        text = f"{val:.{digits}f}"
        return text.replace(".", ",") if decimal_comma else text

    return fmt


def calculate_luminance(rgb) -> float:
    # https://www.w3.org/TR/AERT/#color-contrast
    return rgb[0] * 0.299 + rgb[1] * 0.587 + rgb[2] * 0.114


def add_bar_value_labels(
    ax: mpl.axes.Axes,
    sign: str,
    n_cat: dict[str, int],
    *,
    digits: int,
    threshold: float,
    decimal_comma: bool,
    show_total: bool,
    horizontal: bool = False,
) -> None:
    digits = max(digits, 0)
    bar_containers = ax.containers if sign == "+" else ax.containers[n_cat["+"] :]

    # Regroup patches by bar position (rather than by category/container),
    # since a per-bar total needs every category's patch at that position.
    containers_per_bar: dict[float, dict[str, list]] = {}
    for container in bar_containers:
        for patch, value in zip(container.patches, container.datavalues):
            if value == 0:
                continue
            loc = patch.get_x() if not horizontal else patch.get_y()
            bucket = containers_per_bar.setdefault(loc, {"patches": [], "values": []})
            bucket["patches"].append(patch)
            bucket["values"].append(value)
    containers_per_bar = {
        loc: mpl.container.BarContainer(
            b["patches"],
            datavalues=b["values"],
            orientation="horizontal" if horizontal else "vertical",
        )
        for loc, b in containers_per_bar.items()
    }

    # Bars whose x-tick label is blank are spacers (e.g. between facet
    # clusters) - don't draw their patches or labels.
    axis_labels = [tick.get_text() for tick in ax.get_xticklabels()]
    bar_locs = sorted(containers_per_bar.keys())

    for axis_label, loc in zip(axis_labels, bar_locs):
        if axis_label.strip() == "":
            for patch in containers_per_bar[loc].patches:
                patch.set_visible(False)
            continue

        container = containers_per_bar[loc]
        colors = [patch.get_facecolor() for patch in container.patches]
        labels = ax.bar_label(
            container,
            fmt=format_label(digits, decimal_comma, threshold),
            label_type="center",
            fontsize=default_size - 2,
        )
        for label, color in zip(labels, colors):
            label.set(color="white" if calculate_luminance(color) < 0.5 else "black")

        if show_total:
            total = sum(container.datavalues)
            spread = max(container.datavalues) - min(container.datavalues)
            if abs(total) < 1e-3 * abs(spread):
                continue
            top_container = mpl.container.BarContainer(
                container.patches[-1:],
                datavalues=[total],
                orientation="horizontal" if horizontal else "vertical",
            )
            labels = ax.bar_label(
                top_container,
                labels=[format_label(digits, decimal_comma, 0)(total)],
                fontsize=default_size,
                fontweight="medium",
                padding=6,
            )
            for label in labels:
                label.set(color=dark_color)


def add_split_legend(
    ax: mpl.axes.Axes,
    sign: str,
    n_cat: dict[str, int],
    max_characters: int,
    *,
    host: mpl.axes.Axes | mpl.figure.Figure | None = None,
    anchor_x: float = 1.0,
) -> None:
    """Draw the "+"/"-" legend half for `sign`.

    Args:
        ax: axes whose plotted "+"/"-" stack handles and labels are read.
        sign: which half to draw, "+" or "-".
        n_cat: number of categories on each side, used to size and vertically
            position this half relative to the other.
        max_characters: width (in characters) both halves are padded to, so
            a figure with both ends up the same width instead of jumping
            around between them.
        host: what `.legend()` is called on, and what `pos` (this half's
            vertical placement) is a fraction of. Defaults to `ax` itself, so
            the split legend's total height is implicitly bounded by that one
            axes' height. Pass the containing figure instead (e.g. for a
            faceted plot whose panels are individually short) so the legend
            is sized against the whole figure - a figure's legend defaults to
            figure-fraction coordinates, unlike an axes', so no extra
            transform is needed.
        anchor_x: where the legend's left edge attaches, in `host`'s
            coordinates. Defaults to 1.0 (just past `ax`'s right edge). When
            `host` reserves less than its full width for panels (e.g. via
            `tight_layout(rect=...)`), pass that same right-boundary fraction
            here so the legend starts right where the panels end, rather than
            at the full figure edge with a gap in between.
    """
    host = host if host is not None else ax
    handles, labels = ax.get_legend_handles_labels()

    if sign == "+":
        handles, labels = handles[::-1], labels[::-1]
        pos = (n_cat["-"] + 0.5 * n_cat["+"]) / (n_cat["-"] + n_cat["+"])
    else:
        handles, labels = handles[n_cat["+"] :], labels[n_cat["+"] :]
        pos = 0.5 * n_cat["-"] / (n_cat["-"] + n_cat["+"])

    # A dummy entry keeps both legends (positive/negative) about the same
    # width - one whitespace character is ~1.5x an average character's width.
    dummy_label = " " * int(1.5 * max_characters + 0.5)
    labels.append(dummy_label)
    handles.append(mpl.patches.Patch(facecolor="none", edgecolor="none"))

    legend = host.legend(
        handles,
        labels,
        loc="center left",
        bbox_to_anchor=(anchor_x, pos),
        title=sign if n_cat["+"] > 0 and n_cat["-"] > 0 else None,
        title_fontproperties={"weight": "medium"},
        alignment="left",
        ncol=1,
    )
    # A Figure keeps every legend it's given (fig.legends); an Axes replaces
    # its legend on each .legend() call unless the previous one is retained
    # as a plain artist first.
    if host is ax and sign == "+" and n_cat["-"] > 0:
        ax.add_artist(legend).set_in_layout(True)

    if sign == "+" and n_cat["-"] == 0 and n_cat["+"] <= 1:
        if host is ax:
            ax.get_legend().remove()
        else:
            legend.remove()
