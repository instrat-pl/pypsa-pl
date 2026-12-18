"""Matplotlib style shared by every plot function in `output.plot`.

Deliberately independent from `output/plotting/config.py` (the pre-refactor
module) so `output.plot` has no dependency on the legacy `output/plotting`
tree, which is kept around only for backward compatibility.
"""

from cycler import cycler

default_size = 10
dark_color = "#231f20"
light_color = "#6c7178"
bg_color = "#dcddde"
default_palette = [
    "#c1843d",
    "#535ce3",
    "#d9d9d9",
    "#212121",
    "#2979ff",
    "#01e677",
    "#e040fb",
    "#4b7689",
]

mpl_style = {
    "axes.axisbelow": True,
    "axes.edgecolor": dark_color,
    "axes.grid": False,
    "axes.grid.axis": "y",
    "axes.labelcolor": light_color,
    "axes.labelsize": default_size,
    "axes.labelweight": "regular",
    "axes.linewidth": 0.5,
    "axes.prop_cycle": cycler("color", default_palette),
    "axes.titlesize": default_size + 2,
    "axes.titleweight": "medium",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.titlesize": default_size + 2,
    "figure.dpi": 120,
    "font.family": "sans-serif",
    "font.sans-serif": ["Work Sans", "DejaVu Sans", "Arial", "sans-serif"],
    "font.size": default_size,
    "font.weight": "regular",
    "grid.color": bg_color,
    "grid.linewidth": 0.5,
    "legend.fontsize": default_size - 2,
    "legend.title_fontsize": default_size,
    "legend.frameon": False,
    "lines.linewidth": 1.5,
    "lines.markersize": 6,
    "patch.edgecolor": dark_color,
    "patch.linewidth": 0.0,
    "xtick.bottom": False,
    "xtick.color": light_color,
    "xtick.labelsize": default_size - 2,
    "xtick.major.width": 0.5,
    "xtick.major.size": 6,
    "xtick.minor.width": 0.5,
    "xtick.minor.size": 4,
    "ytick.left": False,
    "ytick.color": light_color,
    "ytick.labelsize": default_size,
    "ytick.major.width": 0.5,
    "ytick.major.size": 6,
    "ytick.minor.width": 0.5,
    "ytick.minor.size": 4,
}
