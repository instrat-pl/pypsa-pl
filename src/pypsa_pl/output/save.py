import logging
from pathlib import Path

import pandas as pd
from matplotlib.figure import Figure

logger = logging.getLogger(__name__)


def save_fig(fig: Figure, output_path: Path, filename: str):
    """Save figure (matplotlib)

    Args:
        fig: matplotlib Figure
        output_path: path to save a file
        filename: name of a file
    """
    output_path.expanduser().mkdir(exist_ok=True, parents=True)
    fig.savefig(output_path / filename, bbox_inches="tight")
    logger.debug(f"Figure '{filename}' saved to '{output_path}'")


def save_csv(df: pd.DataFrame, output_path: Path, filename: str):
    """Save dataframe as csv

    Args:
        df: DataFrame
        output_path: path to save a file
        filename: name of a file
    """
    output_path.expanduser().mkdir(exist_ok=True, parents=True)
    df.to_csv(output_path / filename)
    logger.debug(f"File '{filename}' saved to '{output_path}'")
