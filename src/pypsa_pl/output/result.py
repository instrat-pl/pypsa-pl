from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from pypsa_pl.output.consts import EPSILON, RESULT_COLUMN_NAME, ROUNDING_PRECISION
from pypsa_pl.output.tidy import RESERVED_COLUMNS


@dataclass
class Result:
    df: pd.DataFrame
    label: str
    unit: str = ""

    @property
    def title(self) -> str:
        return f"{self.label} [{self.unit}]" if self.unit else self.label

    @property
    def dims(self) -> list[str]:
        """Group-by dimensions in `df`, i.e. every column that isn't one of
        the reserved tidy columns (year, snapshot, scenario, value)."""
        return [c for c in self.df.columns if c not in RESERVED_COLUMNS]

    @classmethod
    def concat(cls, results: Iterable["Result"]) -> "Result":
        """Merge several Results of the *same* quantity (e.g. one per
        scenario) into one. This is what makes a scenario comparison the
        same code path as a single scenario: build one `Result` per run,
        then `Result.concat` them before plotting.
        """
        results = list(results)
        if not results:
            raise ValueError("results must be non-empty")

        labels = {r.label for r in results}
        units = {r.unit for r in results}
        if len(labels) > 1:
            raise ValueError(f"Cannot concat Results with different labels: {labels}")
        if len(units) > 1:
            raise ValueError(f"Cannot concat Results with different units: {units}")

        df = pd.concat([r.df for r in results], ignore_index=True)
        return cls(df=df, label=results[0].label, unit=results[0].unit)

    def to_csv(self, path: Path) -> None:
        path.parent.mkdir(exist_ok=True, parents=True)
        self.df["unit"] = self.unit
        self.df.to_csv(path, index=False)

    def prepare_output_values(
        self, eps: float = EPSILON, rounding_precision: int = ROUNDING_PRECISION
    ):
        """Prepare output data for csv and plots:
            * dropna
            * remove values abs < eps
            * remove infinite values
            * round
        Args:
            eps: epsilon threshold, values below are excluded. Defaults to EPSILON.
            rounding_precision: value used in round(). Defaults to ROUNDING_PRECISION.
        """
        self.df = self.df.dropna(subset=RESULT_COLUMN_NAME)
        self.df = self.df[eps < self.df[RESULT_COLUMN_NAME].abs()]
        self.df = self.df[np.isfinite(self.df[RESULT_COLUMN_NAME])]
        self.df[RESULT_COLUMN_NAME] = self.df[RESULT_COLUMN_NAME].round(
            rounding_precision
        )


def difference(
    minuend: Result, subtrahend: Result, *, label: str | None = None
) -> Result:
    """`minuend - subtrahend`, aligned on every non-value column (so e.g.
    capacity additions = final - initial capacity even when a carrier only
    appears on one side). Rows where the difference is exactly zero are
    dropped.
    """
    if minuend.unit != subtrahend.unit:
        raise ValueError(
            f"Cannot subtract Results with different units: "
            f"{minuend.unit!r} vs {subtrahend.unit!r}"
        )
    index_cols = [c for c in minuend.df.columns if c != RESULT_COLUMN_NAME]
    a = minuend.df.set_index(index_cols)[RESULT_COLUMN_NAME]
    b = subtrahend.df.set_index(index_cols)[RESULT_COLUMN_NAME]
    value = a.subtract(b, fill_value=0)
    df = value[value != 0].rename(RESULT_COLUMN_NAME).reset_index()
    return Result(df=df, label=label or minuend.label, unit=minuend.unit)
