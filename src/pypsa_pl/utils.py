import pandas as pd

from pypsa_pl.config import FileFormat, SimulationConfig


def get_network_file_name(config: SimulationConfig, name: str) -> str:
    match config.network_file_format:
        case FileFormat.CSV:
            return name
        case FileFormat.NC:
            return f"{name}.{config.network_file_format.value}"
        case _:
            raise NotImplementedError(
                f"{config.network_file_format.value} is not recognized network file format!"
            )


def change_nans_to_empty_strings(
    df: pd.DataFrame, cols: list[str] | None = None
) -> pd.DataFrame:
    """Patch nans with empty string. By default, all columns get patched.
    Args:
        df (pd.DataFrame): dataframe to patch
        cols (list[str], optional): list of column names to patch. Defaults to None.
    Returns:
        pd.DataFrame: patched dataframe
    """
    if cols is None:
        return df.fillna("")
    df[cols] = df[cols].fillna("")
    return df


def check_columns_for_nans(
    df: pd.DataFrame, cols_to_check: list[str], input_data_name: str
):
    """Check given columns for nan values.
    Args:
        df (pd.DataFrame): dataframe to check
        cols_to_check (list[str]): list of column names to check
        input_data_name (str): descriptive name of the dataset, used only for error
        message.
    Raises:
        pd.errors.DataError
    """
    columns_with_nans = []
    for x in cols_to_check:
        if df[x].isna().any():
            columns_with_nans.append(x)
    if columns_with_nans:
        raise pd.errors.DataError(
            f"NaN values found in required attribute(s) {columns_with_nans} of {input_data_name} input data!"
        )


def check_column_for_duplicate_rows(col: pd.Series, input_data_name: str):
    """Check given column (series) for duplicate values, raise error if they exist.
    Args:
        col (pd.Series): column to be checked
        input_data_name (str): descriptive name of the dataset, used only for error
        message.
    Raises:
        pd.errors.DataError
    """
    if col.duplicated().any():
        duplicates = col[col.duplicated()].unique()
        raise pd.errors.DataError(
            f"Duplicates found in {input_data_name} input data: {col.name} - {duplicates}!"
        )
