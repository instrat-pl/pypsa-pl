import pandas as pd


def trim_leap_year_df(df: pd.DataFrame, date_col: str) -> pd.DataFrame:
    """Trims leap years to 8760 points. Needed for often used 2012. Changes 29-02 to
    01-03 and removes 31-12, maintaining the continuity of the data. Based on code from
    process_snapshots_v4.py (repo: energy-modelling).

    Args:
        df: input dataframe
        date_col: name of the date [pd.Timestamp] column

    Raises:
        pd.errors.DataError: If the data contains more than one year

    Returns:
        trimmed dataframe
    """
    if len(years := df[date_col].dt.year.unique()) != 1:
        raise pd.errors.DataError(
            f"The data encompasses more than single year! {years}"
        )
    year = years[0]
    if len(df[date_col]) == 8784:
        df.loc[df[date_col] >= pd.Timestamp(f"{year}-02-29 00:00"), date_col] += (
            pd.Timedelta(days=1)
        )
        df = df[df[date_col].dt.year == year]
    return df
