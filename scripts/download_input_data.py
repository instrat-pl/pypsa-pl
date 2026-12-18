"""Download input data tables from Google Sheets.

Requires the ``gspread`` package (install with ``uv add gspread``) and
Google Sheets API credentials configured for your account.  The URLs
below point to the project's internal spreadsheets — replace them with
your own if you maintain a separate dataset.
"""

import logging

import gspread
import pandas as pd

from pypsa_pl.config import SimulationConfig, configure_logging

logger = logging.getLogger(__name__)


def gsheet_to_df(url, sheet_name):
    gc = gspread.oauth()
    gs = gc.open_by_url(url)
    logger.info(f'Downloading table {sheet_name} from "{gs.title}"')
    ws = gs.worksheet(sheet_name)
    df = pd.DataFrame(ws.get_all_records())
    df = df.replace("", pd.NA)
    return df


def ignore_commented_rows_columns(df):
    df = df.loc[
        ~df.iloc[:, 0].fillna(" ").str.startswith("#"), ~df.columns.str.startswith("#")
    ]
    return df


# Private google sheet URLs
urls = {
    "technology_carrier_definitions": "https://docs.google.com/spreadsheets/d/1X_Zr7vN87JLJYv_OutIFNQQ3QpqqkErsZW8yxXY87eg",
    "technology_data": "https://docs.google.com/spreadsheets/d/1rd5f3ULjuL_JrLCon7iF1G9DwszwlWzMesJyoec35wg",
    "fuel_data": "https://docs.google.com/spreadsheets/d/17Iuec_Bv-Pzp46oXFE75nENyf9hQZ_-ZF0bjbEgR8uY",
    # "installed_capacity": "https://docs.google.com/spreadsheets/d/1Dqpq5Dql_KRqH5qjiybirabdAQ2Fyr5Y_kOyvvs3r9E",
    "installed_capacity": "https://docs.google.com/spreadsheets/d/1QLbZG4sZZoGiM34BHU9RO-CRWdecxE285wR95w7h-tg",
    "capacity_addition_potentials": "https://docs.google.com/spreadsheets/d/1ORVVpnAnjigfRNSUdcmGVPgzkCxQA5VU4R_eLImOeTs",
    "annual_energy_volumes": "https://docs.google.com/spreadsheets/d/1GtZNxzg8Ziczvgss9B-VItJznqv_4XfVHE1TfsYdLDA",
}


def download_input_data(config: SimulationConfig):
    config.inputs_static_dir.mkdir(exist_ok=True)
    # Uncomment needed tables
    for name, table in [
        # # *** (1) technology_carrier_definitions ***
        ("technology_carrier_definitions", "power grid"),
        ("technology_carrier_definitions", "district heating"),
        ("technology_carrier_definitions", "buildings"),
        ("technology_carrier_definitions", "industry"),
        # # *** (2) technology_data ***
        ("technology_data", "instrat_2026"),
        # # *** (3) fuel_data ***
        ("fuel_data", "instrat_2026"),
        # # *** (4) installed_capacity ***
        ("installed_capacity", "main"),
        ("installed_capacity", "WA"),
        ("installed_capacity", "WD"),
        ("installed_capacity", "coal_opt"),
        ("installed_capacity", "PSE_econ"),
        ("installed_capacity", "PSE_tech"),
        # # *** (5) annual_energy_volumes ***
        ("annual_energy_volumes", "historical"),
        ("annual_energy_volumes", "PSE"),
        # # *** (6) capacity_addition_potentials ***
        ("capacity_addition_potentials", "instrat_projection"),
    ]:
        df = gsheet_to_df(urls[name], sheet_name=table)
        df = ignore_commented_rows_columns(df)
        df.to_csv(config.inputs_static_dir / f"{name}={table}.csv", index=False)


if __name__ == "__main__":
    configure_logging()
    config = SimulationConfig(scenario_name="instrat", year=2025)

    download_input_data(config)
