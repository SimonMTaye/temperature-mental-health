"""Read commodity-price series from the World Bank Pink Sheet spreadsheet.

Used by _commodity_prices.py when config.COMMODITY_PRICE_SOURCE is "pink_sheet".
The "Monthly Prices" sheet has four title rows, a row of commodity names, a row
of units, then one row per month with dates written like "2007M01".
"""

import pandas as pd

from data.config import PINK_SHEET_PATH

# The hard-coded series in _commodity_prices.py come from this release. Later
# releases can revise past prices, which would silently change results.
EXPECTED_RELEASE = "Updated on January 06, 2025"

RELEASE_ROW = 3
NAME_ROW = 4
FIRST_DATA_ROW = 6

FIRST_YEAR = 2007
LAST_YEAR = 2015


def read_monthly_prices_sheet() -> pd.DataFrame:
    """Read the raw "Monthly Prices" sheet with no header handling."""
    return pd.read_excel(PINK_SHEET_PATH, sheet_name="Monthly Prices", header=None)


def check_release(sheet: pd.DataFrame) -> None:
    """Fail if the spreadsheet is not the release the project was built on."""
    release = sheet.iloc[RELEASE_ROW, 0]
    if release != EXPECTED_RELEASE:
        raise ValueError(
            f"{PINK_SHEET_PATH.name} says {release!r}, expected {EXPECTED_RELEASE!r}."
        )


def monthly_series(sheet: pd.DataFrame, commodity: str) -> dict[tuple[int, int], float]:
    """Return one commodity's prices as {(year, month): price} for the study years."""
    column = sheet.iloc[NAME_ROW].tolist().index(commodity)
    rows = sheet.iloc[FIRST_DATA_ROW:]
    prices = {}
    for date, price in zip(rows[0], rows[column]):
        year, month = int(date[:4]), int(date[5:])
        if FIRST_YEAR <= year <= LAST_YEAR:
            prices[(year, month)] = float(price)
    return prices


def read_palm_price() -> dict[tuple[int, int], float]:
    """Monthly palm-oil price (Malaysia FOB, USD/MT), 2007-2015."""
    sheet = read_monthly_prices_sheet()
    check_release(sheet)
    return monthly_series(sheet, "Palm oil")
