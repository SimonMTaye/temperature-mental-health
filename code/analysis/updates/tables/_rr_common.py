"""Shared controls and inference helpers for the appendix and the equality tests."""


import numpy as np
import pandas as pd
from data.config import GENERATED_DATA
from library.table_builder import coefficient_rows

INPUT = GENERATED_DATA / "30_analysis_table_input.parquet"
CONTROL_LIST = [
    "age",
    "female",
    "edu_yrs_nullable",
    "married",
    "widowed",
    "divorced",
    "ethnicity_nullable",
    "religion_nullable",
]
CONTROLS = " + ".join(CONTROL_LIST)
CATEGORICAL = ["ethnicity_nullable", "religion_nullable", "ethnicity", "religion"]
CLUSTER = {"CRV1": "kabupaten_full_code"}
HEATS = ["tmean_7d", "wetbulb_7d"]


def as_categories(df: pd.DataFrame) -> pd.DataFrame:
    """Store the categorical control codes as strings (missing stays missing)."""
    for column in CATEGORICAL:
        if column in df.columns and pd.api.types.is_numeric_dtype(df[column]):
            values = df[column]
            df[column] = values.astype("Int64").astype(str).where(values.notna())
    return df


def load() -> pd.DataFrame:
    df = as_categories(pd.read_parquet(INPUT))
    df["ifls5"] = (df["wave"] == "IFLS5").astype(int)
    return df


def term(model, parts: set) -> pd.Series:
    """Row of model.tidy() for the interaction made of exactly these variables."""
    tidy = model.tidy()
    matches = [name for name in tidy.index if set(name.split(":")) == set(parts)]
    assert len(matches) == 1, (parts, matches)
    return tidy.loc[matches[0]]


def drop_singletons(df: pd.DataFrame, cells: list) -> pd.DataFrame:
    """Drop rows that are alone in any of the given fixed-effect cells, repeatedly."""
    while True:
        keep = pd.Series(True, index=df.index)
        for cell in cells:
            keep &= df.groupby(cell)["pidlink"].transform("size") > 1
        if keep.all():
            return df
        df = df.loc[keep]


class Results:
    """Store estimates and sample counts by row and column."""

    def __init__(self, table: str):
        self.table, self.rows = table, []

    def add(self, item: str, estimate=np.nan, se=np.nan, p=np.nan, n=np.nan) -> None:
        self.rows.append(
            dict(table=self.table, item=item, estimate=estimate, se=se, p=p, n=n)
        )

    def add_row(self, item: str, row: pd.Series, n=np.nan) -> None:
        self.add(item, row["Estimate"], row["Std. Error"], row["Pr(>|t|)"], n)

    def frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.rows).set_index("item")


def regression_stats(results: pd.DataFrame, items: list[str]) -> list[tuple]:
    """(estimate, se, p) of each item, the input of coefficient_rows()."""
    return [tuple(results.loc[item, ["estimate", "se", "p"]]) for item in items]


def counts(results: pd.DataFrame, items: list[str]) -> list[int]:
    return [int(results.loc[item, "n"]) for item in items]


PANEL_TITLES = {
    "tmean_7d": "7-day mean Temperature",
    "wetbulb_7d": "7-day mean Wet-bulb",
}


def panel_rows(title: str, n_columns: int, label: str, stats: list[tuple]) -> str:
    """A titled panel with one coefficient row and its standard errors."""
    coefficients, standard_errors = coefficient_rows(label, stats)
    return "\n".join(
        [
            rf"\multicolumn{{{n_columns + 1}}}{{l}}{{\text{{{title}}}}} \\",
            r"\midrule",
            coefficients,
            standard_errors,
        ]
    )
