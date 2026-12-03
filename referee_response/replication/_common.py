"""Shared helpers for the referee-response replication scripts.

Every script in this folder reads the repository's analysis file
(data/generated/30_analysis_table_input.parquet), estimates one reply table and writes
its numbers to results/<table>.csv in one common layout. check_replication.py runs all
of them and compares the numbers with expected_results.csv.

Controls: ethnicity and religion are categorical codes. as_categories() stores them as
strings, so pyfixest enters them as indicator sets. This matches the main tables
(data-build commit 7860006) and makes the scripts give the same numbers whether the
codes arrive as strings or as numbers.
"""

import pathlib
import sys

import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
INPUT = ROOT / "data" / "generated" / "30_analysis_table_input.parquet"
EXTRA = HERE / "extra_data"
RESULTS = HERE / "results"

CONTROL_LIST = [
    "age", "female", "edu_yrs_nullable", "married", "widowed", "divorced",
    "ethnicity_nullable", "religion_nullable",
]
CONTROLS = " + ".join(CONTROL_LIST)
CATEGORICAL = ["ethnicity_nullable", "religion_nullable", "ethnicity", "religion"]
CLUSTER = {"CRV1": "kabupaten_full_code"}
HEATS = ["tmean_7d", "wetbulb_7d"]
SKIP_CODE = 3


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


def load_extra(name: str) -> pd.DataFrame:
    """Read a file from extra_data/. Exit with SKIP_CODE if it is not there."""
    path = EXTRA / name
    if not path.exists():
        print(f"SKIPPED: {path} not found. See README.md, section 'Extra data files'.")
        sys.exit(SKIP_CODE)
    return as_categories(pd.read_parquet(path))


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
    """Collects the numbers of one table and writes results/<table>.csv."""

    def __init__(self, table: str):
        self.table, self.rows = table, []

    def add(self, item: str, estimate=np.nan, se=np.nan, p=np.nan, n=np.nan) -> None:
        self.rows.append(dict(table=self.table, item=item, estimate=estimate, se=se, p=p, n=n))

    def add_row(self, item: str, row: pd.Series, n=np.nan) -> None:
        self.add(item, row["Estimate"], row["Std. Error"], row["Pr(>|t|)"], n)

    def save(self) -> pd.DataFrame:
        RESULTS.mkdir(exist_ok=True)
        out = pd.DataFrame(self.rows)
        out.to_csv(RESULTS / f"{self.table}.csv", index=False)
        show = out.copy()
        for column in ["estimate", "se", "p"]:
            show[column] = show[column].map(lambda v: "" if pd.isna(v) else f"{v:.3f}")
        show["n"] = show["n"].map(lambda v: "" if pd.isna(v) else f"{int(v):,}")
        print(show.to_string(index=False))
        return out
