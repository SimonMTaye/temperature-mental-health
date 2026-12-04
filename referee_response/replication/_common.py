"""Shared helpers for the referee-response replication scripts.

Every script in this folder reads the repository's analysis file
(data/generated/30_analysis_table_input.parquet), estimates one reply table and writes
its numbers to results/<table>.csv in one common layout. Four tables need variables that
are not in that file. build_extra_variables.py builds them from the raw IFLS files in the
repository's own raw-data folder (data/raw/IFLS/extracted) and writes
data/generated/31_referee_response_variables.parquet, which has exactly the rows of the
analysis file. No script reads anything outside the repository. check_replication.py runs all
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
EXTRA = ROOT / "data" / "generated" / "31_referee_response_variables.parquet"
RAW = ROOT / "data" / "raw" / "IFLS" / "extracted"
PINK_SHEET = ROOT / "data" / "raw" / "CMO-Historical-Data-Monthly.xlsx"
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


def load_with_extra() -> pd.DataFrame:
    """The main analysis file with the extra variables attached (same rows, same order).

    The extra file is written by build_extra_variables.py. Exit with SKIP_CODE if it is
    not there.
    """
    if not EXTRA.exists():
        print(f"SKIPPED: {EXTRA} not found. Run build_extra_variables.py first (needs the raw IFLS files).")
        sys.exit(SKIP_CODE)
    df, extra = load(), pd.read_parquet(EXTRA)
    keys = ["pidlink", "wave", "hhid"]
    assert len(df) == len(extra) and (df[keys].astype(str).to_numpy() == extra[keys].to_numpy()).all(), \
        "The extra file does not have the rows of the main file. Run build_extra_variables.py again."
    return pd.concat([df.reset_index(drop=True), extra.drop(columns=keys)], axis=1)


def raw_file(*parts: str) -> pathlib.Path:
    """Path of a raw IFLS file, e.g. raw_file("IFLS5", "hh14", "b3a_mg1.dta").

    Exit with SKIP_CODE if the file is not there (the raw IFLS data are not on GitHub).
    """
    path = RAW.joinpath(*parts)
    if not path.exists():
        print(f"SKIPPED: {path} not found. This table needs the raw IFLS files in data/raw/IFLS/extracted.")
        sys.exit(SKIP_CODE)
    return path


def read_raw(*parts: str, **kwargs) -> pd.DataFrame:
    return pd.read_stata(raw_file(*parts), convert_categoricals=False, **kwargs)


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
