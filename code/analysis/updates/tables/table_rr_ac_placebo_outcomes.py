"""Table R2.1: palm specification on two physical-health placebo outcomes.

Reviewer 2, comment 1. The individual-fixed-effects palm specification (Table 3,
column 2) on a count of physical-function limitations and on measured grip strength,
for respondents aged 40 or older at baseline, and on the CES-D score for the same
respondents.

The two placebo outcomes come from data/generated/31_referee_response_variables.parquet
(built by code/data/31_build_referee_response_variables.py from the raw IFLS files):
  function9_count  number of nine daily activities done with difficulty or not at all
  grip_mean_kg     mean of four grip-strength readings
  cover_age        age on the Book 3B cover (sample: 40 or older in IFLS4)
Both outcomes are standardized with the IFLS4 mean and standard deviation of the sample.

Run from the repository root:
uv run python code/analysis/updates/tables/table_rr_ac_placebo_outcomes.py
"""

import pandas as pd
import pyfixest as pf

from _rr_common import CLUSTER, CONTROL_LIST, CONTROLS, HEATS, Results, load_with_extra

PALM = "palm_farmer_hh_ifls4"
OUTCOMES = {
    "cesd": "cesd_z",
    "physical_limitations": "function9_count_baseline_z",
    "grip_strength": "grip_mean_kg_baseline_z",
}


def both_waves(d: pd.DataFrame, ok: pd.Series) -> pd.DataFrame:
    """Keep respondents for whom the condition holds in both waves."""
    d = d.loc[ok.groupby(d["pidlink"]).transform("all")]
    return d.loc[d.groupby("pidlink")["wave"].transform("nunique") == 2]


def prune(d: pd.DataFrame) -> pd.DataFrame:
    """Drop respondents without both waves and single-observation fixed-effect cells, repeatedly."""
    while True:
        keep = d.groupby("pidlink")["wave"].transform("nunique") == 2
        for cell in [["month", "year"], ["gadm_fullcode"]]:
            keep &= d.groupby(cell)["pidlink"].transform("size") > 1
        if keep.all():
            return d
        d = d.loc[keep]


def build_sample() -> pd.DataFrame:
    d = load_with_extra()
    d = d.loc[d.groupby("pidlink")["wave"].transform("nunique") == 2]
    baseline_age = d.loc[d["ifls5"] == 0].set_index("pidlink")["cover_age"]
    d = d.loc[d["pidlink"].map(baseline_age) >= 40]
    d = both_waves(d, d["function9_count"].notna())
    required = [
        "cesd_z",
        PALM,
        "tmean_7d",
        "month",
        "year",
        "gadm_fullcode",
        "kabupaten_full_code",
    ] + CONTROL_LIST
    d = prune(both_waves(d, d[required].notna().all(axis=1)))
    d = prune(both_waves(d, d["grip_mean_kg"].notna())).copy()
    for outcome in ["function9_count", "grip_mean_kg"]:
        base = d.loc[d["ifls5"] == 0, outcome]
        d[outcome + "_baseline_z"] = (d[outcome] - base.mean()) / base.std(ddof=1)
    return d


def main():
    d, out = build_sample(), Results("r2_1", "table_rr_ac_placebo_outcomes")
    d["P"] = d[PALM].astype(int)
    for heat in HEATS:
        for label, outcome in OUTCOMES.items():
            model = pf.feols(
                f"{outcome} ~ {heat} + P:ifls5:{heat} + P:{heat} + ifls5:{heat} + P:ifls5 + {CONTROLS}"
                " | month^year + gadm_fullcode + pidlink",
                data=d,
                vcov=CLUSTER,
            )
            out.add_row(
                f"{heat}|{label}", model.tidy().loc[f"P:ifls5:{heat}"], model._N
            )
    out.add("respondents", n=d["pidlink"].nunique())
    out.add("palm_respondents", n=d.loc[d["P"] == 1, "pidlink"].nunique())
    out.save()


if __name__ == "__main__":
    main()
