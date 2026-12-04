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

Writes output/tables/table_rr_ac_placebo_outcomes.tex (cell values in
output/stats/table_rr_ac/).
"""

import pandas as pd
import pyfixest as pf

from library.config import TABLE_OUTPUT
from library.table_builder import make_row
from library.table_stats import bottom_row, regression_cell, write_table_stats

from _rr_common import (
    CLUSTER,
    CONTROL_LIST,
    CONTROLS,
    HEATS,
    PANEL_TITLES,
    Results,
    counts,
    load_with_extra,
    panel_rows,
    regression_stats,
)

PALM = "palm_farmer_hh_ifls4"
OUTCOMES = {
    "cesd": "cesd_z",
    "physical_limitations": "function9_count_baseline_z",
    "grip_strength": "grip_mean_kg_baseline_z",
}
FOOTER = {
    "Respondents": "respondents",
    "Palm-proxy respondents": "palm_respondents",
    "District clusters": "district_clusters",
}

TABLE_FILE = TABLE_OUTPUT / "table_rr_ac_placebo_outcomes.tex"
TABLE_TEMPLATE = r"""
\begin{tabular}{@{}lccc}
\toprule
 & \shortstack{CES-D\\z-score} & \shortstack{Physical\\Limitations} & \shortstack{Grip\\Strength} \\
\cmidrule(lr){2-2} \cmidrule(lr){3-3} \cmidrule(lr){4-4}
 & (1) & (2) & (3) \\
\midrule\addlinespace[2.5pt]
{temperature_panel}
\midrule\addlinespace[2.5pt]
{wetbulb_panel}
\midrule\addlinespace[2.5pt]
Kecamatan & x & x & x \\
Month-Year & x & x & x \\
Individual & x & x & x \\
\midrule\addlinespace[2.5pt]
{footer_rows}
\bottomrule
\end{tabular}
"""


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


def estimate() -> pd.DataFrame:
    d, out = build_sample(), Results("r2_1")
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
    out.add("district_clusters", n=d["kabupaten_full_code"].nunique())
    return out.frame()


def main() -> None:
    results = estimate()
    TABLE_FILE.write_text(build_table(results), encoding="utf-8")
    write_table_stats("rr_ac", table_stats(results))


def coefficient_items(heat: str) -> list[str]:
    return [f"{heat}|{label}" for label in OUTCOMES]


def footer(results: pd.DataFrame) -> dict[str, list[int]]:
    n_columns = len(OUTCOMES)
    return {
        "Observations": counts(results, coefficient_items(HEATS[0])),
        **{
            label: counts(results, [item]) * n_columns for label, item in FOOTER.items()
        },
    }


def build_table(results: pd.DataFrame) -> str:
    def panel(heat: str) -> str:
        return panel_rows(
            PANEL_TITLES[heat],
            len(OUTCOMES),
            r"Palm Proxy $\times$ IFLS5 $\times$ Heat",
            regression_stats(results, coefficient_items(heat)),
        )

    footer_rows = "\n".join(
        make_row(label, values) for label, values in footer(results).items()
    )
    return (
        TABLE_TEMPLATE.replace("{temperature_panel}", panel("tmean_7d"))
        .replace("{wetbulb_panel}", panel("wetbulb_7d"))
        .replace("{footer_rows}", footer_rows)
    )


def table_stats(results: pd.DataFrame) -> list:
    coefficient_cells = [
        [
            regression_cell(*cell)
            for cell in regression_stats(results, coefficient_items(heat))
        ]
        for heat in HEATS
    ]
    return coefficient_cells + [
        bottom_row(values) for values in footer(results).values()
    ]


if __name__ == "__main__":
    main()
