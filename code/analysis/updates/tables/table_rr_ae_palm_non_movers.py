"""Table R3.1c: individual-fixed-effects palm specification without movers.

Reviewer 3, comment 1 (migration). Table 3, column 2, on
(1) all respondents observed in both waves,
(2) respondents who report no move since baseline (IFLS5 migration module),
(3) respondents who are non-migrants on every available migration measure.

The two migration indicators come from data/generated/31_referee_response_variables.parquet
(built by code/data/31_build_referee_response_variables.py from the raw IFLS5
migration module):
  mg18e_migrant          moved across villages for more than 6 months since the 2007 interview
  nonmigrant_consistent  no such move on both migration questions (MG18E and MG20C)

Run from the repository root:
uv run python code/analysis/updates/tables/table_rr_ae_palm_non_movers.py

Writes output/tables/table_rr_ae_palm_non_movers.tex (cell values in
output/stats/table_rr_ae/).
"""

import pandas as pd
import pyfixest as pf
from library.config import TABLE_OUTPUT
from library.table_builder import make_row
from library.table_stats import bottom_row, regression_cell, write_table_stats

from _rr_common import (
    CLUSTER,
    CONTROLS,
    HEATS,
    PANEL_TITLES,
    Results,
    counts,
    load_with_extra,
    panel_rows,
    regression_stats,
    term,
)

SAMPLES = {
    "all": None,
    "no_reported_move": ("mg18e_migrant", 0),
    "strict_non_movers": ("nonmigrant_consistent", 1),
}
FOOTER = {
    "Respondents": "respondents",
    "Palm-proxy respondents": "palm_respondents",
    "District clusters": "district_clusters",
}

TABLE_FILE = TABLE_OUTPUT / "table_rr_ae_palm_non_movers.tex"
TABLE_TEMPLATE = r"""
\begin{tabular}{@{}lccc}
\toprule
 & \multicolumn{3}{c}{CES-D z-score} \\
\cmidrule(lr){2-4}
 & \shortstack{All Paired\\Respondents} & \shortstack{No Reported\\Move} & \shortstack{Strict\\Non-movers} \\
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


def main() -> None:
    results = estimate()
    TABLE_FILE.write_text(build_table(results), encoding="utf-8")
    write_table_stats("rr_ae", table_stats(results))


def estimate() -> pd.DataFrame:
    df, out = load_with_extra(), Results("r3_1c")
    df = df.dropna(subset=["palm_farmer_hh_ifls4"])
    df["G"] = df["palm_farmer_hh_ifls4"].astype(float)
    for heat in HEATS:
        for label, rule in SAMPLES.items():
            d = df if rule is None else df.loc[df[rule[0]] == rule[1]]
            model = pf.feols(
                f"cesd_z ~ {heat} + G:ifls5:{heat} + G:{heat} + ifls5:{heat} + G:ifls5 + {CONTROLS}"
                " | month^year + gadm_fullcode + pidlink",
                data=d,
                vcov=CLUSTER,
            )
            out.add_row(f"{heat}|{label}", term(model, {"G", "ifls5", heat}), model._N)
            if heat == HEATS[0]:
                used = model._data
                out.add(f"{label}|respondents", n=used["pidlink"].nunique())
                out.add(
                    f"{label}|palm_respondents",
                    n=used.loc[used["G"] == 1, "pidlink"].nunique(),
                )
                out.add(
                    f"{label}|district_clusters",
                    n=used["kabupaten_full_code"].nunique(),
                )
    return out.frame()


def footer(results: pd.DataFrame) -> dict[str, list[int]]:
    return {
        "Observations": counts(results, [f"{HEATS[0]}|{label}" for label in SAMPLES]),
        **{
            label: counts(results, [f"{sample}|{item}" for sample in SAMPLES])
            for label, item in FOOTER.items()
        },
    }


def build_table(results: pd.DataFrame) -> str:
    def panel(heat: str) -> str:
        return panel_rows(
            PANEL_TITLES[heat],
            len(SAMPLES),
            r"Palm Proxy $\times$ IFLS5 $\times$ Heat",
            regression_stats(results, [f"{heat}|{label}" for label in SAMPLES]),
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
            for cell in regression_stats(
                results, [f"{heat}|{label}" for label in SAMPLES]
            )
        ]
        for heat in HEATS
    ]
    return coefficient_cells + [
        bottom_row(values) for values in footer(results).values()
    ]


if __name__ == "__main__":
    main()
