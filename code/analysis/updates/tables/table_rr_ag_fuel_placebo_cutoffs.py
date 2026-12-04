"""Table R3.3b: fuel specification at the actual cutoff and at placebo cutoff dates.

Reviewer 3, comment 3(a). Table 3, column 4, with the post indicator defined by
(A) the actual cutoff, 18 November 2014;
(B) placebo cutoffs inside the IFLS5 pre-cut period (interviews before 18 November 2014);
(C) placebo cutoffs in IFLS4 (2007-08), when there was no subsidy cut.

Run from the repository root:
uv run python code/analysis/updates/tables/table_rr_ag_fuel_placebo_cutoffs.py

Writes output/tables/table_rr_ag_fuel_placebo_cutoffs.tex (cell values in
output/stats/table_rr_ag/; one row per cutoff date).
"""

import pandas as pd
import pyfixest as pf
from library.config import TABLE_OUTPUT
from library.table_builder import make_row, stars
from library.table_stats import bottom_cell, regression_cell, write_table_stats

from _rr_common import (
    CLUSTER,
    CONTROLS,
    CONTROL_LIST,
    HEATS,
    Results,
    load,
    regression_stats,
    term,
)

GROUP = "urban_vehicle_hh_ifls4"
ACTUAL_CUT = pd.Timestamp("2014-11-18")
# panel: (wave, keep only interviews before the actual cut, cutoff dates)
PANELS = {
    "A_actual": ("IFLS5", False, ["2014-11-18"]),
    "B_ifls5_pre_period": (
        "IFLS5",
        True,
        ["2014-10-01", "2014-10-10", "2014-10-20", "2014-11-01"],
    ),
    "C_ifls4": (
        "IFLS4",
        False,
        ["2007-11-18", "2007-12-01", "2007-12-18", "2008-01-18", "2008-02-18"],
    ),
}
PANEL_TITLES = {
    "A_actual": "Panel A. Actual Cutoff, IFLS5",
    "B_ifls5_pre_period": "Panel B. Placebo Cutoffs inside the IFLS5 Pre-cut Period",
    "C_ifls4": "Panel C. Placebo Cutoffs in IFLS4 (2007-08)",
}

TABLE_FILE = TABLE_OUTPUT / "table_rr_ag_fuel_placebo_cutoffs.tex"
TABLE_TEMPLATE = r"""
\begin{tabular}{@{}lccc}
\toprule
 & \multicolumn{2}{c}{Urban Vehicle $\times$ After Cutoff $\times$ Heat} & \\
\cmidrule(lr){2-3}
 & \shortstack{7-day mean\\Temperature} & \shortstack{7-day mean\\Wet-bulb} & Observations \\
\cmidrule(lr){2-2} \cmidrule(lr){3-3} \cmidrule(lr){4-4}
Cutoff Date & (1) & (2) & (3) \\
{panels}
\midrule\addlinespace[2.5pt]
Kecamatan & x & x & \\
Month-Year & x & x & \\
\bottomrule
\end{tabular}
"""


def main() -> None:
    results = estimate()
    TABLE_FILE.write_text(build_table(results), encoding="utf-8")
    write_table_stats("rr_ag", table_stats(results))


def sample(data, wave, pre_cut_only):
    df = data.loc[data["wave"] == wave].dropna(
        subset=[
            "cesd_z",
            *HEATS,
            GROUP,
            "interview_datetime",
            "month",
            "year",
            "gadm_fullcode",
            "kabupaten_full_code",
            *CONTROL_LIST,
        ]
    )
    df = df.loc[
        df.groupby("gadm_fullcode")["gadm_fullcode"].transform("size") > 1
    ].copy()
    df["date"] = pd.to_datetime(df["interview_datetime"]).dt.normalize()
    if pre_cut_only:
        df = df.loc[df["date"] < ACTUAL_CUT]
        df = df.loc[
            df.groupby("gadm_fullcode")["gadm_fullcode"].transform("size") > 1
        ].copy()
    df["V"] = df[GROUP].astype(int)
    return df


def estimate() -> pd.DataFrame:
    data, out = load(), Results("r3_3b")
    for panel, (wave, pre_cut_only, cutoffs) in PANELS.items():
        df = sample(data, wave, pre_cut_only)
        for cutoff in cutoffs:
            df["post"] = (df["date"] >= pd.Timestamp(cutoff)).astype(int)
            for heat in HEATS:
                model = pf.feols(
                    f"cesd_z ~ V*post*{heat} + {CONTROLS} | month^year + gadm_fullcode",
                    data=df,
                    vcov=CLUSTER,
                )
                out.add_row(
                    f"{panel}|{cutoff}|{heat}",
                    term(model, {"V", "post", heat}),
                    model._N,
                )
    return out.frame()


def cutoff_items(panel: str, cutoff: str) -> list[str]:
    return [f"{panel}|{cutoff}|{heat}" for heat in HEATS]


def build_table(results: pd.DataFrame) -> str:
    lines = []
    for panel, (_, _, cutoffs) in PANELS.items():
        lines += [
            r"\midrule\addlinespace[2.5pt]",
            rf"\multicolumn{{4}}{{l}}{{\text{{{PANEL_TITLES[panel]}}}}} \\",
            r"\midrule",
        ]
        for cutoff in cutoffs:
            items = cutoff_items(panel, cutoff)
            stats = regression_stats(results, items)
            date = pd.Timestamp(cutoff)
            lines += [
                make_row(
                    f"{date.day} {date:%b %Y}",
                    [f"{b:.3f}{stars(p)}" for b, _, p in stats]
                    + [f"{int(results.loc[items[0], 'n']):,}"],
                ),
                make_row("", [f"({se:.3f})" for _, se, _ in stats] + [""]),
            ]
    return TABLE_TEMPLATE.replace("{panels}", "\n".join(lines))


def table_stats(results: pd.DataFrame) -> list:
    rows = []
    for panel, (_, _, cutoffs) in PANELS.items():
        for cutoff in cutoffs:
            items = cutoff_items(panel, cutoff)
            rows.append(
                [regression_cell(*cell) for cell in regression_stats(results, items)]
                + [bottom_cell(int(results.loc[items[0], "n"]))]
            )
    return rows


if __name__ == "__main__":
    main()
