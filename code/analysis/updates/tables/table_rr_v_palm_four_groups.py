"""Table R3.2a: change in the heat slope for agricultural households, by province group.

Reviewer 3, comment 2(a). One individual-fixed-effects regression interacts heat x IFLS5
with baseline agricultural household, baseline palm province and their product. Each
reported number is the implied IFLS5-minus-IFLS4 change in the heat slope for one group
(a sum of coefficients, with its district-clustered standard error). The table shows the
two agricultural groups; the two non-agricultural groups and the palm-minus-other
difference are printed as well.

Run from the repository root:
uv run python code/analysis/updates/tables/table_rr_v_palm_four_groups.py

Writes output/tables/table_rr_v_palm_four_groups.tex (cell values in
output/stats/table_rr_v/).
"""

import numpy as np
import pandas as pd
import pyfixest as pf
from library.config import TABLE_OUTPUT
from library.table_builder import coefficient_rows, make_row
from library.table_stats import bottom_row, regression_cell, write_table_stats
from scipy import stats

from _rr_common import (
    CLUSTER,
    CONTROLS,
    Results,
    counts,
    drop_singletons,
    load,
    regression_stats,
)

HEAT = "tmean_7d"
GROUPS = {
    "other_provinces_nonagricultural": (0, 0),
    "other_provinces_agricultural": (1, 0),
    "palm_provinces_nonagricultural": (0, 1),
    "palm_provinces_agricultural": (1, 1),
}
TABLE_GROUPS = ["other_provinces_agricultural", "palm_provinces_agricultural"]

TABLE_FILE = TABLE_OUTPUT / "table_rr_v_palm_four_groups.tex"
TABLE_TEMPLATE = r"""
\begin{tabular}{@{}lcc}
\toprule
 & \multicolumn{2}{c}{CES-D z-score} \\
\cmidrule(lr){2-3}
 & \multicolumn{2}{c}{Agricultural Households} \\
\cmidrule(lr){2-3}
 & \shortstack{Other\\Provinces} & \shortstack{Palm\\Provinces} \\
\cmidrule(lr){2-2} \cmidrule(lr){3-3}
 & (1) & (2) \\
\midrule\addlinespace[2.5pt]
\multicolumn{3}{l}{\text{7-day mean Temperature}} \\
\midrule
{coefficient_rows}
\midrule\addlinespace[2.5pt]
Kecamatan & x & x \\
Month-Year & x & x \\
Individual & x & x \\
\midrule\addlinespace[2.5pt]
{footer_rows}
\bottomrule
\end{tabular}
"""


def main() -> None:
    results = estimate()
    TABLE_FILE.write_text(build_table(results), encoding="utf-8")
    write_table_stats("rr_v", table_stats(results))


def estimate() -> pd.DataFrame:
    df, out = load(), Results("r3_2a")
    baseline = df.loc[df["ifls5"] == 0].set_index("pidlink")
    df["A"] = df["pidlink"].map(baseline["farmer_hh"]).astype(float)
    df["R"] = df["pidlink"].map(baseline["palm_region"]).astype(float)
    df = df.dropna(subset=["palm_farmer_hh_ifls4", "A", "R", "cesd_z", HEAT]).copy()
    formula = (
        f"cesd_z ~ {HEAT} + ifls5:{HEAT} + A:{HEAT} + R:{HEAT} + A:R:{HEAT}"
        f" + A:ifls5 + R:ifls5 + A:R:ifls5"
        f" + A:ifls5:{HEAT} + R:ifls5:{HEAT} + A:R:ifls5:{HEAT}"
        f" + {CONTROLS} | month^year + gadm_fullcode + pidlink"
    )
    model = pf.feols(formula, data=df, vcov=CLUSTER)
    coefficients = model.coef()
    vcov = pd.DataFrame(
        model._vcov, index=coefficients.index, columns=coefficients.index
    )
    used = drop_singletons(df, ["pidlink", "gadm_fullcode", ["month", "year"]])
    assert len(used) == model._N
    clusters = used["kabupaten_full_code"].nunique()

    def combination(weights):
        estimate = float(weights @ coefficients)
        se = float(np.sqrt(weights @ vcov @ weights))
        return estimate, se, float(2 * stats.t.sf(abs(estimate / se), clusters - 1))

    for label, (a, r) in GROUPS.items():
        weights = pd.Series(0.0, index=coefficients.index)
        for name in weights.index:
            parts = set(name.split(":"))
            if {"ifls5", HEAT} <= parts:
                weights[name] = float(
                    all({"A": a, "R": r}[other] for other in parts - {"ifls5", HEAT})
                )
        group = used.loc[(used["A"] == a) & (used["R"] == r)]
        out.add(f"{label}|slope_change", *combination(weights), n=len(group))
        out.add(f"{label}|respondents", n=group["pidlink"].nunique())
    weights = pd.Series(0.0, index=coefficients.index)
    for name in weights.index:
        parts = set(name.split(":"))
        if {"ifls5", HEAT, "R"} <= parts:
            weights[name] = 1.0
    out.add(
        "agricultural_palm_minus_other|difference", *combination(weights), n=model._N
    )
    return out.frame()


def footer(results: pd.DataFrame) -> dict[str, list[int]]:
    return {
        "Observations in Group": counts(
            results, [f"{group}|slope_change" for group in TABLE_GROUPS]
        ),
        "Respondents in Group": counts(
            results, [f"{group}|respondents" for group in TABLE_GROUPS]
        ),
    }


def build_table(results: pd.DataFrame) -> str:
    coefficients, standard_errors = coefficient_rows(
        "Change in Temperature Slope",
        regression_stats(results, [f"{group}|slope_change" for group in TABLE_GROUPS]),
    )
    footer_rows = "\n".join(
        make_row(label, values) for label, values in footer(results).items()
    )
    return TABLE_TEMPLATE.replace(
        "{coefficient_rows}", f"{coefficients}\n{standard_errors}"
    ).replace("{footer_rows}", footer_rows)


def table_stats(results: pd.DataFrame) -> list:
    slope_changes = regression_stats(
        results, [f"{group}|slope_change" for group in TABLE_GROUPS]
    )
    return [[regression_cell(*cell) for cell in slope_changes]] + [
        bottom_row(values) for values in footer(results).values()
    ]


if __name__ == "__main__":
    main()
