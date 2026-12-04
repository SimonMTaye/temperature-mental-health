"""Appendix Table A.6: one-way and two-way clustered p-values.

Reviewer 3, comment 10 (shown as Table R3.10 in the response).
The seven mean-temperature columns of Table 3 with
(i) one-way clustering by kabupaten, as in the paper, and
(ii) two-way clustering by kabupaten and by calendar month-year of interview.

The two-way covariance matrix is not positive semi-definite in these models, so
negative eigenvalues are set to zero before the standard error is taken (Cameron,
Gelbach and Miller, 2011). R's fixest applies the same correction by default; the
numbers equal feols(..., vcov = ~kabupaten_full_code + month_year) in R.

The wild cluster bootstrap rows of the paper's table come from
code/analysis/updates/one-off/wild_cluster_bootstrap_table_b.R and are not in this table.

Run from the repository root:
uv run python code/analysis/updates/tables/table_rr_x_alternative_inference.py

Writes output/tables/table_rr_x_alternative_inference.tex (cell values in
output/stats/table_rr_x/).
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
    Results,
    counts,
    drop_singletons,
    load,
    regression_stats,
)
from _rr_table_3_baseline import SPECS, formula, sample

HEAT = "tmean_7d"
FOOTER = {
    "Kabupaten clusters": "kabupaten_clusters",
    "Month-year clusters (two-way row only)": "month_year_clusters",
}

TABLE_FILE = TABLE_OUTPUT / "table_rr_x_alternative_inference.tex"
TABLE_TEMPLATE = r"""
\begin{tabular}{@{}lccccccc}
\toprule
 & \multicolumn{7}{c}{CES-D z-score} \\
\cmidrule(lr){2-8}
 & Palm Shock & \shortstack{Palm Shock\\Panel} & \shortstack{Palm Shock\\Price Drop} & Urban Vehicle Owners & \shortstack{Urban Vehicle Owners\\No Cash Transfer} & \shortstack{Urban Vehicle Owners\\Cash Transfer} & Job Loss \\
\cmidrule(lr){2-2} \cmidrule(lr){3-3} \cmidrule(lr){4-4} \cmidrule(lr){5-5} \cmidrule(lr){6-6} \cmidrule(lr){7-7} \cmidrule(lr){8-8}
 & (1) & (2) & (3) & (4) & (5) & (6) & (7) \\
\midrule\addlinespace[2.5pt]
{coefficient_rows}
\midrule\addlinespace[2.5pt]
Kecamatan & x & x & x & x & x & x & x \\
Month-Year & x & x & x & x & x & x & x \\
Individual & - & x & - & - & - & - & - \\
\midrule\addlinespace[2.5pt]
{footer_rows}
\bottomrule
\end{tabular}
"""


def main() -> None:
    results = estimate()
    TABLE_FILE.write_text(build_table(results), encoding="utf-8")
    write_table_stats("rr_x", table_stats(results))


def two_way_se_and_p(model, i, d):
    v = np.asarray(model._vcov)
    eigenvalues, eigenvectors = np.linalg.eigh((v + v.T) / 2)
    fixed = (eigenvectors * np.clip(eigenvalues, 0, None)) @ eigenvectors.T
    se = float(np.sqrt(fixed[i, i]))
    g_min = min(d["kabupaten_full_code"].nunique(), d["my"].nunique())
    p = float(2 * stats.t.sf(abs(float(model.coef().iloc[i])) / se, g_min - 1))
    return se, p


def estimate() -> pd.DataFrame:
    df, out = load(), Results("a6")
    df["my"] = (
        df["year"].astype(int).astype(str) + "_" + df["month"].astype(int).astype(str)
    )
    for label, group, post, ifls5_only, panel in SPECS:
        d = sample(df, HEAT, group, post, ifls5_only).dropna(subset=["cesd_z"])
        # cluster counts refer to the estimation sample
        d = drop_singletons(d, ["my", "gadm_fullcode"] + (["pidlink"] if panel else []))
        parts = {"G", HEAT} | ({"P"} if post else set())
        one = pf.feols(formula(HEAT, post, panel), data=d, vcov=CLUSTER)
        names = list(one._coefnames)
        i = [k for k, name in enumerate(names) if set(name.split(":")) == parts][0]
        row = one.tidy().iloc[i]
        out.add(
            f"{label}|one_way",
            row["Estimate"],
            row["Std. Error"],
            row["Pr(>|t|)"],
            one._N,
        )
        two = pf.feols(
            formula(HEAT, post, panel),
            data=d,
            vcov={"CRV1": "kabupaten_full_code + my"},
        )
        se, p = two_way_se_and_p(two, i, d)
        out.add(f"{label}|two_way", float(two.coef().iloc[i]), se, p, two._N)
        out.add(f"{label}|kabupaten_clusters", n=d["kabupaten_full_code"].nunique())
        out.add(f"{label}|month_year_clusters", n=d["my"].nunique())
    return out.frame()


def column_items(item: str) -> list[str]:
    return [f"{spec[0]}|{item}" for spec in SPECS]


def footer(results: pd.DataFrame) -> dict[str, list[int]]:
    return {
        "Observations": counts(results, column_items("one_way")),
        **{
            label: counts(results, column_items(item)) for label, item in FOOTER.items()
        },
    }


def build_table(results: pd.DataFrame) -> str:
    one_way = regression_stats(results, column_items("one_way"))
    two_way = regression_stats(results, column_items("two_way"))
    coefficients, standard_errors = coefficient_rows(
        "Differential Impact of Heat", one_way
    )
    p_value_rows = [
        make_row(label, [f"[{p:.3f}]" for _, _, p in stats])
        for label, stats in [
            ("One-way clustered $p$ (kabupaten)", one_way),
            ("Two-way clustered $p$ (kabupaten, month-year)", two_way),
        ]
    ]
    footer_rows = [make_row(label, values) for label, values in footer(results).items()]
    return TABLE_TEMPLATE.replace(
        "{coefficient_rows}", "\n".join([coefficients, standard_errors, *p_value_rows])
    ).replace("{footer_rows}", "\n".join(footer_rows))


def table_stats(results: pd.DataFrame) -> list:
    one_way = regression_stats(results, column_items("one_way"))
    two_way = regression_stats(results, column_items("two_way"))
    return [
        [regression_cell(*cell) for cell in one_way],
        [{"pval": p} for _, _, p in two_way],
    ] + [bottom_row(values) for values in footer(results).values()]


if __name__ == "__main__":
    main()
