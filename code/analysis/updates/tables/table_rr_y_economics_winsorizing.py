"""Table R2.M1: household work income winsorized at the 95th and 99th percentile.

Reviewer 2, minor comment 1. The two columns of the paper's Table A.5 (palm shock and
job loss) with the outcome capped at the 95th percentile, as in the paper, and at the
99th percentile. The DV mean is the mean of the capped outcome over the analysis file,
as in the paper's table.

Run from the repository root:
uv run python code/analysis/updates/tables/table_rr_y_economics_winsorizing.py

Writes output/tables/table_rr_y_economics_winsorizing.tex (cell values in
output/stats/table_rr_y/).
"""

import pandas as pd
import pyfixest as pf
from library.config import TABLE_OUTPUT
from library.table_builder import make_row
from library.table_stats import bottom_row, regression_cell, write_table_stats

from _rr_common import (
    CLUSTER,
    CONTROLS,
    Results,
    counts,
    load,
    panel_rows,
    regression_stats,
)

OUTCOME = "job_earnings_hh_real_usd"
CAPS = {
    "p95": "Winsorized at the 95th Percentile (Paper)",
    "p99": "Winsorized at the 99th Percentile",
}
SHOCKS = ["palm_shock", "job_loss"]

TABLE_FILE = TABLE_OUTPUT / "table_rr_y_economics_winsorizing.tex"
TABLE_TEMPLATE = r"""
\begin{tabular}{@{}lcc}
\toprule
 & \multicolumn{2}{c}{Household Work Income (2010 USD)} \\
\cmidrule(lr){2-3}
 & Palm Shock & Job Loss \\
\cmidrule(lr){2-2} \cmidrule(lr){3-3}
 & (1) & (2) \\
\midrule\addlinespace[2.5pt]
{p95_panel}
\midrule\addlinespace[2.5pt]
{p99_panel}
\midrule\addlinespace[2.5pt]
Kecamatan & x & x \\
Month-Year & x & x \\
\bottomrule
\end{tabular}
"""


def main() -> None:
    results = estimate()
    TABLE_FILE.write_text(build_table(results), encoding="utf-8")
    write_table_stats("rr_y", table_stats(results))


def estimate() -> pd.DataFrame:
    df, out = load(), Results("r2_m1")
    df["P"] = df["palm_farmer_hh_ifls4"].astype(float)
    df["J"] = df["job_loss_180d"].astype(float)
    for cap in [0.95, 0.99]:
        d = df.copy()
        d[OUTCOME] = d[OUTCOME].clip(upper=d[OUTCOME].quantile(cap))
        out.add(f"p{int(cap * 100)}|dv_mean", estimate=d[OUTCOME].mean())
        for label, rhs, name in [
            ("palm_shock", "P*ifls5", "P:ifls5"),
            ("job_loss", "J", "J"),
        ]:
            model = pf.feols(
                f"{OUTCOME} ~ {rhs} + {CONTROLS} | month^year + gadm_fullcode",
                data=d,
                vcov=CLUSTER,
            )
            out.add_row(f"p{int(cap * 100)}|{label}", model.tidy().loc[name], model._N)
            out.add(f"p{int(cap * 100)}|{label}|r2", estimate=model._r2)
    return out.frame()


def panel_bottom_rows(results: pd.DataFrame, cap: str) -> dict[str, list]:
    dv_mean = results.loc[f"{cap}|dv_mean", "estimate"]
    return {
        "DV Mean": [dv_mean] * len(SHOCKS),
        "Observations": counts(results, [f"{cap}|{shock}" for shock in SHOCKS]),
        "$R^2$": [results.loc[f"{cap}|{shock}|r2", "estimate"] for shock in SHOCKS],
    }


def build_table(results: pd.DataFrame) -> str:
    def panel(cap: str) -> str:
        bottom = panel_bottom_rows(results, cap)
        return "\n".join(
            [
                panel_rows(
                    CAPS[cap],
                    len(SHOCKS),
                    "Shock Effect",
                    regression_stats(results, [f"{cap}|{shock}" for shock in SHOCKS]),
                ),
                make_row("DV Mean", [f"{value:.2f}" for value in bottom["DV Mean"]]),
                make_row("Observations", bottom["Observations"]),
                make_row("$R^2$", [f"{value:.3f}" for value in bottom["$R^2$"]]),
            ]
        )

    return TABLE_TEMPLATE.replace("{p95_panel}", panel("p95")).replace(
        "{p99_panel}", panel("p99")
    )


def table_stats(results: pd.DataFrame) -> list:
    rows = []
    for cap in CAPS:
        rows.append(
            [
                regression_cell(*cell)
                for cell in regression_stats(
                    results, [f"{cap}|{shock}" for shock in SHOCKS]
                )
            ]
        )
        rows += [
            bottom_row(values) for values in panel_bottom_rows(results, cap).values()
        ]
    return rows


if __name__ == "__main__":
    main()
