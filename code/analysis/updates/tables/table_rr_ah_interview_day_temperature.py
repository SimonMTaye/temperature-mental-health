"""Appendix Table A.13: heat x stressor interactions with interview-day temperature.

Reviewer 3, minor comment on the conceptual framework (shown as Table R3.M3 in the response). The seven columns of Table 3
with the interview-day mean temperature and the interview-day mean wet-bulb temperature
in place of the 7-day means.

Run from the repository root:
uv run python code/analysis/updates/tables/table_rr_ah_interview_day_temperature.py

Writes output/tables/table_rr_ah_interview_day_temperature.tex (cell values in
output/stats/table_rr_ah/), in the layout of Table B.
"""

import pandas as pd
import pyfixest as pf
from analysis.tables_v2.table_b_temperature_and_shock_effects import TABLE_TEMPLATE
from library.config import TABLE_OUTPUT
from library.table_builder import make_row
from library.table_stats import bottom_row, regression_cell, write_table_stats

from _rr_common import (
    CLUSTER,
    Results,
    counts,
    load,
    panel_rows,
    regression_stats,
    term,
)
from _rr_table_3_baseline import SPECS, formula, sample

HEATS = ["tmean_c", "wetbulb_c"]
PANEL_TITLES = {
    "tmean_c": "Interview-day mean Temperature",
    "wetbulb_c": "Interview-day mean Wet-bulb",
}
TABLE_FILE = TABLE_OUTPUT / "table_rr_ah_interview_day_temperature.tex"


def main() -> None:
    results = estimate()
    TABLE_FILE.write_text(build_table(results), encoding="utf-8")
    write_table_stats("rr_ah", table_stats(results))


def estimate() -> pd.DataFrame:
    df, out = load(), Results("a13")
    for heat in HEATS:
        for label, group, post, ifls5_only, panel in SPECS:
            d = sample(df, heat, group, post, ifls5_only)
            model = pf.feols(formula(heat, post, panel), data=d, vcov=CLUSTER)
            parts = {"G", heat} | ({"P"} if post else set())
            out.add_row(f"{heat}|{label}", term(model, parts), model._N)
    return out.frame()


def column_items(heat: str) -> list[str]:
    return [f"{heat}|{spec[0]}" for spec in SPECS]


def build_table(results: pd.DataFrame) -> str:
    def panel(heat: str) -> str:
        return panel_rows(
            PANEL_TITLES[heat],
            len(SPECS),
            "Differential Impact of Heat",
            regression_stats(results, column_items(heat)),
        )

    observations = counts(results, column_items(HEATS[0]))
    return (
        TABLE_TEMPLATE.replace("{temperature_panel}", panel("tmean_c"))
        .replace("{wetbulb_panel}", panel("wetbulb_c"))
        .replace("{observations_row}", make_row("Observations", observations))
        .replace("{group_mean_row}\n", "")
    )


def table_stats(results: pd.DataFrame) -> list:
    coefficient_cells = [
        [
            regression_cell(*cell)
            for cell in regression_stats(results, column_items(heat))
        ]
        for heat in HEATS
    ]
    return coefficient_cells + [bottom_row(counts(results, column_items(HEATS[0])))]


if __name__ == "__main__":
    main()
