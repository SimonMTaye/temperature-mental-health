"""Table A.2. Linear probability models of CES-D ≥ 8 for the three palm specifications."""

from dataclasses import replace

import pandas as pd
from analysis.tables_v2.table_b_temperature_and_shock_effects import (
    TABLE_SPECS,
    coefficient_stats,
    panel_rows,
    regression_runner,
    stressed_group_proportion_row,
    wetbulb_specs,
)
from library.config import TABLE_OUTPUT
from library.specs import update_formula_search_replace
from library.table_builder import make_row


TABLE_TEMPLATE = r"""
\begin{tabular}{@{}lccc}
\toprule
 & \multicolumn{3}{c}{CES-D z-score} \\
\cmidrule(lr){2-4}
 & Palm Shock & \shortstack{Palm Shock\\Panel} & \shortstack{Palm Shock\\Price Drop} \\
 & (1) & (2) & (3) \\
\midrule
{temperature_panel}
\midrule
{wetbulb_panel}
\midrule
Kecamatan & x & x & x \\
Month-Year & x & x & x \\
Individual & - & x & - \\
\midrule
{observations_row}
{group_mean_row}
\bottomrule
\end{tabular}
"""


def cutoff_specs(specs: list[dict], cutoff: int) -> list[dict]:
    """Swap the cesd_z outcome for 1{cesd_raw >= cutoff} in each spec."""
    outcome = f"cesd_ge{cutoff}"
    updated_specs = []
    for spec_data in specs:
        spec = update_formula_search_replace(spec_data["spec"], "cesd_z", outcome)
        df = spec.df.assign(**{outcome: spec.df["cesd_raw"].ge(cutoff).astype(int)})
        updated_specs.append({**spec_data, "spec": replace(spec, df=df)})
    return updated_specs


def outcome_means(specs: list[dict], cutoff: int) -> list[float]:
    return [spec_data["spec"].df[f"cesd_ge{cutoff}"].mean() for spec_data in specs]


def outcome_mean_row(specs: list[dict], cutoff: int) -> str:
    return make_row(
        "Outcome Mean",
        [f"{outcome_mean:.3f}" for outcome_mean in outcome_means(specs, cutoff)],
    )


def build_table(
    cutoff: int, temperature_specs: list[dict], temperature_models, wetbulb_models
) -> str:
    observations_row = make_row(
        "Observations", [f"{int(model.stats['N']):,}" for model in temperature_models]
    )
    table = (
        TABLE_TEMPLATE.replace("CES-D z-score", rf"CES-D $\geq$ {cutoff}")
        .replace(
            "{temperature_panel}",
            panel_rows("7-day mean Temperature", temperature_models),
        )
        .replace("{wetbulb_panel}", panel_rows("7-day mean Wet-bulb", wetbulb_models))
        .replace("{observations_row}", observations_row)
        .replace(
            "{group_mean_row}",
            stressed_group_proportion_row(temperature_specs)
            + "\n"
            + outcome_mean_row(temperature_specs, cutoff),
        )
    )
    return table


def main() -> None:
    specs = cutoff_specs(TABLE_SPECS[:3], 8)
    table = build_table(8, specs, regression_runner(specs), regression_runner(wetbulb_specs(specs)))
    (TABLE_OUTPUT / "table_a2_binary.tex").write_text(table, encoding="utf-8")
