from __future__ import annotations
from library.render import RegressionSpec

from dataclasses import replace
import re

import numpy as np
import pandas as pd
from sharp_q_values import compute_q

from library.caching import run_regression_with_caching
from library.config import TABLE_OUTPUT
from library.specs import (
    JOB_LOSS_MAIN,
    MAIN_TEMP_MEASURE,
    fuel_shock_urban_vehicle,
    wave5_df,
    jobloss,
    palm_shock,
    palm_shock_panel,
    update_formula_search_replace,
)
from library.table_builder import make_row, coefficient_rows
from library.table_stats import (
    StatsGrid,
    bottom_row,
    regression_cell,
    write_table_stats,
)

TABLE_FILE = TABLE_OUTPUT / "table_b_temperature_and_shock_effects.tex"
KABUPATEN_CLUSTER = "kabupaten_full_code"
WETBULB_MEASURE = "wetbulb_7d"
FORMULA_SPLIT_PATTERN = re.compile(r"(\s+|[~+*:/|()])")

PALM_PRICE_SHOCK = update_formula_search_replace(
    palm_shock,
    "palm_farmer_hh_ifls4",
    "palm_price_gap_z",
)

urban_nocash = replace(
    update_formula_search_replace(
        fuel_shock_urban_vehicle,
        "urban_vehicle_hh_ifls4",
        "urban_vehicle_transfer_nonrecipient_ifls4",
    ),
    df=wave5_df,
)

urban_cash = replace(
    update_formula_search_replace(
        fuel_shock_urban_vehicle,
        "urban_vehicle_hh_ifls4",
        "urban_vehicle_transfer_recipient_ifls4",
    ),
    df=wave5_df,
)

TABLE_SPECS = [
    {
        "spec": palm_shock,
        "group": "palm_farmer_hh_ifls4",
        "post": "ifls5",
        "heat": MAIN_TEMP_MEASURE,
        "label": r"Palm Shock",
    },
    {
        "spec": palm_shock_panel,
        "group": "palm_farmer_hh_ifls4",
        "post": "ifls5",
        "heat": MAIN_TEMP_MEASURE,
        "label": r"\shortstack{Palm Shocks\\Panel}",
    },
    {
        "spec": PALM_PRICE_SHOCK,
        "group": "palm_price_gap_z",
        "post": "ifls5",
        "heat": MAIN_TEMP_MEASURE,
        "label": r"\shortstack{Palm Shock\\Price Drop}",
    },
    {
        "spec": fuel_shock_urban_vehicle,
        "group": "urban_vehicle_hh_ifls4",
        "post": "post_subsidy",
        "heat": MAIN_TEMP_MEASURE,
        "label": r"Urban Vehicle Owners",
    },
    {
        "spec": urban_nocash,
        "group": "urban_vehicle_transfer_nonrecipient_ifls4",
        "post": "post_subsidy",
        "heat": MAIN_TEMP_MEASURE,
        "label": r"\shortstack{Urban Vehicle Owners\\No Cash Transfer}",
    },
    {
        "spec": urban_cash,
        "group": "urban_vehicle_transfer_recipient_ifls4",
        "post": "post_subsidy",
        "heat": MAIN_TEMP_MEASURE,
        "label": r"\shortstack{Urban Vehicle Owners\\Cash Transfer}",
    },
    {
        "spec": jobloss,
        "group": JOB_LOSS_MAIN,
        "post": None,
        "heat": MAIN_TEMP_MEASURE,
        "label": r"Job Loss",
    },
]

# \resizebox{\linewidth}{!}{%
TABLE_TEMPLATE = r"""
\begin{tabular}{@{}lccccccc}
\toprule
 & \multicolumn{7}{c}{CES-D z-score} \\
\cmidrule(lr){2-8}
 & Palm Shock & \shortstack{Palm Shock\\Panel} & \shortstack{Palm Shock\\Price Drop} & Urban Vehicle Owners & \shortstack{Urban Vehicle Owners\\No Cash Transfer} & \shortstack{Urban Vehicle Owners\\Cash Transfer} & Job Loss \\
\cmidrule(lr){2-2} \cmidrule(lr){3-3} \cmidrule(lr){4-4} \cmidrule(lr){5-5} \cmidrule(lr){6-6} \cmidrule(lr){7-7} \cmidrule(lr){8-8}
 & (1) & (2) & (3) & (4) & (5) & (6) & (7) \\
\midrule\addlinespace[2.5pt]
{temperature_panel}
\midrule\addlinespace[2.5pt]
{wetbulb_panel}
\midrule\addlinespace[2.5pt]
Kecamatan & x & x & x & x & x & x & x \\
Month-Year & x & x & x & x & x & x & x \\
Individual & - & x & - & - & - & - & - \\
\midrule\addlinespace[2.5pt]
{observations_row}
{group_mean_row}
\bottomrule
\end{tabular}
"""


def replace_terms(text: str, replacements: dict[str, str]) -> str:
    parts = FORMULA_SPLIT_PATTERN.split(text)
    for index, part in enumerate(parts):
        if part in replacements:
            parts[index] = replacements[part]
    return "".join(parts)


def standardize_model_terms(model, replacements: dict[str, str]):
    coef_table = model.coef_table.copy()
    coef_table.index = pd.Index(
        [replace_terms(term, replacements) for term in coef_table.index.astype(str)],
        name=coef_table.index.name,
    )

    vcov = model.vcov.copy()
    vcov.index = pd.Index(
        [replace_terms(term, replacements) for term in vcov.index.astype(str)],
        name=vcov.index.name,
    )
    vcov.columns = pd.Index(
        [replace_terms(term, replacements) for term in vcov.columns.astype(str)],
        name=vcov.columns.name,
    )
    return replace(model, coef_table=coef_table, vcov=vcov)


def regression_runner(specs: list[dict]):
    models = []
    for spec_data in specs:
        model = run_regression_with_caching(
            spec_data["spec"],
            vcov_type=KABUPATEN_CLUSTER,
        )
        replacements = {
            spec_data["group"]: "group",
            spec_data["heat"]: "heat",
        }
        if spec_data["post"] is not None:
            replacements[spec_data["post"]] = "post"
        models.append(standardize_model_terms(model, replacements))
    return models


def coefficient_stats(model, term: str) -> tuple[float, float, float]:
    if term not in model.coef_table.index:
        return np.nan, np.nan, np.nan
    coefficient = float(model.coef_table.loc[term, "b"])
    standard_error = float(model.coef_table.loc[term, "se"])
    p_value = float(model.coef_table.loc[term, "p"])
    return coefficient, standard_error, p_value


def differential_impact_stats(models) -> list[tuple[float, float, float]]:
    stats = []
    for model in models:
        term = (
            "group:post:heat"
            if "group:post:heat" in model.coef_table.index
            else "group:heat"
        )
        stats.append(coefficient_stats(model, term))
    return stats


def heat_stats(models) -> list[tuple[float, float, float]]:
    return [coefficient_stats(model, "heat") for model in models]


def sharpened_q_values(
    temperature_models, wetbulb_models, coefficient_stats_fn
) -> tuple[list[str], list[str]]:
    """Anderson (2008) sharpened FDR q-values for one coefficient row of Table B.

    The coefficient's 14 estimates (7 columns x both panels) form one family;
    the differential-impact and heat rows are corrected as separate families.
    """
    stats = coefficient_stats_fn(temperature_models) + coefficient_stats_fn(
        wetbulb_models
    )
    q_values = [f"[{q:.3f}]" for q in compute_q([p_value for _, _, p_value in stats])]
    n_temperature = len(temperature_models)
    return q_values[:n_temperature], q_values[n_temperature:]


def wetbulb_specs(
    original_specs: list[
        dict[str, RegressionSpec | str | None] | dict[str, RegressionSpec | str]
    ] = TABLE_SPECS,
) -> list[dict]:
    specs = []
    for spec_data in original_specs:
        old_spec = spec_data["spec"]
        assert isinstance(old_spec, RegressionSpec)
        specs.append(
            {
                **spec_data,
                "spec": update_formula_search_replace(
                    old_spec,
                    MAIN_TEMP_MEASURE,
                    WETBULB_MEASURE,
                ),
                "heat": WETBULB_MEASURE,
            }
        )
    return specs


def panel_rows(
    label: str,
    models,
    q_values: list[str] | None = None,
    heat_q_values: list[str] | None = None,
) -> str:
    """Panel rows; [q] rows are shown only when q-values are given (Table B)."""
    differential_coefs, differential_ses = coefficient_rows(
        "Differential Impact of Heat", differential_impact_stats(models)
    )
    heat_coefs, heat_ses = coefficient_rows("Heat", heat_stats(models))
    return "\n".join(
        [
            rf"\multicolumn{{8}}{{l}}{{\text{{{label}}}}} \\",
            r"\midrule",
            differential_coefs,
            differential_ses,
            *([make_row("", q_values)] if q_values is not None else []),
            heat_coefs,
            heat_ses,
            *([make_row("", heat_q_values)] if heat_q_values is not None else []),
        ]
    )


def panel_stats(models) -> StatsGrid:
    """Differential-impact and heat rows of one panel, matching panel_rows."""
    differential_row = [
        regression_cell(*stats) for stats in differential_impact_stats(models)
    ]
    heat_row = [regression_cell(*stats) for stats in heat_stats(models)]
    return [differential_row, heat_row]


def stressed_group_proportions(specs: list[dict]) -> list[float]:
    return [spec_data["spec"].df[spec_data["group"]].mean() for spec_data in specs]


def stressed_group_proportion_row(specs: list[dict]) -> str:
    return make_row(
        "Stressed Group Proportion",
        [f"{proportion:.3f}" for proportion in stressed_group_proportions(specs)],
    )


def observation_counts(models) -> list[int]:
    return [int(model.stats["N"]) for model in models]


def bottom_stats(specs: list[dict], models) -> StatsGrid:
    """Observations and Stressed Group Proportion rows, matching the table bottom."""
    return [
        bottom_row(observation_counts(models)),
        bottom_row(stressed_group_proportions(specs)),
    ]


def build_table(temperature_models, wetbulb_models) -> str:
    temperature_q_values, wetbulb_q_values = sharpened_q_values(
        temperature_models, wetbulb_models, differential_impact_stats
    )
    temperature_heat_q_values, wetbulb_heat_q_values = sharpened_q_values(
        temperature_models, wetbulb_models, heat_stats
    )
    observations_rows = make_row(
        "Observations", [f"{int(model.stats['N']):,}" for model in temperature_models]
    )
    return (
        TABLE_TEMPLATE.replace(
            "{temperature_panel}",
            panel_rows(
                "7-day mean Temperature",
                temperature_models,
                temperature_q_values,
                temperature_heat_q_values,
            ),
        )
        .replace(
            "{wetbulb_panel}",
            panel_rows(
                "7-day mean Wet-bulb",
                wetbulb_models,
                wetbulb_q_values,
                wetbulb_heat_q_values,
            ),
        )
        .replace("{observations_row}", observations_rows)
        .replace("{group_mean_row}", stressed_group_proportion_row(TABLE_SPECS))
    )


def make_table() -> None:
    temperature_models = regression_runner(TABLE_SPECS)
    wetbulb_models = regression_runner(wetbulb_specs())
    TABLE_FILE.parent.mkdir(parents=True, exist_ok=True)
    TABLE_FILE.write_text(
        build_table(temperature_models, wetbulb_models), encoding="utf-8"
    )
    write_table_stats(
        "b",
        panel_stats(temperature_models)
        + panel_stats(wetbulb_models)
        + bottom_stats(TABLE_SPECS, temperature_models),
    )


if __name__ == "__main__":
    make_table()
