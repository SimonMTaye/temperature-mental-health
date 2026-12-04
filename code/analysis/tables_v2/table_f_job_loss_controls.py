from library.caching import run_regression_with_caching
from library.config import TABLE_OUTPUT
from library.table_builder import coefficient_rows, make_row
from library.table_stats import (
    CellStats,
    bottom_row,
    regression_cell,
    write_table_stats,
)
from library.specs import (
    jobloss,
    JOB_LOSS_MAIN,
    MAIN_TEMP_MEASURE,
    analysis_df,
    CONTROLS,
    FE_NO_WAVE,
    RegressionSpec,
    update_formula_search_replace,
)
from analysis.tables_v2.table_b_temperature_and_shock_effects import WETBULB_MEASURE

TABLE_FILE = TABLE_OUTPUT / "table_f_job_loss_controls.tex"
TABLE_TEMPLATE = r"""
\begin{tabular}{@{}lcccc}
\toprule
 & \multicolumn{4}{c}{CES-D z-score} \\
\cmidrule(lr){2-5}
 & Job Loss & + Sector x Heat & + Age x Heat & + Education x Heat \\
\cmidrule(lr){2-2} \cmidrule(lr){3-3} \cmidrule(lr){4-4} \cmidrule(lr){5-5}
 & (1) & (2) & (3) & (4) \\
\midrule\addlinespace[2.5pt]
\multicolumn{5}{l}{\text{Panel A. 7-day mean Temperature}} \\
\midrule
{temperature_panel}
\midrule\addlinespace[2.5pt]
\multicolumn{5}{l}{\text{Panel B. 7-day mean Wet-bulb}} \\
\midrule
{wetbulb_panel}
\midrule\addlinespace[2.5pt]
Kecamatan & x & x & x & x \\
Month-Year & x & x & x & x \\
\midrule\addlinespace[2.5pt]
{observations_row}
{footer_rows}
\bottomrule
\end{tabular}
"""


def make_table() -> None:
    # Sector codes 1-10 (TK19AB / TK46G); respondents with no sector form their own category (0).
    analysis_df["jobloss_occupation_sector"] = (
        analysis_df["current_job_sector"]
        .combine_first(analysis_df["job_loss_sector"])
        .fillna(0)
        .astype("int64")
    )
    occupation_sector_codes = sorted(analysis_df["jobloss_occupation_sector"].unique())
    occupation_sector_terms = []
    for sector_code in occupation_sector_codes:
        if sector_code == 1:  # agriculture is the reference sector
            continue
        sector_column = f"jobloss_occ_sector_{sector_code}"
        analysis_df[sector_column] = (
            analysis_df["jobloss_occupation_sector"].eq(sector_code).astype("Int32")
        )
        occupation_sector_terms.append(sector_column)

    occupation_sector_slope_terms = " + ".join(
        f"{sector_column} + {sector_column}:{MAIN_TEMP_MEASURE}"
        for sector_column in occupation_sector_terms
    )
    jobloss_slope_specs = [
        jobloss,
        RegressionSpec(
            title="+ Sector x Heat",
            formula=(
                f"cesd_z ~ {JOB_LOSS_MAIN} * {MAIN_TEMP_MEASURE} "
                f"+ {occupation_sector_slope_terms} + {CONTROLS} | {FE_NO_WAVE}"
            ),
            df=analysis_df,
            tags=frozenset(["job-loss", "slope-robustness", "occupation-sector"]),
            show_terms=jobloss.show_terms,
        ),
        RegressionSpec(
            title="+ Age x Heat",
            formula=(
                f"cesd_z ~ {JOB_LOSS_MAIN} * {MAIN_TEMP_MEASURE} "
                f"+ age:{MAIN_TEMP_MEASURE} + {CONTROLS} | {FE_NO_WAVE}"
            ),
            df=analysis_df,
            tags=frozenset(["job-loss", "slope-robustness", "age-slope"]),
            show_terms=jobloss.show_terms,
        ),
        RegressionSpec(
            title="+ Education x Heat",
            formula=(
                f"cesd_z ~ {JOB_LOSS_MAIN} * {MAIN_TEMP_MEASURE} "
                f"+ edu_yrs_nullable:{MAIN_TEMP_MEASURE} + {CONTROLS} | {FE_NO_WAVE}"
            ),
            df=analysis_df,
            tags=frozenset(["job-loss", "slope-robustness", "education-slope"]),
            show_terms=jobloss.show_terms,
        ),
    ]
    # Panel A uses the 7-day mean temperature; Panel B repeats every column with
    # the 7-day mean wet-bulb (paper Table A.5).
    panel_models = {
        heat: [
            run_regression_with_caching(
                update_formula_search_replace(spec, MAIN_TEMP_MEASURE, heat)
            )
            for spec in jobloss_slope_specs
        ]
        for heat in [MAIN_TEMP_MEASURE, WETBULB_MEASURE]
    }
    panel_stats = {
        heat: [
            regression_cell(
                *model.coef_table.loc[f"{JOB_LOSS_MAIN}:{heat}", ["b", "se", "p"]]
            )
            for model in models
        ]
        for heat, models in panel_models.items()
    }
    n_columns = len(jobloss_slope_specs)
    footer = {
        "Respondents": analysis_df["pidlink"].nunique(),
        "Respondents with job loss": analysis_df.loc[
            analysis_df[JOB_LOSS_MAIN].eq(1), "pidlink"
        ].nunique(),
        "District clusters": analysis_df["kabupaten_full_code"].nunique(),
    }
    observations = [int(model.stats["N"]) for model in panel_models[MAIN_TEMP_MEASURE]]

    table = (
        TABLE_TEMPLATE.replace(
            "{temperature_panel}", panel_rows(panel_stats[MAIN_TEMP_MEASURE])
        )
        .replace("{wetbulb_panel}", panel_rows(panel_stats[WETBULB_MEASURE]))
        .replace("{observations_row}", make_row("Observations", observations))
        .replace(
            "{footer_rows}",
            "\n".join(
                make_row(label, [value] * n_columns) for label, value in footer.items()
            ),
        )
    )
    TABLE_FILE.write_text(table, encoding="utf-8")
    write_table_stats(
        "f",
        [
            panel_stats[MAIN_TEMP_MEASURE],
            panel_stats[WETBULB_MEASURE],
            bottom_row(observations),
            *[bottom_row([value] * n_columns) for value in footer.values()],
        ],
    )


def panel_rows(stats: list[CellStats]) -> str:
    coefficients, standard_errors = coefficient_rows(
        r"Job Loss $\times$ Heat",
        [(cell["coeff"], cell["se"], cell["pval"]) for cell in stats],
    )
    return f"{coefficients}\n{standard_errors}"


if __name__ == "__main__":
    make_table()
