from library.config import TABLE_OUTPUT
from library.table_stats import write_table_stats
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
from library.render import make_regression_table, render_table_to_latex
from analysis.tables_v2.table_b_temperature_and_shock_effects import WETBULB_MEASURE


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
    # Wet-bulb versions of the baseline and sector x heat columns (paper Table A.5, Panel B).
    jobloss_slope_specs += [
        update_formula_search_replace(spec, MAIN_TEMP_MEASURE, WETBULB_MEASURE)
        for spec in jobloss_slope_specs[:2]
    ]
    titles = [spec.title for spec in jobloss_slope_specs]
    titles[4:] = ["Wet-bulb Job Loss", "Wet-bulb + Sector x Heat"]
    rename_dict = {
        JOB_LOSS_MAIN: "Job Loss",
        MAIN_TEMP_MEASURE: "Heat",
        WETBULB_MEASURE: "Heat",
    }
    n_columns = len(jobloss_slope_specs)
    table = make_regression_table(
        jobloss_slope_specs,
        rename=rename_dict,
        keep=["Job Loss:Heat"],
        titles=titles,
        custom_model_stats={
            "Respondents": [analysis_df["pidlink"].nunique()] * n_columns,
            "Respondents with job loss": [
                analysis_df.loc[analysis_df[JOB_LOSS_MAIN].eq(1), "pidlink"].nunique()
            ]
            * n_columns,
            "District clusters": [analysis_df["kabupaten_full_code"].nunique()]
            * n_columns,
        },
    )
    render_table_to_latex(
        table,
        TABLE_OUTPUT / "table_f_job_loss_controls.tex",
    )
    write_table_stats("f", table.coefficient_stats)


if __name__ == "__main__":
    make_table()
