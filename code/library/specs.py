from pathlib import Path

import pandas as pd
from library.render import RegressionSpec, search_replace_term

PROJECT = Path(__file__).parent.parent.parent
from data.config import GENERATED_DATA
ANALYSIS_INPUT = GENERATED_DATA / "30_analysis_table_input.parquet"
CONTROLS_NULLABLE = "age + female + edu_yrs_nullable +  married + widowed + divorced + ethnicity_nullable + religion_nullable"
CONTROLS = CONTROLS_NULLABLE
CONTROLS_PANEL = CONTROLS
FE_WAVE = "month*year+ifls5+gadm_fullcode"
FE_NO_WAVE = "month*year+gadm_fullcode"
MAIN_TEMP_MEASURE = "tmean_7d"
JOB_LOSS_MAIN = "job_loss_180d"


def update_formula_search_replace(
    spec: RegressionSpec,
    old_term: str,
    new_term: str,
) -> RegressionSpec:
    """Return a spec with formula and displayed terms updated by whole-token replacement."""
    formula, found = search_replace_term(spec.formula, old_term, new_term)
    if not found:
        raise ValueError(f"{old_term!r} not found in formula: {spec.formula}")

    show_terms = None
    if spec.show_terms is not None:
        show_terms = frozenset(
            search_replace_term(term, old_term, new_term)[0] for term in spec.show_terms
        )

    return RegressionSpec(
        title=spec.title,
        formula=formula,
        df=spec.df,
        tags=spec.tags,
        show_terms=show_terms,
    )


def shock_triple_diff_panel(outcome: str, heat: str, group: str, post: str) -> str:
    """Return a formula for a triple-difference specification of shock effects in the IFLS5 panel."""
    return f"""
      {outcome} ~ {heat} + {group}:{post}:{heat} + {group}:{heat} + {post}:{heat} + {group}:{post} + {CONTROLS_PANEL} | {FE_NO_WAVE}+pidlink+{post}
    """


analysis_df = pd.read_parquet(ANALYSIS_INPUT)
analysis_df["ifls5"] = analysis_df["wave"] == "IFLS5"
wave5_df = analysis_df[analysis_df["ifls5"]].copy()


def build_palm_df() -> pd.DataFrame:
    """Return analysis_df plus alternative palm-farmer definitions (same rows, extra columns)."""
    wave5_palm = (
        analysis_df.query("wave == 'IFLS5'")
        .filter(items=["pidlink", "palm_farmer_hh"])
        .add_suffix("_ifls5")
        .rename(columns={"pidlink_ifls5": "pidlink"})
        .assign(
            palm_farmer_hh_ifls5=lambda df: (
                df["palm_farmer_hh_ifls5"].astype("Int32").fillna(0)
            )
        )
    )
    wave4 = (
        analysis_df.query("wave == 'IFLS4'")
        .filter(items=["pidlink", "farmer_hh", "palm_region"])
        .assign(
            farmer_non_palm_ifls4=lambda df: (
                df["farmer_hh"] & ~df["palm_region"]
            ).astype("Int32"),
        )
        .filter(items=["pidlink", "farmer_non_palm_ifls4"])
    )
    return (
        analysis_df.merge(wave4, on="pidlink", how="left", validate="m:1")
        .merge(wave5_palm, on="pidlink", how="left", validate="m:1")
        .assign(
            palm_farmer_both_waves=lambda df: (
                df["palm_farmer_hh_ifls5"] & df["palm_farmer_hh_ifls4"]
            ).astype("Int32"),
        )
    )


# Identification uses short-run deviations in weather within the fixed effects.
# Conditional on demographics and location and month-year effects, these deviations
# must be unrelated to omitted determinants of symptoms, including by exposure group.
temperature_spec = RegressionSpec(
    title="Main Effects of Temperature",
    formula=f"cesd_z ~ {MAIN_TEMP_MEASURE} + {CONTROLS} | {FE_NO_WAVE}",
    df=analysis_df,
    tags=frozenset(["mean-daily-temp", "temperature-effect"]),
    show_terms=frozenset([MAIN_TEMP_MEASURE]),
)

palm_shock = RegressionSpec(
    title="Palm Shock",
    formula=f"cesd_z ~ palm_farmer_hh_ifls4 * ifls5 * {MAIN_TEMP_MEASURE} + {CONTROLS} | {FE_NO_WAVE}",
    df=analysis_df,
    tags=frozenset(["palm-shock", "mean-daily-temp"]),
    show_terms=frozenset([f"palm_farmer_hh_ifls4:ifls5:{MAIN_TEMP_MEASURE}"]),
)


fuel_shock_urban_vehicle = RegressionSpec(
    title="Fuel Cut",
    formula=f"cesd_z ~ urban_vehicle_hh_ifls4 * post_subsidy * {MAIN_TEMP_MEASURE} + {CONTROLS} | {FE_NO_WAVE}",
    df=wave5_df,
    tags=frozenset(["fuel-shock", "mean-daily-temp"]),
    show_terms=frozenset([f"urban_vehicle_hh_ifls4:post_subsidy:{MAIN_TEMP_MEASURE}"]),
)

jobloss = RegressionSpec(
    title="Job Loss",
    formula=f"cesd_z ~ {JOB_LOSS_MAIN} * {MAIN_TEMP_MEASURE} + {CONTROLS} | {FE_NO_WAVE}",
    df=analysis_df,
    tags=frozenset(["job-loss", "mean-daily-temp"]),
    show_terms=frozenset([f"{JOB_LOSS_MAIN}:{MAIN_TEMP_MEASURE}"]),
)


palm_shock_panel = RegressionSpec(
    title="Palm Shocks - Panel",
    formula=shock_triple_diff_panel(
        outcome="cesd_z",
        heat=MAIN_TEMP_MEASURE,
        post="ifls5",
        group="palm_farmer_hh_ifls4",
    ),
    df=analysis_df,
    tags=frozenset(["palm-shock", "mean-daily-temp", "panel"]),
    show_terms=frozenset([f"palm_farmer_hh_ifls4:ifls5:{MAIN_TEMP_MEASURE}"]),
)
