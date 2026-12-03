"""Figure 1 (main paper): temperature descriptives, with the 7-day mean added to Panel A.

Response to Reviewer 3, internal inconsistencies ("Figure 1 notes"). This is the
repository's code/analysis/figures/figure_a_temperature_descriptives.py with one
change: Panel A overlays the distribution of the 7-day mean temperature (the main
exposure in the regressions) on the distribution of the interview-day mean.
Panels B and C are unchanged.

The descriptives are kecamatan-date weighted: each unique
kecamatan_full_code x interview_date x wave observation contributes once.

Writes figures/figure_a_temperature_descriptives.pdf and .png in this folder.

Run from the repository root:
uv run python referee_response/replication/figure_1_temperature_distribution.py
"""

from pathlib import Path

import pandas as pd
from plotnine import (
    aes,
    element_blank,
    element_text,
    geom_errorbar,
    geom_histogram,
    geom_point,
    ggplot,
    labs,
    scale_color_manual,
    scale_fill_manual,
    scale_x_continuous,
    theme,
    theme_minimal,
)

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
FIGURE_OUTPUT = HERE / "figures"
FIGURE_OUTPUT.mkdir(exist_ok=True)
ANALYSIS_INPUT = PROJECT / "data" / "generated" / "30_analysis_table_input.parquet"
PDF_OUTPUT = FIGURE_OUTPUT / "figure_a_temperature_descriptives.pdf"
PNG_OUTPUT = FIGURE_OUTPUT / "figure_a_temperature_descriptives.png"

REQUIRED_COLUMNS = [
    "kecamatan_full_code",
    "interview_datetime",
    "wave",
    "month",
    "year",
    "tmean_c",
    "tmean_7d",
    "tmax_c",
    "tmin_c",
]

WAVE_ORDER = ["IFLS4", "IFLS5"]
MONTH_BREAKS = list(range(1, 13))
FIGURE_THEME = theme_minimal(base_family="DejaVu Serif", base_size=8) + theme(
    panel_grid_major_x=element_blank(),
    panel_grid_minor_x=element_blank(),
    plot_title=element_text(size=9),
    legend_position="bottom",
    legend_title=element_text(size=7),
    legend_text=element_text(size=7),
)


if __name__ == "__main__":
    FIGURE_OUTPUT.mkdir(parents=True, exist_ok=True)
    df: pd.DataFrame = pd.read_parquet(ANALYSIS_INPUT)
    df = (
        df[REQUIRED_COLUMNS]
        .dropna(subset=["kecamatan_full_code", "interview_datetime", "wave", "tmean_c"])
        .copy()
    )
    df = df[df["tmean_c"] > 0].copy()
    df["interview_date"] = pd.to_datetime(df["interview_datetime"]).dt.normalize()
    df["month"] = df["month"].astype(int)
    df["year"] = df["year"].astype(int)
    df = df.drop_duplicates(["kecamatan_full_code", "interview_date", "wave"])

    monthly = (
        df.groupby("month", observed=True)
        .agg(
            median_tmean=("tmean_c", "median"),
            p25_tmean=("tmean_c", lambda s: s.quantile(0.25)),
            p75_tmean=("tmean_c", lambda s: s.quantile(0.75)),
            n=("tmean_c", "size"),
        )
        .reset_index()
        .sort_values("month")
    )

    kab_month_wave = (
        df.groupby(["kecamatan_full_code", "month", "wave"], observed=True)["tmean_c"]
        .mean()
        .unstack("wave")
    )
    if set(WAVE_ORDER).issubset(kab_month_wave.columns):
        monthly_delta = (
            kab_month_wave["IFLS5"]
            .sub(kab_month_wave["IFLS4"])
            .dropna()
            .rename("delta_tmean_c")
            .reset_index()
        )
        monthly_change = (
            monthly_delta.groupby("month", observed=True)
            .agg(
                median_change=("delta_tmean_c", "median"),
                p25_change=("delta_tmean_c", lambda s: s.quantile(0.25)),
                p75_change=("delta_tmean_c", lambda s: s.quantile(0.75)),
                n=("delta_tmean_c", "size"),
            )
            .reset_index()
            .sort_values("month")
        )
    else:
        monthly_change = pd.DataFrame(
            columns=["month", "median_change", "p25_change", "p75_change", "n"]
        )
    if monthly_change.empty:
        raise ValueError(
            "no same-month kabupaten observations are available in both waves"
        )

    # Panel A overlays the interview-day mean and the 7-day mean (the main
    # exposure in the regressions) for the same kecamatan-date observations.
    distribution = df.melt(
        id_vars=["kecamatan_full_code", "interview_date", "wave"],
        value_vars=["tmean_c", "tmean_7d"],
        var_name="measure",
        value_name="temperature",
    ).dropna(subset=["temperature"])
    distribution["measure"] = pd.Categorical(
        distribution["measure"].map(
            {"tmean_c": "Interview-day mean", "tmean_7d": "7-day mean"}
        ),
        categories=["Interview-day mean", "7-day mean"],
    )
    distribution_panel = (
        ggplot(distribution, aes(x="temperature", fill="measure", color="measure"))
        + geom_histogram(binwidth=0.5, position="identity", size=0.6)
        + scale_fill_manual(values=["#b3b3b3", "#00000000"])
        + scale_color_manual(values=["#b3b3b3", "#d95f02"])
        + labs(
            title="Panel A: Distribution of temperature",
            x="Mean temperature (°C)",
            y="Observations",
        )
        + FIGURE_THEME
        + theme(legend_title=element_blank())
    )

    monthly_panel = (
        ggplot(monthly, aes(x="month", y="median_tmean"))
        + geom_errorbar(aes(ymin="p25_tmean", ymax="p75_tmean"), width=0.18)
        + geom_point(size=2.2)
        + scale_x_continuous(breaks=MONTH_BREAKS, limits=(0.5, 12.5))
        + labs(
            title="Panel B: Temperature across the year",
            x="Month",
            y="Daily mean temperature (°C)",
        )
        + FIGURE_THEME
    )

    monthly_change = monthly_change[monthly_change["n"] > 1]
    change_panel = (
        ggplot(monthly_change, aes(x="month", y="median_change"))
        + geom_errorbar(aes(ymin="p25_change", ymax="p75_change"), width=0.18)
        + geom_point(size=2.2)
        + scale_x_continuous(breaks=MONTH_BREAKS, limits=(0.5, 12.5))
        + labs(
            title="Panel C: Change from IFLS4 to IFLS5",
            x="Month",
            y="Change in Temperature (°C)",
        )
        + FIGURE_THEME
    )

    (distribution_panel / (monthly_panel | change_panel)).save(
        PDF_OUTPUT, width=9.0, height=8.0
    )
    (distribution_panel / (monthly_panel | change_panel)).save(
        PNG_OUTPUT, width=9.0, height=8.0, dpi=300
    )
    print(f"wrote {PDF_OUTPUT}")
    print(f"wrote {PNG_OUTPUT}")
