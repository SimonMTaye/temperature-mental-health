"""Table R2.4: are the palm, fuel and job-loss heat interactions equal?

Reviewer 2, comment 4. Panel A re-estimates Table 3, columns 1, 4 and 7. Panel B stacks
the three specifications: each equation keeps its own sample, regressors and fixed
effects, and standard errors are clustered by district across the stack, so respondents
who appear in more than one design are accounted for. Two Wald tests on the three
interaction coefficients: all equal, and all zero.

Run from the repository root:
uv run python code/analysis/updates/tables/table_rr_aa_shock_equality_test.py

Writes output/tables/table_rr_aa_shock_equality_test.tex (cell values in
output/stats/table_rr_aa/).
"""

import numpy as np
import pandas as pd
import pyfixest as pf
from library.config import TABLE_OUTPUT
from library.table_builder import coefficient_rows, make_row
from library.table_stats import bottom_cell, regression_cell, write_table_stats
from scipy import stats

from _rr_common import CLUSTER, CONTROL_LIST, HEATS, Results, load, regression_stats

# design: (stressor group, post variable, IFLS5 only)
DESIGNS = {
    "palm": ("palm_farmer_hh_ifls4", "ifls5", False),
    "fuel": ("urban_vehicle_hh_ifls4", "post_subsidy", True),
    "job_loss": ("job_loss_180d", None, False),
}
CATEGORICAL = ["ethnicity_nullable", "religion_nullable"]
DESIGN_LABELS = {
    "palm": "Palm Shock (Table B, column 1)",
    "fuel": "Fuel Subsidy Cut (Table B, column 4)",
    "job_loss": "Job Loss (Table B, column 7)",
}
WALD_TESTS = {
    "wald_all_equal_chi2_2": r"Equal to Each Other: Wald $\chi^2(2)$",
    "wald_all_zero_chi2_3": r"All Equal to Zero: Wald $\chi^2(3)$",
}

TABLE_FILE = TABLE_OUTPUT / "table_rr_aa_shock_equality_test.tex"
TABLE_TEMPLATE = r"""
\begin{tabular}{@{}lcc}
\toprule
 & \multicolumn{2}{c}{CES-D z-score} \\
\cmidrule(lr){2-3}
 & \shortstack{7-day mean\\Temperature} & \shortstack{7-day mean\\Wet-bulb} \\
\cmidrule(lr){2-2} \cmidrule(lr){3-3}
 & (1) & (2) \\
\midrule\addlinespace[2.5pt]
\multicolumn{3}{l}{\text{Panel A. Differential Impact of Heat, by Design}} \\
\midrule
{design_rows}
\midrule\addlinespace[2.5pt]
\multicolumn{3}{l}{\text{Panel B. Tests on the Three Coefficients}} \\
\midrule
{wald_rows}
\midrule\addlinespace[2.5pt]
Observations: Palm / Fuel / Job Loss & \multicolumn{2}{c}{{design_observations}} \\
{footer_rows}
\bottomrule
\end{tabular}
"""


def main() -> None:
    results = estimate()
    TABLE_FILE.write_text(build_table(results), encoding="utf-8")
    write_table_stats("rr_aa", table_stats(results))


def design_frame(data, design, heat):
    """Rows and regressors of one design. Returns the frame, regressor names, target term."""
    group, post, ifls5_only = DESIGNS[design]
    needed = [
        "cesd_z",
        heat,
        group,
        "month",
        "year",
        "gadm_fullcode",
        "kabupaten_full_code",
        *CONTROL_LIST,
    ]
    df = data.loc[data["ifls5"] == 1] if ifls5_only else data
    df = df.dropna(subset=needed + ([post] if post else [])).copy()
    while True:
        keep = (df.groupby("gadm_fullcode")["gadm_fullcode"].transform("size") > 1) & (
            df.groupby("month_year")["month_year"].transform("size") > 1
        )
        if keep.all():
            break
        df = df.loc[keep]
    df = df.copy()
    g = df[group].astype(float)
    df["T"], df["G"], df["G_T"] = df[heat].astype(float), g, g * df[heat].astype(float)
    regressors, target = ["T", "G", "G_T"], "G_T"
    if post:
        p = df[post].astype(float)
        df["P"], df["G_P"], df["P_T"], df["G_P_T"] = (
            p,
            g * p,
            p * df["T"],
            g * p * df["T"],
        )
        regressors += ["P", "G_P", "P_T", "G_P_T"]
        target = "G_P_T"
    # Ethnicity and religion enter as indicator sets, as in the main tables.
    dummies = pd.get_dummies(df[CATEGORICAL].astype(str), drop_first=True, dtype=float)
    df = pd.concat([df, dummies], axis=1)
    controls = [c for c in CONTROL_LIST if c not in CATEGORICAL] + list(dummies.columns)
    return df, regressors + controls, target


def estimate() -> pd.DataFrame:
    data, out = load(), Results("r2_4")
    data["month_year"] = data["month"].astype(str) + "_" + data["year"].astype(str)
    for heat in HEATS:
        blocks, stack_terms, targets = [], [], []
        for design in DESIGNS:
            df, regressors, target = design_frame(data, design, heat)
            model = pf.feols(
                f"cesd_z ~ {' + '.join(regressors)} | month_year + gadm_fullcode",
                data=df,
                vcov=CLUSTER,
            )
            out.add_row(f"{heat}|{design}|separate", model.tidy().loc[target], model._N)
            # Equation-specific copies of the regressors and fixed effects for the stack.
            block = df[["cesd_z", "kabupaten_full_code", "pidlink", "wave"]].copy()
            for regressor in regressors:
                block[f"{design}__{regressor}"] = df[regressor].astype(float)
                stack_terms.append(f"{design}__{regressor}")
            block["fe_time"] = design + "_" + df["month_year"]
            block["fe_place"] = design + "_" + df["gadm_fullcode"].astype(str)
            blocks.append(block)
            targets.append(f"{design}__{target}")
        stack = pd.concat(blocks, ignore_index=True).fillna(
            {t: 0.0 for t in stack_terms}
        )
        stacked = pf.feols(
            f"cesd_z ~ {' + '.join(stack_terms)} | fe_time + fe_place",
            data=stack,
            vcov=CLUSTER,
        )
        names = list(stacked.tidy().index)
        index = [names.index(t) for t in targets]
        beta = stacked.tidy()["Estimate"].values[index]
        vcov = np.asarray(stacked._vcov)[np.ix_(index, index)]
        restrictions = np.array([[1.0, -1.0, 0.0], [1.0, 0.0, -1.0]])
        difference = restrictions @ beta
        equal = float(
            difference
            @ np.linalg.inv(restrictions @ vcov @ restrictions.T)
            @ difference
        )
        zero = float(beta @ np.linalg.inv(vcov) @ beta)
        out.add(
            f"{heat}|wald_all_equal_chi2_2",
            estimate=equal,
            p=float(stats.chi2.sf(equal, 2)),
        )
        out.add(
            f"{heat}|wald_all_zero_chi2_3",
            estimate=zero,
            p=float(stats.chi2.sf(zero, 3)),
        )
        out.add(
            f"{heat}|person_wave_observations",
            n=len(stack.drop_duplicates(["pidlink", "wave"])),
        )
        out.add(f"{heat}|district_clusters", n=stack["kabupaten_full_code"].nunique())
    return out.frame()


def p_value_cell(p: float) -> str:
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


def footer(results: pd.DataFrame) -> dict[str, int]:
    """Counts shared by both columns (from the mean-temperature stack)."""
    return {
        "Distinct Person-wave Observations": int(
            results.loc[f"{HEATS[0]}|person_wave_observations", "n"]
        ),
        "District Clusters": int(results.loc[f"{HEATS[0]}|district_clusters", "n"]),
    }


def build_table(results: pd.DataFrame) -> str:
    design_rows = []
    for design, label in DESIGN_LABELS.items():
        design_rows += coefficient_rows(
            label,
            regression_stats(results, [f"{heat}|{design}|separate" for heat in HEATS]),
        )
    wald_rows = []
    for test, label in WALD_TESTS.items():
        tests = results.loc[[f"{heat}|{test}" for heat in HEATS]]
        wald_rows += [
            make_row(label, [f"{value:.2f}" for value in tests["estimate"]]),
            make_row(r"\quad $p$-value", [p_value_cell(p) for p in tests["p"]]),
        ]
    design_observations = " / ".join(
        f"{int(results.loc[f'{HEATS[0]}|{design}|separate', 'n']):,}"
        for design in DESIGNS
    )
    footer_rows = [
        rf"{label} & \multicolumn{{2}}{{c}}{{{value:,}}} \\"
        for label, value in footer(results).items()
    ]
    return (
        TABLE_TEMPLATE.replace("{design_rows}", "\n".join(design_rows))
        .replace("{wald_rows}", "\n".join(wald_rows))
        .replace("{design_observations}", design_observations)
        .replace("{footer_rows}", "\n".join(footer_rows))
    )


def table_stats(results: pd.DataFrame) -> list:
    rows = [
        [
            regression_cell(*cell)
            for cell in regression_stats(
                results, [f"{heat}|{design}|separate" for heat in HEATS]
            )
        ]
        for design in DESIGNS
    ]
    for test in WALD_TESTS:
        tests = results.loc[[f"{heat}|{test}" for heat in HEATS]]
        rows.append(
            [
                {"stat": chi2, "pval": p}
                for chi2, p in zip(tests["estimate"], tests["p"])
            ]
        )
    rows.append(
        [
            bottom_cell(int(results.loc[f"{HEATS[0]}|{design}|separate", "n"]))
            for design in DESIGNS
        ]
    )
    rows += [[bottom_cell(value)] for value in footer(results).values()]
    return rows


if __name__ == "__main__":
    main()
