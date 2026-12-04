"""Table R2.4: are the palm, fuel and job-loss heat interactions equal?

Reviewer 2, comment 4. Panel A re-estimates Table 3, columns 1, 4 and 7. Panel B stacks
the three specifications: each equation keeps its own sample, regressors and fixed
effects, and standard errors are clustered by district across the stack, so respondents
who appear in more than one design are accounted for. Two Wald tests on the three
interaction coefficients: all equal, and all zero.

Run from the repository root:
uv run python code/analysis/updates/tables/table_rr_aa_shock_equality_test.py
"""

import numpy as np
import pandas as pd
import pyfixest as pf
from scipy import stats

from _rr_common import CLUSTER, CONTROL_LIST, HEATS, Results, load

# design: (stressor group, post variable, IFLS5 only)
DESIGNS = {
    "palm": ("palm_farmer_hh_ifls4", "ifls5", False),
    "fuel": ("urban_vehicle_hh_ifls4", "post_subsidy", True),
    "job_loss": ("job_loss_180d", None, False),
}
CATEGORICAL = ["ethnicity_nullable", "religion_nullable"]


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


def main():
    data, out = load(), Results("r2_4", "table_rr_aa_shock_equality_test")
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
    out.save()


if __name__ == "__main__":
    main()
