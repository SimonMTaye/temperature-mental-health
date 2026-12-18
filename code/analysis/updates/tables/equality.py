"""Page 21. Test equality of the three heat interactions using design-specific regressors and fixed effects, clustering across designs by district."""

import numpy as np
import pandas as pd
import pyfixest as pf
from scipy import stats

from _rr_common import CLUSTER, CONTROL_LIST, HEATS, load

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


def equality_pvalues() -> dict[str, float]:
    data, out = load(), {}
    data["month_year"] = data["month"].astype(str) + "_" + data["year"].astype(str)
    for heat in HEATS:
        blocks, stack_terms, targets = [], [], []
        for design in DESIGNS:
            df, regressors, target = design_frame(data, design, heat)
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
        out[heat] = float(stats.chi2.sf(equal, 2))
    return out
