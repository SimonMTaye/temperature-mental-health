"""Table R3.2a: change in the heat slope for agricultural households, by province group.

Reviewer 3, comment 2(a). One individual-fixed-effects regression interacts heat x IFLS5
with baseline agricultural household, baseline palm province and their product. Each
reported number is the implied IFLS5-minus-IFLS4 change in the heat slope for one group
(a sum of coefficients, with its district-clustered standard error). The table shows the
two agricultural groups; the two non-agricultural groups are saved as well.

Run from the repository root:
uv run python code/analysis/updates/tables/table_rr_v_palm_four_groups.py
"""

import numpy as np
import pandas as pd
import pyfixest as pf
from scipy import stats

from _rr_common import CLUSTER, CONTROLS, Results, drop_singletons, load

HEAT = "tmean_7d"
GROUPS = {
    "other_provinces_nonagricultural": (0, 0),
    "other_provinces_agricultural": (1, 0),
    "palm_provinces_nonagricultural": (0, 1),
    "palm_provinces_agricultural": (1, 1),
}


def main():
    df, out = load(), Results("r3_2a", "table_rr_v_palm_four_groups")
    baseline = df.loc[df["ifls5"] == 0].set_index("pidlink")
    df["A"] = df["pidlink"].map(baseline["farmer_hh"]).astype(float)
    df["R"] = df["pidlink"].map(baseline["palm_region"]).astype(float)
    df = df.dropna(subset=["palm_farmer_hh_ifls4", "A", "R", "cesd_z", HEAT]).copy()
    formula = (
        f"cesd_z ~ {HEAT} + ifls5:{HEAT} + A:{HEAT} + R:{HEAT} + A:R:{HEAT}"
        f" + A:ifls5 + R:ifls5 + A:R:ifls5"
        f" + A:ifls5:{HEAT} + R:ifls5:{HEAT} + A:R:ifls5:{HEAT}"
        f" + {CONTROLS} | month^year + gadm_fullcode + pidlink"
    )
    model = pf.feols(formula, data=df, vcov=CLUSTER)
    coefficients = model.coef()
    vcov = pd.DataFrame(
        model._vcov, index=coefficients.index, columns=coefficients.index
    )
    used = drop_singletons(df, ["pidlink", "gadm_fullcode", ["month", "year"]])
    assert len(used) == model._N
    clusters = used["kabupaten_full_code"].nunique()

    def combination(weights):
        estimate = float(weights @ coefficients)
        se = float(np.sqrt(weights @ vcov @ weights))
        return estimate, se, float(2 * stats.t.sf(abs(estimate / se), clusters - 1))

    for label, (a, r) in GROUPS.items():
        weights = pd.Series(0.0, index=coefficients.index)
        for name in weights.index:
            parts = set(name.split(":"))
            if {"ifls5", HEAT} <= parts:
                weights[name] = float(
                    all({"A": a, "R": r}[other] for other in parts - {"ifls5", HEAT})
                )
        group = used.loc[(used["A"] == a) & (used["R"] == r)]
        out.add(f"{label}|slope_change", *combination(weights), n=len(group))
        out.add(f"{label}|respondents", n=group["pidlink"].nunique())
    weights = pd.Series(0.0, index=coefficients.index)
    for name in weights.index:
        parts = set(name.split(":"))
        if {"ifls5", HEAT, "R"} <= parts:
            weights[name] = 1.0
    out.add(
        "agricultural_palm_minus_other|difference", *combination(weights), n=model._N
    )
    out.save()


if __name__ == "__main__":
    main()
