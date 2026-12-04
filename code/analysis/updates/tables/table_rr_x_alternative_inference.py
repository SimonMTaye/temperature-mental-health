"""Appendix Table A.6: one-way and two-way clustered p-values.

Reviewer 3, comment 10 (shown as Table R3.10 in the response).
The seven mean-temperature columns of Table 3 with
(i) one-way clustering by kabupaten, as in the paper, and
(ii) two-way clustering by kabupaten and by calendar month-year of interview.

The two-way covariance matrix is not positive semi-definite in these models, so
negative eigenvalues are set to zero before the standard error is taken (Cameron,
Gelbach and Miller, 2011). R's fixest applies the same correction by default; the
numbers equal feols(..., vcov = ~kabupaten_full_code + month_year) in R.

The wild cluster bootstrap rows of the table come from
code/analysis/updates/one-off/wild_cluster_bootstrap_table_b.R.

Run from the repository root:
uv run python code/analysis/updates/tables/table_rr_x_alternative_inference.py
"""

import numpy as np
import pyfixest as pf
from scipy import stats

from _rr_common import CLUSTER, Results, drop_singletons, load
from _rr_table_3_baseline import SPECS, formula, sample

HEAT = "tmean_7d"


def two_way_se_and_p(model, i, d):
    v = np.asarray(model._vcov)
    eigenvalues, eigenvectors = np.linalg.eigh((v + v.T) / 2)
    fixed = (eigenvectors * np.clip(eigenvalues, 0, None)) @ eigenvectors.T
    se = float(np.sqrt(fixed[i, i]))
    g_min = min(d["kabupaten_full_code"].nunique(), d["my"].nunique())
    p = float(2 * stats.t.sf(abs(float(model.coef().iloc[i])) / se, g_min - 1))
    return se, p


def main():
    df, out = load(), Results("a6", "table_rr_x_alternative_inference")
    df["my"] = (
        df["year"].astype(int).astype(str) + "_" + df["month"].astype(int).astype(str)
    )
    for label, group, post, ifls5_only, panel in SPECS:
        d = sample(df, HEAT, group, post, ifls5_only).dropna(subset=["cesd_z"])
        # cluster counts refer to the estimation sample
        d = drop_singletons(d, ["my", "gadm_fullcode"] + (["pidlink"] if panel else []))
        parts = {"G", HEAT} | ({"P"} if post else set())
        one = pf.feols(formula(HEAT, post, panel), data=d, vcov=CLUSTER)
        names = list(one._coefnames)
        i = [k for k, name in enumerate(names) if set(name.split(":")) == parts][0]
        row = one.tidy().iloc[i]
        out.add(
            f"{label}|one_way",
            row["Estimate"],
            row["Std. Error"],
            row["Pr(>|t|)"],
            one._N,
        )
        two = pf.feols(
            formula(HEAT, post, panel),
            data=d,
            vcov={"CRV1": "kabupaten_full_code + my"},
        )
        se, p = two_way_se_and_p(two, i, d)
        out.add(f"{label}|two_way", float(two.coef().iloc[i]), se, p, two._N)
        out.add(f"{label}|kabupaten_clusters", n=d["kabupaten_full_code"].nunique())
        out.add(f"{label}|month_year_clusters", n=d["my"].nunique())
    out.save()


if __name__ == "__main__":
    main()
