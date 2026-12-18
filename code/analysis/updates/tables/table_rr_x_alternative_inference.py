"""Table A.6. One- and two-way clustering and restricted wild cluster bootstrap. The two-way covariance matrix is projected onto the positive semidefinite cone before computing t tests."""

import os
import subprocess
from pathlib import Path
from data.config import GENERATED_DATA
import numpy as np
import pandas as pd
import pyfixest as pf
from library.config import TABLE_OUTPUT
from library.table_builder import coefficient_rows, make_row
from scipy import stats

from _rr_common import (
    CLUSTER,
    Results,
    counts,
    drop_singletons,
    load,
    regression_stats,
)
from _rr_table_3_baseline import SPECS, formula, sample

HEAT = "tmean_7d"
FOOTER = {
    "Kabupaten clusters": "kabupaten_clusters",
    "Month-year clusters (two-way row only)": "month_year_clusters",
}

TABLE_FILE = TABLE_OUTPUT / "table_rr_x_alternative_inference.tex"
TABLE_TEMPLATE = r"""
\begin{tabular}{@{}lccccccc}
\toprule
 & \multicolumn{7}{c}{CES-D z-score} \\
\cmidrule(lr){2-8}
 & Palm Shock & \shortstack{Palm Shock\\Panel} & \shortstack{Palm Shock\\Price Drop} & Urban Vehicle Owners & \shortstack{Urban Vehicle Owners\\No Cash Transfer} & \shortstack{Urban Vehicle Owners\\Cash Transfer} & Job Loss \\
\cmidrule(lr){2-2} \cmidrule(lr){3-3} \cmidrule(lr){4-4} \cmidrule(lr){5-5} \cmidrule(lr){6-6} \cmidrule(lr){7-7} \cmidrule(lr){8-8}
 & (1) & (2) & (3) & (4) & (5) & (6) & (7) \\
\midrule\addlinespace[2.5pt]
{coefficient_rows}
\midrule\addlinespace[2.5pt]
Kecamatan & x & x & x & x & x & x & x \\
Month-Year & x & x & x & x & x & x & x \\
Individual & - & x & - & - & - & - & - \\
\midrule\addlinespace[2.5pt]
{footer_rows}
\bottomrule
\end{tabular}
"""


def bootstrap(results: pd.DataFrame) -> pd.DataFrame:
    path = TABLE_OUTPUT.parent / "bootstrap.csv"
    subprocess.run([
        os.environ.get("RSCRIPT", "Rscript"), "--vanilla",
        str(Path(__file__).with_name("bootstrap.R")),
        str(GENERATED_DATA / "30_analysis_table_input.parquet"), str(path),
    ], check=True)
    boot = pd.read_csv(path)
    validate_bootstrap(results, boot)
    return boot


def validate_bootstrap(results, boot):
    one = np.array(regression_stats(results, column_items("one_way")))
    if list(boot["column"]) != list(range(1, 8)):
        raise ValueError("Bootstrap columns are missing or out of order.")
    for column, key in [("n", "one_way"), ("clusters", "kabupaten_clusters")]:
        if not np.array_equal(boot[column], counts(results, column_items(key))):
            raise ValueError("R and Python estimation sample counts differ.")
    if not np.allclose(boot["b"], one[:, 0], atol=1e-6, rtol=1e-5):
        raise ValueError("R and Python point estimates differ. Check factor coding and fixed effects.")
    if not (np.isfinite(boot[["wcb_p", "wcb_ci_low", "wcb_ci_high"]]).all().all()
            and boot.wcb_p.between(0, 1).all() and (boot.wcb_ci_low <= boot.wcb_ci_high).all()):
        raise ValueError("The bootstrap did not return valid inference for all columns.")


def main() -> None:
    results = estimate()
    TABLE_FILE.write_text(build_table(results, bootstrap(results)), encoding="utf-8")


def two_way_se_and_p(model, i, d):
    v = np.asarray(model._vcov)
    eigenvalues, eigenvectors = np.linalg.eigh((v + v.T) / 2)
    fixed = (eigenvectors * np.clip(eigenvalues, 0, None)) @ eigenvectors.T
    se = float(np.sqrt(fixed[i, i]))
    g_min = min(d["kabupaten_full_code"].nunique(), d["my"].nunique())
    p = float(2 * stats.t.sf(abs(float(model.coef().iloc[i])) / se, g_min - 1))
    return se, p


def estimate() -> pd.DataFrame:
    df, out = load(), Results("a6")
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
    return out.frame()


def column_items(item: str) -> list[str]:
    return [f"{spec[0]}|{item}" for spec in SPECS]


def footer(results: pd.DataFrame) -> dict[str, list[int]]:
    return {
        "Observations": counts(results, column_items("one_way")),
        **{
            label: counts(results, column_items(item)) for label, item in FOOTER.items()
        },
    }


def build_table(results: pd.DataFrame, boot: pd.DataFrame) -> str:
    one_way = regression_stats(results, column_items("one_way"))
    two_way = regression_stats(results, column_items("two_way"))
    coefficients, standard_errors = coefficient_rows(
        "Differential Impact of Heat", one_way
    )
    p_value_rows = [
        make_row(label, [f"[{p:.3f}]" for _, _, p in stats])
        for label, stats in [
            ("One-way clustered $p$ (kabupaten)", one_way),
            ("Two-way clustered $p$ (kabupaten, month-year)", two_way),
        ]
    ]
    p_value_rows += [
        make_row("Wild cluster bootstrap $p$ (kabupaten)", [f"[{p:.3f}]" for p in boot.wcb_p]),
        make_row(r"Wild cluster bootstrap 95\% CI", [
            f"[{lo:.3f}, {hi:.3f}]" for lo, hi in zip(boot.wcb_ci_low, boot.wcb_ci_high)
        ]),
    ]
    footer_rows = [make_row(label, values) for label, values in footer(results).items()]
    return TABLE_TEMPLATE.replace(
        "{coefficient_rows}", "\n".join([coefficients, standard_errors, *p_value_rows])
    ).replace("{footer_rows}", "\n".join(footer_rows))
