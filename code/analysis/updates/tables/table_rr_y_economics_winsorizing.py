"""Table R2.M1: household work income winsorized at the 95th and 99th percentile.

Reviewer 2, minor comment 1. The two columns of the paper's Table A.5 (palm shock and
job loss) with the outcome capped at the 95th percentile, as in the paper, and at the
99th percentile. The DV mean is the mean of the capped outcome over the analysis file,
as in the paper's table.

Run from the repository root:
uv run python code/analysis/updates/tables/table_rr_y_economics_winsorizing.py
"""

import pyfixest as pf

from _rr_common import CLUSTER, CONTROLS, Results, load

OUTCOME = "job_earnings_hh_real_usd"


def main():
    df, out = load(), Results("r2_m1", "table_rr_y_economics_winsorizing")
    df["P"] = df["palm_farmer_hh_ifls4"].astype(float)
    df["J"] = df["job_loss_180d"].astype(float)
    for cap in [0.95, 0.99]:
        d = df.copy()
        d[OUTCOME] = d[OUTCOME].clip(upper=d[OUTCOME].quantile(cap))
        out.add(f"p{int(cap * 100)}|dv_mean", estimate=d[OUTCOME].mean())
        for label, rhs, name in [
            ("palm_shock", "P*ifls5", "P:ifls5"),
            ("job_loss", "J", "J"),
        ]:
            model = pf.feols(
                f"{OUTCOME} ~ {rhs} + {CONTROLS} | month^year + gadm_fullcode",
                data=d,
                vcov=CLUSTER,
            )
            out.add_row(f"p{int(cap * 100)}|{label}", model.tidy().loc[name], model._N)
            out.add(f"p{int(cap * 100)}|{label}|r2", estimate=model._r2)
    out.save()


if __name__ == "__main__":
    main()
