"""Appendix Table A.9: seasonal and regional controls for the palm price-exposure result.

Reviewer 3, comment 1 (shown as Table R3.1d in the response). The individual-fixed-effects palm specification with
(1) no additional controls,
(2) palm group x calendar-month fixed effects,
(3) baseline-province-specific heat slopes,
(4) both.
The exposure is the palm price-exposure measure, on the palm-proxy panel sample.

Run from the repository root:
uv run python referee_response/replication/a9_seasonal_regional.py
"""

import pyfixest as pf

from _common import CLUSTER, CONTROLS, HEATS, Results, load, term

PROXY = "palm_farmer_hh_ifls4"
EXPOSURES = {"price_exposure": "palm_price_gap_z"}
COLUMNS = {"baseline": (False, False), "palm_x_month": (True, False),
           "province_x_heat": (False, True), "both": (True, True)}


def main():
    df, out = load(), Results("a9")
    baseline_province = df.loc[df["ifls5"] == 0].set_index("pidlink")["province_code"]
    df["baseline_province"] = df["pidlink"].map(baseline_province)
    df = df.dropna(subset=[PROXY, "baseline_province"]).copy()
    df["palm_month"] = (df[PROXY].astype(int).astype(str) + "_" + df["month"].astype(int).astype(str))
    for table, exposure in EXPOSURES.items():
        d = df.dropna(subset=[exposure]).copy()
        d["G"] = d[exposure].astype(float)
        for heat in HEATS:
            for label, (palm_month, province_heat) in COLUMNS.items():
                rhs = f"{heat} + G:ifls5:{heat} + G:{heat} + ifls5:{heat} + G:ifls5 + {CONTROLS}"
                if province_heat:
                    rhs += f" + C(baseline_province):{heat}"
                fixed_effects = "month^year + gadm_fullcode + pidlink" + (" + palm_month" if palm_month else "")
                model = pf.feols(f"cesd_z ~ {rhs} | {fixed_effects}", data=d, vcov=CLUSTER)
                out.add_row(f"{table}|{heat}|{label}", term(model, {"G", "ifls5", heat}), model._N)
    out.save()


if __name__ == "__main__":
    main()
