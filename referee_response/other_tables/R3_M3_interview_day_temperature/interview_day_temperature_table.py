"""Table R3.M3: heat x stressor interactions with interview-day temperature.

Response to Reviewer 3, minor comment on the conceptual framework. Re-estimates the
seven columns of Table B with the interview-day mean temperature (Panel A) and the
interview-day mean wet-bulb temperature (Panel B) in place of the 7-day means.
Samples, controls, fixed effects and clustering are those of Table B.

Writes interview_day_temperature_results.csv next to this script.

Run from the repository root:
uv run python referee_response/other_tables/R3_M3_interview_day_temperature/interview_day_temperature_table.py
"""

import pathlib
import warnings

import pandas as pd
import pyfixest as pf

warnings.filterwarnings("ignore")

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[2]
INPUT = ROOT / "data" / "generated" / "30_analysis_table_input.parquet"

CONTROLS = [
    "age", "female", "edu_yrs_nullable", "married", "widowed", "divorced",
    "ethnicity_nullable", "religion_nullable",
]
HEATS = {
    "tmean_c": "Panel A: interview-day mean temperature",
    "wetbulb_c": "Panel B: interview-day mean wet-bulb temperature",
}

# (column label, stressor group, post variable, IFLS5 only, individual fixed effects)
SPECS = [
    ("(1) Palm shock", "palm_farmer_hh_ifls4", "ifls5", False, False),
    ("(2) Palm shock, panel", "palm_farmer_hh_ifls4", "ifls5", False, True),
    ("(3) Palm shock, price drop", "palm_price_gap_z", "ifls5", False, False),
    ("(4) Urban vehicle owners", "urban_vehicle_hh_ifls4", "post_subsidy", True, False),
    ("(5) Urban vehicle owners, no cash transfer",
     "urban_vehicle_transfer_nonrecipient_ifls4", "post_subsidy", True, False),
    ("(6) Urban vehicle owners, cash transfer",
     "urban_vehicle_transfer_recipient_ifls4", "post_subsidy", True, False),
    ("(7) Job loss", "job_loss_180d", None, False, False),
]


def sample(df, heat, group, post, ifls5_only, panel):
    d = df[df.ifls5 == 1] if ifls5_only else df
    need = ["cesd_z", heat, group, "month", "year", "gadm_fullcode",
            "kabupaten_full_code", *CONTROLS]
    if post and post != "ifls5":
        need.append(post)
    d = d.dropna(subset=need).copy()
    d["G"] = d[group].astype(float)
    if post:
        d["P"] = d[post].astype(float)
    if panel:  # drop singletons in the individual and kecamatan fixed effects
        while True:
            keep = (d.groupby("pidlink").pidlink.transform("size") > 1) & (
                d.groupby("gadm_fullcode").pidlink.transform("size") > 1)
            if keep.all():
                break
            d = d[keep]
    return d


def formula(heat, post, panel):
    ctrl = " + ".join(CONTROLS)
    if panel:
        return (f"cesd_z ~ {heat} + G:P:{heat} + G:{heat} + P:{heat} + G:P + {ctrl}"
                " | month^year + gadm_fullcode + pidlink")
    if post:
        return f"cesd_z ~ G*P*{heat} + {ctrl} | month^year + gadm_fullcode"
    return f"cesd_z ~ G*{heat} + {ctrl} | month^year + gadm_fullcode"


def main():
    df = pd.read_parquet(INPUT)
    df["ifls5"] = (df.wave == "IFLS5").astype(int)
    rows = []
    for heat, panel_label in HEATS.items():
        for label, group, post, ifls5_only, panel in SPECS:
            d = sample(df, heat, group, post, ifls5_only, panel)
            m = pf.feols(formula(heat, post, panel), data=d,
                         vcov={"CRV1": "kabupaten_full_code"})
            t = m.tidy()
            term = {"G", heat} | ({"P"} if post else set())
            x = t.loc[[i for i in t.index if set(i.split(":")) == term][0]]
            rows.append({
                "panel": panel_label,
                "column": label,
                "estimate": round(float(x["Estimate"]), 3),
                "se": round(float(x["Std. Error"]), 3),
                "p": round(float(x["Pr(>|t|)"]), 3),
                "observations": int(m._N),
            })
    out = pd.DataFrame(rows)
    out.to_csv(HERE / "interview_day_temperature_results.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
