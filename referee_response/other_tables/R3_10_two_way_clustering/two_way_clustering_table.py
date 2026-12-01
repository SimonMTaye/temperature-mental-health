"""Table R3.10 (appendix Table A.10): two-way clustered p-values for Table B.

Response to Reviewer 3, comment 10. Re-estimates the seven mean-temperature columns
of Table B and reports the p-value of the heat x stressor interaction under
(i) one-way clustering by kabupaten, as in the paper, and
(ii) two-way clustering by kabupaten and by calendar month-year of interview.

The wild cluster bootstrap rows of the same table come from
code/analysis/updates/tables/wild_cluster_bootstrap_table_b.R on main.

Writes two_way_clustering_results.csv next to this script.

Run from the repository root:
uv run python referee_response/other_tables/R3_10_two_way_clustering/two_way_clustering_table.py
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
HEAT = "tmean_7d"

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
VCOVS = {
    "one_way": {"CRV1": "kabupaten_full_code"},
    "two_way": {"CRV1": "kabupaten_full_code + my"},
}


def sample(df, group, post, ifls5_only, panel):
    d = df[df.ifls5 == 1] if ifls5_only else df
    need = ["cesd_z", HEAT, group, "month", "year", "gadm_fullcode",
            "kabupaten_full_code", *CONTROLS]
    if post and post != "ifls5":
        need.append(post)
    d = d.dropna(subset=need).copy()
    d["G"] = d[group].astype(float)
    if post:
        d["P"] = d[post].astype(float)
    # drop fixed-effect singletons, as the estimator does, so cluster counts
    # refer to the estimation sample
    fes = ["my", "gadm_fullcode"] + (["pidlink"] if panel else [])
    while True:
        keep = pd.Series(True, index=d.index)
        for fe in fes:
            keep &= d.groupby(fe)[fe].transform("size") > 1
        if keep.all():
            break
        d = d[keep]
    return d


def formula(post, panel):
    ctrl = " + ".join(CONTROLS)
    if panel:
        return (f"cesd_z ~ {HEAT} + G:P:{HEAT} + G:{HEAT} + P:{HEAT} + G:P + {ctrl}"
                " | month^year + gadm_fullcode + pidlink")
    if post:
        return f"cesd_z ~ G*P*{HEAT} + {ctrl} | month^year + gadm_fullcode"
    return f"cesd_z ~ G*{HEAT} + {ctrl} | month^year + gadm_fullcode"


def main():
    df = pd.read_parquet(INPUT)
    df["ifls5"] = (df.wave == "IFLS5").astype(int)
    df["my"] = df.year.astype(int).astype(str) + "_" + df.month.astype(int).astype(str)
    rows = []
    for label, group, post, ifls5_only, panel in SPECS:
        d = sample(df, group, post, ifls5_only, panel)
        term = {"G", HEAT} | ({"P"} if post else set())
        row = {"column": label}
        for name, vcov in VCOVS.items():
            m = pf.feols(formula(post, panel), data=d, vcov=vcov)
            t = m.tidy()
            x = t.loc[[i for i in t.index if set(i.split(":")) == term][0]]
            row["estimate"] = round(float(x["Estimate"]), 3)
            row[f"se_{name}"] = round(float(x["Std. Error"]), 3)
            row[f"p_{name}"] = round(float(x["Pr(>|t|)"]), 3)
            row["observations"] = int(m._N)
        row["kabupaten_clusters"] = int(d.kabupaten_full_code.nunique())
        row["month_year_clusters"] = int(d.my.nunique())
        rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(HERE / "two_way_clustering_results.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
