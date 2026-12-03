"""Table R2.1: palm specification on two physical-health placebo outcomes.

Reviewer 2, comment 1. The individual-fixed-effects palm specification (Table 3,
column 2) on a count of physical-function limitations and on measured grip strength,
for respondents aged 40 or older at baseline, and on the CES-D score for the same
respondents.

Needs extra_data/r2_1_grip_strength_sample.parquet (physical-function and grip-strength
variables are not in the repository's analysis file; see README.md).

Run from the repository root:
uv run python referee_response/replication/r2_1_placebo_outcomes.py
"""

import pyfixest as pf

from _common import CLUSTER, CONTROLS, HEATS, Results, load_extra

OUTCOMES = {"cesd": "cesd_z", "physical_limitations": "function9_count_baseline_z",
            "grip_strength": "grip_mean_kg_baseline_z"}


def main():
    d, out = load_extra("r2_1_grip_strength_sample.parquet"), Results("r2_1")
    d["P"] = d["palm_farmer_hh_ifls4"].astype(int)
    d["ifls5"] = d["ifls5"].astype(int)
    for heat in HEATS:
        for label, outcome in OUTCOMES.items():
            model = pf.feols(
                f"{outcome} ~ {heat} + P:ifls5:{heat} + P:{heat} + ifls5:{heat} + P:ifls5 + {CONTROLS}"
                " | month^year + gadm_fullcode + pidlink", data=d, vcov=CLUSTER)
            out.add_row(f"{heat}|{label}", model.tidy().loc[f"P:ifls5:{heat}"], model._N)
    out.add("respondents", n=d["pidlink"].nunique())
    out.add("palm_respondents", n=d.loc[d["P"] == 1, "pidlink"].nunique())
    out.save()


if __name__ == "__main__":
    main()
