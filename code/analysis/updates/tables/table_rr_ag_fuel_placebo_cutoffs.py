"""Table R3.3b: fuel specification at the actual cutoff and at placebo cutoff dates.

Reviewer 3, comment 3(a). Table 3, column 4, with the post indicator defined by
(A) the actual cutoff, 18 November 2014;
(B) placebo cutoffs inside the IFLS5 pre-cut period (interviews before 18 November 2014);
(C) placebo cutoffs in IFLS4 (2007-08), when there was no subsidy cut.

Run from the repository root:
uv run python code/analysis/updates/tables/table_rr_ag_fuel_placebo_cutoffs.py
"""

import pandas as pd
import pyfixest as pf

from _rr_common import CLUSTER, CONTROLS, CONTROL_LIST, HEATS, Results, load, term

GROUP = "urban_vehicle_hh_ifls4"
ACTUAL_CUT = pd.Timestamp("2014-11-18")
# panel: (wave, keep only interviews before the actual cut, cutoff dates)
PANELS = {
    "A_actual": ("IFLS5", False, ["2014-11-18"]),
    "B_ifls5_pre_period": (
        "IFLS5",
        True,
        ["2014-10-01", "2014-10-10", "2014-10-20", "2014-11-01"],
    ),
    "C_ifls4": (
        "IFLS4",
        False,
        ["2007-11-18", "2007-12-01", "2007-12-18", "2008-01-18", "2008-02-18"],
    ),
}


def sample(data, wave, pre_cut_only):
    df = data.loc[data["wave"] == wave].dropna(
        subset=[
            "cesd_z",
            *HEATS,
            GROUP,
            "interview_datetime",
            "month",
            "year",
            "gadm_fullcode",
            "kabupaten_full_code",
            *CONTROL_LIST,
        ]
    )
    df = df.loc[
        df.groupby("gadm_fullcode")["gadm_fullcode"].transform("size") > 1
    ].copy()
    df["date"] = pd.to_datetime(df["interview_datetime"]).dt.normalize()
    if pre_cut_only:
        df = df.loc[df["date"] < ACTUAL_CUT]
        df = df.loc[
            df.groupby("gadm_fullcode")["gadm_fullcode"].transform("size") > 1
        ].copy()
    df["V"] = df[GROUP].astype(int)
    return df


def main():
    data, out = load(), Results("r3_3b", "table_rr_ag_fuel_placebo_cutoffs")
    for panel, (wave, pre_cut_only, cutoffs) in PANELS.items():
        df = sample(data, wave, pre_cut_only)
        for cutoff in cutoffs:
            df["post"] = (df["date"] >= pd.Timestamp(cutoff)).astype(int)
            for heat in HEATS:
                model = pf.feols(
                    f"cesd_z ~ V*post*{heat} + {CONTROLS} | month^year + gadm_fullcode",
                    data=df,
                    vcov=CLUSTER,
                )
                out.add_row(
                    f"{panel}|{cutoff}|{heat}",
                    term(model, {"V", "post", heat}),
                    model._N,
                )
    out.save()


if __name__ == "__main__":
    main()
