"""Table R3.3c: fuel specification on kecamatan interviewed before and after the cut.

Reviewer 3, comment 3(c). Table 3, columns 4 to 6, on all IFLS5 respondents ("full") and
on respondents in kecamatan with at least one IFLS5 interview before and one after
18 November 2014 ("both_sides").

Run from the repository root:
uv run python referee_response/replication/r3_3c_both_sides.py
"""

import pyfixest as pf

from _common import CLUSTER, CONTROLS, HEATS, Results, load, term

GROUPS = {"urban_vehicle": "urban_vehicle_hh_ifls4",
          "no_transfer": "urban_vehicle_transfer_nonrecipient_ifls4",
          "transfer": "urban_vehicle_transfer_recipient_ifls4"}


def main():
    df, out = load(), Results("r3_3c")
    w5 = df.loc[df["wave"] == "IFLS5"].copy()
    for column in ["post_subsidy", *GROUPS.values()]:
        w5[column] = w5[column].astype(float)
    share = w5.groupby("gadm_fullcode")["post_subsidy"].transform("mean")
    both = w5.loc[(share > 0) & (share < 1)].copy()
    out.add("kecamatan_both_sides", n=both["gadm_fullcode"].nunique())
    pre = w5["post_subsidy"] == 0
    out.add("share_of_pre_cut_respondents_in_both_sides",
            estimate=(both["post_subsidy"] == 0).sum() / pre.sum())
    for heat in HEATS:
        for label, group in GROUPS.items():
            for name, d in [("full", w5), ("both_sides", both)]:
                model = pf.feols(f"cesd_z ~ {group}*post_subsidy*{heat} + {CONTROLS} | month^year + gadm_fullcode",
                                 data=d, vcov=CLUSTER)
                out.add_row(f"{heat}|{label}|{name}", term(model, {group, "post_subsidy", heat}), model._N)
    out.save()


if __name__ == "__main__":
    main()
