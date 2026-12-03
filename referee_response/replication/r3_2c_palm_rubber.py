"""Table R3.2c: palm and rubber households, without and with crop controls.

Reviewer 3, comments 2(b) and 2(c). The individual-fixed-effects specification for the
palm proxy and for households that report growing rubber, without and with controls for
reported crops x IFLS5 and crop price changes x IFLS5 (rice, maize, rubber, coffee).

Needs extra_data/r3_2c_reported_crops_sample.parquet and
extra_data/r3_2c_crop_controls_sample.parquet (reported crops are not in the
repository's analysis file; see README.md).

Run from the repository root:
uv run python referee_response/replication/r3_2c_palm_rubber.py
"""

import pyfixest as pf

from _common import CLUSTER, CONTROLS, Results, load_extra, term

HEAT = "tmean_7d"
CONTROL_COLUMNS = ["unknown_post"] + [f"{kind}_{crop}_post" for crop in ["rice", "maize", "rubber", "coffee"]
                                      for kind in ["crop", "price"]]
# group: (indicator, indicator for households with an unknown crop report)
GROUPS = {"palm": ("palm_farmer_hh_ifls4", None), "rubber": ("crop_rubber", "unknown_rubber")}


def main():
    controls = load_extra("r3_2c_crop_controls_sample.parquet")[["pidlink", "wave"] + CONTROL_COLUMNS]
    d = load_extra("r3_2c_reported_crops_sample.parquet").merge(
        controls, on=["pidlink", "wave"], how="left", validate="1:1")
    assert d[CONTROL_COLUMNS].notna().all().all()
    d["ifls5"] = d["ifls5"].astype(int)
    out = Results("r3_2c")
    for label, (group, unknown) in GROUPS.items():
        base = f"cesd_z ~ {HEAT} + {group}:ifls5:{HEAT} + {group}:{HEAT} + ifls5:{HEAT} + {group}:ifls5 + {CONTROLS}"
        if unknown:
            base += f" + {unknown}:{HEAT} + {unknown}:ifls5 + {unknown}:ifls5:{HEAT}"
        for spec, formula in [("no_controls", base), ("crop_controls", base + " + " + " + ".join(CONTROL_COLUMNS))]:
            model = pf.feols(formula + " | month^year + gadm_fullcode + pidlink", data=d, vcov=CLUSTER)
            out.add_row(f"{label}|{spec}", term(model, {group, "ifls5", HEAT}), model._N)
        out.add(f"{label}|exposed_respondents", n=d.loc[(d["ifls5"] == 0) & (d[group] == 1), "pidlink"].nunique())
    out.save()


if __name__ == "__main__":
    main()
