"""Table R3.1c: individual-fixed-effects palm specification without movers.

Reviewer 3, comment 1 (migration). Table 3, column 2, on
(1) all respondents observed in both waves,
(2) respondents who report no move since baseline (IFLS5 migration module),
(3) respondents who are non-migrants on every available migration measure.

The two migration indicators come from data/generated/31_referee_response_variables.parquet
(built by code/data/31_build_referee_response_variables.py from the raw IFLS5
migration module):
  mg18e_migrant          moved across villages for more than 6 months since the 2007 interview
  nonmigrant_consistent  no such move on both migration questions (MG18E and MG20C)

Run from the repository root:
uv run python code/analysis/updates/tables/table_rr_ae_palm_non_movers.py
"""

import pyfixest as pf

from _rr_common import CLUSTER, CONTROLS, HEATS, Results, load_with_extra, term

SAMPLES = {
    "all": None,
    "no_reported_move": ("mg18e_migrant", 0),
    "strict_non_movers": ("nonmigrant_consistent", 1),
}


def main():
    df, out = load_with_extra(), Results("r3_1c", "table_rr_ae_palm_non_movers")
    df = df.dropna(subset=["palm_farmer_hh_ifls4"])
    df["G"] = df["palm_farmer_hh_ifls4"].astype(float)
    for heat in HEATS:
        for label, rule in SAMPLES.items():
            d = df if rule is None else df.loc[df[rule[0]] == rule[1]]
            model = pf.feols(
                f"cesd_z ~ {heat} + G:ifls5:{heat} + G:{heat} + ifls5:{heat} + G:ifls5 + {CONTROLS}"
                " | month^year + gadm_fullcode + pidlink",
                data=d,
                vcov=CLUSTER,
            )
            out.add_row(f"{heat}|{label}", term(model, {"G", "ifls5", heat}), model._N)
    out.save()


if __name__ == "__main__":
    main()
