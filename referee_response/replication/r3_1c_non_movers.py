"""Table R3.1c: individual-fixed-effects palm specification without movers.

Reviewer 3, comment 1 (migration). Table 3, column 2, on
(1) all respondents observed in both waves,
(2) respondents who report no move since baseline (IFLS5 migration module),
(3) respondents who are non-migrants on every available migration measure.

Needs extra_data/r3_1c_migration_flags.parquet (migration variables are not in the
repository's analysis file; see README.md).

Run from the repository root:
uv run python referee_response/replication/r3_1c_non_movers.py
"""

import pandas as pd
import pyfixest as pf

from _common import CLUSTER, CONTROLS, HEATS, Results, load, load_extra, term

SAMPLES = {"all": None, "no_reported_move": ("mg18e_migrant", 0), "strict_non_movers": ("nonmigrant_consistent", 1)}


def main():
    flags = load_extra("r3_1c_migration_flags.parquet")[["pidlink", "mg18e_migrant", "nonmigrant_consistent"]]
    df, out = load(), Results("r3_1c")
    df = df.dropna(subset=["palm_farmer_hh_ifls4"]).merge(flags, on="pidlink", how="left")
    df["G"] = df["palm_farmer_hh_ifls4"].astype(float)
    for heat in HEATS:
        for label, rule in SAMPLES.items():
            d = df if rule is None else df.loc[df[rule[0]] == rule[1]]
            model = pf.feols(
                f"cesd_z ~ {heat} + G:ifls5:{heat} + G:{heat} + ifls5:{heat} + G:ifls5 + {CONTROLS}"
                " | month^year + gadm_fullcode + pidlink", data=d, vcov=CLUSTER)
            out.add_row(f"{heat}|{label}", term(model, {"G", "ifls5", heat}), model._N)
    out.save()


if __name__ == "__main__":
    main()
