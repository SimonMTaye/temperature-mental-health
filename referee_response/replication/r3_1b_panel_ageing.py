"""Table R3.1b: palm interaction with age-group-specific changes in heat sensitivity.

Reviewer 3, comment 1 (panel ageing). Column 1 is Table 3, column 2. Column 2 lets the
heat slope change between waves separately for respondents aged 40-59 and 60 or older
at baseline (reference: under 40).

Run from the repository root:
uv run python referee_response/replication/r3_1b_panel_ageing.py
"""

import pyfixest as pf

from _common import CLUSTER, CONTROLS, HEATS, Results, drop_singletons, load

GROUP = "palm_farmer_hh_ifls4"
AGE_GROUPS = ["age_40_59", "age_60_plus"]


def main():
    df, out = load(), Results("r3_1b")
    df = df.dropna(subset=["cesd_z", "tmean_7d", GROUP]).copy()
    df = drop_singletons(df, ["pidlink", "gadm_fullcode", ["month", "year"]]).copy()
    df["P"] = df[GROUP].astype(int)
    baseline_age = df.loc[df["ifls5"] == 0].set_index("pidlink")["age"]
    df["age_ifls4"] = df["pidlink"].map(baseline_age)
    df["age_40_59"] = ((df["age_ifls4"] >= 40) & (df["age_ifls4"] < 60)).astype(int)
    df["age_60_plus"] = (df["age_ifls4"] >= 60).astype(int)
    for heat in HEATS:
        base = f"cesd_z ~ {heat} + P:ifls5:{heat} + P:{heat} + ifls5:{heat} + P:ifls5 + {CONTROLS}"
        age_terms = "".join(f" + {g}:{heat} + {g}:ifls5 + {g}:ifls5:{heat}" for g in AGE_GROUPS)
        for label, formula in [("baseline", base), ("age_groups", base + age_terms)]:
            model = pf.feols(formula + " | month^year + gadm_fullcode + pidlink", data=df, vcov=CLUSTER)
            tidy = model.tidy()
            out.add_row(f"{heat}|{label}|palm", tidy.loc[f"P:ifls5:{heat}"], model._N)
            if label == "age_groups":
                for g in AGE_GROUPS:
                    out.add_row(f"{heat}|{label}|{g}", tidy.loc[f"{g}:ifls5:{heat}"], model._N)
    out.add("respondents", n=df["pidlink"].nunique())
    out.add("palm_respondents", n=df.loc[df["P"] == 1, "pidlink"].nunique())
    out.save()


if __name__ == "__main__":
    main()
