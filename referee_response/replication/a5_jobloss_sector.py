"""Appendix Table A.5: job-loss interaction with sector indicators and sector x heat.

Reviewer 3, comment 4 (shown as Table R3.4 in the response).
Column 1 is Table 3, column 7. Column 2 adds an indicator for
each employment sector and its interaction with heat. The sector is the current job's
sector, or the sector of the lost job; respondents with no sector form their own
category. Agriculture (code 1) is the reference.

Run from the repository root:
uv run python referee_response/replication/a5_jobloss_sector.py
"""

import pyfixest as pf

from _common import CLUSTER, CONTROLS, HEATS, Results, load, term


def main():
    df, out = load(), Results("a5")
    df = df.dropna(subset=["job_loss_180d"]).copy()
    df["J"] = df["job_loss_180d"].astype(float)
    sector = df["current_job_sector"].combine_first(df["job_loss_sector"]).fillna(0).astype("int64")
    indicators = []
    for code in sorted(sector.unique()):
        if code == 1:
            continue
        df[f"sector_{code}"] = (sector == code).astype(float)
        indicators.append(f"sector_{code}")
    for heat in HEATS:
        sector_terms = " + ".join(f"{s} + {s}:{heat}" for s in indicators)
        for label, extra in [("baseline", ""), ("sector_x_heat", " + " + sector_terms)]:
            model = pf.feols(f"cesd_z ~ J*{heat}{extra} + {CONTROLS} | month^year + gadm_fullcode",
                             data=df, vcov=CLUSTER)
            out.add_row(f"{heat}|{label}", term(model, {"J", heat}), model._N)
    used = df.dropna(subset=["cesd_z", "tmean_7d"])
    out.add("respondents", n=used["pidlink"].nunique())
    out.add("respondents_with_job_loss", n=used.loc[used["J"] == 1, "pidlink"].nunique())
    out.save()


if __name__ == "__main__":
    main()
