"""Appendix Table A.13: heat x stressor interactions with interview-day temperature.

Reviewer 3, minor comment on the conceptual framework (shown as Table R3.M3 in the response). The seven columns of Table 3
with the interview-day mean temperature and the interview-day mean wet-bulb temperature
in place of the 7-day means.

Run from the repository root:
uv run python code/analysis/updates/tables/table_rr_ah_interview_day_temperature.py
"""

import pyfixest as pf

from _rr_common import CLUSTER, Results, load, term
from _rr_table_3_baseline import SPECS, formula, sample


def main():
    df, out = load(), Results("a13", "table_rr_ah_interview_day_temperature")
    for heat in ["tmean_c", "wetbulb_c"]:
        for label, group, post, ifls5_only, panel in SPECS:
            d = sample(df, heat, group, post, ifls5_only)
            model = pf.feols(formula(heat, post, panel), data=d, vcov=CLUSTER)
            parts = {"G", heat} | ({"P"} if post else set())
            out.add_row(f"{heat}|{label}", term(model, parts), model._N)
    out.save()


if __name__ == "__main__":
    main()
