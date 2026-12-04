"""Table 3 of the paper: the seven heat x stressor specifications.

Not a reply table. SPECS, sample() and formula() are shared by
table_rr_ah_interview_day_temperature.py and table_rr_x_alternative_inference.py.
"""


from _rr_common import CONTROLS

# (label, stressor group, post variable, IFLS5 only, individual fixed effects)
SPECS = [
    ("col1_palm", "palm_farmer_hh_ifls4", "ifls5", False, False),
    ("col2_palm_panel", "palm_farmer_hh_ifls4", "ifls5", False, True),
    ("col3_price_drop", "palm_price_gap_z", "ifls5", False, False),
    ("col4_urban_vehicle", "urban_vehicle_hh_ifls4", "post_subsidy", True, False),
    (
        "col5_no_transfer",
        "urban_vehicle_transfer_nonrecipient_ifls4",
        "post_subsidy",
        True,
        False,
    ),
    (
        "col6_transfer",
        "urban_vehicle_transfer_recipient_ifls4",
        "post_subsidy",
        True,
        False,
    ),
    ("col7_job_loss", "job_loss_180d", None, False, False),
]


def sample(df, heat, group, post, ifls5_only):
    d = df.loc[df["ifls5"] == 1] if ifls5_only else df
    d = d.dropna(
        subset=[heat, group] + ([post] if post and post != "ifls5" else [])
    ).copy()
    d["G"] = d[group].astype(float)
    if post:
        d["P"] = d[post].astype(float)
    return d


def formula(heat, post, panel):
    if panel:
        return (
            f"cesd_z ~ {heat} + G:P:{heat} + G:{heat} + P:{heat} + G:P + {CONTROLS}"
            " | month^year + gadm_fullcode + pidlink"
        )
    if post:
        return f"cesd_z ~ G*P*{heat} + {CONTROLS} | month^year + gadm_fullcode"
    return f"cesd_z ~ G*{heat} + {CONTROLS} | month^year + gadm_fullcode"
