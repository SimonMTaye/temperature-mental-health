"""Table R3.2c: palm and rubber households, without and with crop controls.

Reviewer 3, comments 2(b) and 2(c). The individual-fixed-effects specification for the
palm proxy and for households that report growing rubber, without and with controls for
reported crops x IFLS5 and crop price changes x IFLS5 (rice, maize, rubber, coffee).

Reported crops come from data/generated/31_referee_response_variables.parquet (built by
code/data/31_build_referee_response_variables.py from the raw IFLS4 farm-business module): the respondent's IFLS4
household grows a crop if it is one of the two main crops it reports. Crop prices are the
World Bank Pink Sheet monthly prices already used by the repository
(data/raw/CMO-Historical-Data-Monthly.xlsx).

Run from the repository root:
uv run python code/analysis/updates/tables/table_rr_af_palm_rubber_crop_controls.py
"""

import sys

import numpy as np
import pandas as pd
import pyfixest as pf

from _rr_common import (
    CLUSTER,
    CONTROLS,
    PINK_SHEET,
    SKIP_CODE,
    Results,
    load_with_extra,
    term,
)

HEAT = "tmean_7d"
PALM = "palm_farmer_hh_ifls4"
# crop: Pink Sheet column
CROPS = {
    "rice": "Rice, Thai 5%",
    "maize": "Maize",
    "rubber": "Rubber, RSS3",
    "coffee": "Coffee, Robusta",
}
CONTROL_COLUMNS = ["unknown_post"] + [
    f"{kind}_{crop}_post" for crop in CROPS for kind in ["crop", "price"]
]
# group: (indicator, indicator for households with an unknown crop report)
GROUPS = {"palm": (PALM, None), "rubber": ("crop_rubber", "unknown_rubber")}


def crop_prices() -> pd.DataFrame:
    """Monthly Pink Sheet prices of the four crops, one row per year and month."""
    if not PINK_SHEET.exists():
        print(f"SKIPPED: {PINK_SHEET} not found.")
        sys.exit(SKIP_CODE)
    sheet = pd.read_excel(PINK_SHEET, sheet_name="Monthly Prices", header=None)
    names = sheet.iloc[4].astype(str).str.strip().str.replace(r"\s+", " ", regex=True)
    body = sheet.iloc[6:]
    period = body[0].astype(str).str.extract(r"^(\d{4})M(\d{2})$")
    out = pd.DataFrame(
        {"year": pd.to_numeric(period[0]), "month": pd.to_numeric(period[1])}
    )
    for crop, column in CROPS.items():
        (position,) = np.flatnonzero(names == column)
        out[crop] = pd.to_numeric(body[position], errors="coerce")
    return out.dropna(subset=["year"])


def build_sample() -> pd.DataFrame:
    df = load_with_extra().dropna(subset=[PALM, HEAT])
    df = df.loc[df.groupby("pidlink")["wave"].transform("nunique") == 2].copy()
    # log price fall between the respondent's IFLS4 and IFLS5 interview months
    priced = df[["pidlink", "ifls5", "year", "month"]].merge(
        crop_prices(), on=["year", "month"], how="left"
    )
    df["unknown_post"] = df["grows_rice"].isna().astype(float) * df["ifls5"]
    for crop in CROPS:
        pair = priced.pivot(index="pidlink", columns="ifls5", values=crop)
        fall = df["pidlink"].map(np.log(pair[0] / pair[1]))
        df[f"crop_{crop}"] = df[f"grows_{crop}"].fillna(0)
        df[f"unknown_{crop}"] = df[f"grows_{crop}"].isna().astype(float)
        df[f"crop_{crop}_post"] = df[f"crop_{crop}"] * df["ifls5"]
        df[f"price_{crop}_post"] = df[f"crop_{crop}_post"] * fall
    assert df[CONTROL_COLUMNS].notna().all().all()
    return df


def main():
    d, out = build_sample(), Results("r3_2c", "table_rr_af_palm_rubber_crop_controls")
    for label, (group, unknown) in GROUPS.items():
        base = f"cesd_z ~ {HEAT} + {group}:ifls5:{HEAT} + {group}:{HEAT} + ifls5:{HEAT} + {group}:ifls5 + {CONTROLS}"
        if unknown:
            base += f" + {unknown}:{HEAT} + {unknown}:ifls5 + {unknown}:ifls5:{HEAT}"
        for spec, formula in [
            ("no_controls", base),
            ("crop_controls", base + " + " + " + ".join(CONTROL_COLUMNS)),
        ]:
            model = pf.feols(
                formula + " | month^year + gadm_fullcode + pidlink",
                data=d,
                vcov=CLUSTER,
            )
            out.add_row(
                f"{label}|{spec}", term(model, {group, "ifls5", HEAT}), model._N
            )
            kept = model._data
        out.add(
            f"{label}|exposed_respondents",
            n=kept.loc[(kept["ifls5"] == 0) & (kept[group] == 1), "pidlink"].nunique(),
        )
    out.save()


if __name__ == "__main__":
    main()
