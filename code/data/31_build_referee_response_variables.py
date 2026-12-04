"""Build the extra variables that four response tables need and the main data build does not produce.

Output: data/generated/31_referee_response_variables.parquet

Sampling rule: the output has exactly the rows of the main analysis file
(data/generated/30_analysis_table_input.parquet), one per respondent and wave, in the same
order. This script only attaches variables to those rows by respondent, household and
wave. It never adds, drops or selects rows, so every table that uses these variables has
the same sample as the main file (the script stops if the rows differ).

Variables, all from the raw IFLS files in data/raw/IFLS/extracted:
  R2.1   function9_count  number of nine daily activities done with difficulty or not at
                          all (b3b_kk3.dta, KK03 items A B C D E G I J L; missing unless
                          all nine are answered)
         cover_age        age on the Book 3B cover (b3b_cov.dta)
         grip_mean_kg     mean of four grip readings (IFLS4 bus1_3.dta, IFLS5 bus_us.dta)
  R3.1c  mg18e_migrant, nonmigrant_consistent
                          moved across villages since the 2007 interview (IFLS5 b3a_mg1.dta)
  R3.2c  grows_rice, grows_maize, grows_rubber, grows_coffee
                          the respondent's IFLS4 household reports the crop among its two
                          main crops (IFLS4 b2_ut1.dta); missing if the report is unknown
  R3.1a  19 housing, utility and asset indicators of the respondent's household in that
         wave (b2_kr.dta, bk_krk.dta, b2_hr1.dta), and
         continuing_hhid14  on IFLS4 rows, the id of the same household in IFLS5 if it
                            continues and is not a split-off (IFLS5 htrack.dta)

Runs as the last layer of the data pipeline (code/data/main.py), after
30_build_analysis_table_input. To run it on its own from the repository root:
uv run python code/data/31_build_referee_response_variables.py
"""

import numpy as np
import pandas as pd

from data._schemas import REFEREE_RESPONSE_VARIABLES_SCHEMA
from data._stata import read_stata_df
from data.config import GENERATED_DATA, RAW_IFLS_EXTRACTED
from library.log import log

INPUT = GENERATED_DATA / "30_analysis_table_input.parquet"
EXTRA = GENERATED_DATA / "31_referee_response_variables.parquet"

WAVES = {"IFLS4": ("hh07", "hhid07"), "IFLS5": ("hh14", "hhid14")}
FUNCTION_ITEMS = list("ABCDEGIJL")
# wave: (file, the four grip readings: left 1, right 1, left 2, right 2)
GRIP = {
    "IFLS4": ("bus1_3.dta", ["us20a", "us20b", "us21a", "us21b"]),
    "IFLS5": ("bus_us.dta", ["us20a", "us20b", "us20c", "us20d"]),
}
CROP_CODES = {
    "rice": 90,
    "maize": 6,
    "rubber": 15,
    "coffee": 12,
}  # codes in UT07A / UT07B
VALID_CROP_CODES = set(range(1, 24)) | {90, 95, 96}
ASSETS = {
    "E": "vehicle",
    "F": "appliances",
    "G": "savings",
    "J": "jewellery",
}  # HRTYPE codes


def read_raw(*parts: str, **kwargs) -> pd.DataFrame:
    """Read a raw IFLS Stata file, e.g. read_raw("IFLS5", "hh14", "b3a_mg1.dta")."""
    return read_stata_df(
        RAW_IFLS_EXTRACTED.joinpath(*parts), convert_categoricals=False, **kwargs
    )


def yes_no(codes: pd.Series, yes: list, valid: list) -> pd.Series:
    """1 if the code is in `yes`, 0 if it is another valid code, missing otherwise."""
    codes = pd.to_numeric(codes, errors="coerce")
    return pd.Series(
        np.where(codes.isin(yes), 1.0, np.where(codes.isin(valid), 0.0, np.nan)),
        index=codes.index,
    )


def physical_function(wave: str) -> pd.DataFrame:
    """By respondent: count of activities with difficulty, and Book 3B cover age."""
    folder, _ = WAVES[wave]
    items = read_raw(wave, folder, "b3b_kk3.dta")
    cover = read_raw(wave, folder, "b3b_cov.dta", columns=["pidlink", "age"])
    assert (
        not items.duplicated(["pidlink", "kk3type"]).any()
        and cover["pidlink"].is_unique
    )
    wide = items.loc[items["kk3type"].isin(FUNCTION_ITEMS)].pivot(
        index="pidlink", columns="kk3type", values="kk03"
    )
    wide = wide.reindex(columns=FUNCTION_ITEMS)
    valid = wide.isin([1, 3, 5]).all(axis=1)  # 1 easily, 3 with difficulty, 5 unable
    out = pd.DataFrame(
        {"function9_count": wide.isin([3, 5]).sum(axis=1).astype(float).where(valid)}
    ).reset_index()
    age = pd.to_numeric(cover["age"], errors="coerce")
    cover["cover_age"] = age.where(~age.isin([98, 99, 998, 999]))
    return out.merge(cover[["pidlink", "cover_age"]], on="pidlink", how="outer")


def grip_strength(wave: str) -> pd.DataFrame:
    """By respondent and household: mean of the four readings (kg).

    A record counts only if all four readings are flagged as measured. If a respondent has
    several complete records in the same household, they are used only if identical.
    """
    folder, household = WAVES[wave]
    name, readings = GRIP[wave]
    raw = read_raw(wave, folder, name).rename(columns={household: "hhid"})
    values, flags = raw[readings], raw[[r + "x" for r in readings]]
    complete = (
        (flags == 1).all(axis=1)
        & values.notna().all(axis=1)
        & (values >= 0).all(axis=1)
    )
    raw = raw.loc[complete, ["pidlink", "hhid"] + readings].drop_duplicates()
    raw = raw.loc[~raw.duplicated(["pidlink", "hhid"], keep=False)]
    return raw.assign(grip_mean_kg=raw[readings].mean(axis=1))[
        ["pidlink", "hhid", "grip_mean_kg"]
    ]


def migration() -> pd.DataFrame:
    """By respondent (IFLS5 migration module, panel respondents only)."""
    mg = read_raw(
        "IFLS5",
        "hh14",
        "b3a_mg1.dta",
        columns=["pidlink", "mg18a", "mg18e", "mg20b1", "mg20c"],
    )
    assert mg["pidlink"].is_unique
    scope = (mg["mg18a"] == 1) & (mg["mg20b1"] == 1)
    # moved since the 2007 interview: 1 yes, 0 no, missing if not asked or not answered
    migrant = mg["mg18e"].map({1: 1.0, 3: 0.0}).where(scope)
    count_valid = scope & mg["mg20c"].between(0, 97) & (mg["mg20c"] % 1 == 0)
    any_move = (mg["mg20c"] > 0).astype(float).where(count_valid)
    # non-migrant on both measures: 1 if no move on both, 0 otherwise, missing if either is missing
    both_known = migrant.notna() & any_move.notna()
    consistent = ((migrant == 0) & (any_move == 0)).astype(float).where(both_known)
    return pd.DataFrame(
        {
            "pidlink": mg["pidlink"],
            "mg18e_migrant": migrant,
            "nonmigrant_consistent": consistent,
        }
    )


def baseline_crops() -> pd.DataFrame:
    """By IFLS4 household: 1/0 for each crop among its two main crops, missing if unknown."""
    ut = read_raw("IFLS4", "hh07", "b2_ut1.dta")
    assert ut["hhid07"].is_unique
    farms, no_farm = ut["ut01"] == 1, ut["ut01"] == 3
    first = (ut["ut07ax"] == 1) & ut["ut07a"].isin(VALID_CROP_CODES)
    second = (ut["ut07bx"] == 1) & ut["ut07b"].isin(VALID_CROP_CODES)
    known = no_farm | (farms & first & second)
    out = pd.DataFrame({"hhid": ut["hhid07"]})
    for crop, code in CROP_CODES.items():
        grows = farms & (
            (first & (ut["ut07a"] == code)) | (second & (ut["ut07b"] == code))
        )
        out[f"grows_{crop}"] = np.where(grows, 1.0, np.where(known, 0.0, np.nan))
    return out


def housing(wave: str) -> pd.DataFrame:
    """By household: housing, utility and asset indicators."""
    folder, key = WAVES[wave]
    kr, krk = read_raw(wave, folder, "b2_kr.dta"), read_raw(wave, folder, "bk_krk.dta")
    hr = read_raw(wave, folder, "b2_hr1.dta", columns=[key, "hrtype", "hr01"])
    assert kr[key].is_unique and krk[key].is_unique
    a = pd.DataFrame(
        {
            "hhid": kr[key],
            "electricity": yes_no(kr["kr11"], [1], [1, 3]),
            "fridge_food_use": yes_no(kr["kr23"], [1], [1, 3, 6]),
            "television": yes_no(kr["kr24a"], [1], [1, 3]),
            "own_house": yes_no(kr["kr03"], [1], [1, 2, 5, 95]),
            "improved_water": yes_no(
                kr["kr13"], [1, 2, 10], [1, 2, 3, 4, 5, 6, 7, 8, 10, 95]
            ),
            "own_toilet": yes_no(
                kr["kr20"], [1, 2], [1, 2, 3, 4, 5, 6, 7, 9, 10, 11, 95]
            ),
            "clean_stove": yes_no(kr["kr24"], [1, 2], [1, 2, 3, 4, 5, 95]),
        }
    )
    rooms = pd.to_numeric(krk["krk06"], errors="coerce")
    area = krk["krk05a"]
    if not pd.api.types.is_numeric_dtype(area):  # stored as text in IFLS5
        area = (
            area.astype(str)
            .str.replace("_", "", regex=False)
            .str.replace(".", "", regex=False)
        )
    area = pd.to_numeric(area, errors="coerce")
    b = pd.DataFrame(
        {
            "hhid": krk[key],
            "adequate_ventilation": yes_no(krk["krk02e"], [1], [1, 3]),
            "finished_floor": yes_no(krk["krk08"], [1, 2, 3], [1, 2, 3, 4, 5, 6]),
            "masonry_walls": yes_no(krk["krk09"], [1], [1, 2, 3]),
            "tile_concrete_roof": yes_no(krk["krk10"], [1, 4], [1, 2, 3, 4, 5, 6, 95]),
            "kitchen_outside": yes_no(krk["krk02h"], [1], [1, 3]),
            "cook_sleep_same_room": yes_no(krk["krk02i"], [1], [1, 3]),
            "rooms": rooms.where(rooms < 98),
            "floor_area": area.where((area > 0) & (area < 9998)),
        }
    )
    out = a.merge(b, on="hhid", how="outer", validate="1:1")
    for code, name in ASSETS.items():
        asset = hr.loc[hr["hrtype"] == code]
        assert asset[key].is_unique
        out = out.merge(
            pd.DataFrame(
                {"hhid": asset[key], name: yes_no(asset["hr01"], [1], [1, 3])}
            ),
            on="hhid",
            how="left",
        )
    return out


def continuing_households() -> pd.DataFrame:
    """IFLS4 household id -> id of the same household in IFLS5 (split-off households excluded)."""
    track = read_raw(
        "IFLS5", "hh14", "htrack.dta", columns=["hhid07", "hhid14", "splitoff14"]
    )
    track = track.loc[
        (track["hhid07"] != "") & (track["hhid14"] != "") & (track["splitoff14"] == 0)
    ]
    assert track["hhid07"].is_unique and track["hhid14"].is_unique
    return track.rename(columns={"hhid07": "hhid", "hhid14": "continuing_hhid14"})[
        ["hhid", "continuing_hhid14"]
    ]


def attach(rows: pd.DataFrame, extra: pd.DataFrame, on: list) -> pd.DataFrame:
    """Left-merge variables onto the rows; the rows themselves never change."""
    extra = extra.astype({key: str for key in on})
    out = rows.merge(extra, on=on, how="left", validate="m:1")
    assert len(out) == len(rows)
    return out


def main():
    main_file = pd.read_parquet(INPUT, columns=["pidlink", "wave", "hhid"])
    rows = main_file.astype({"pidlink": str, "wave": str, "hhid": str})
    assert not rows.duplicated(["pidlink", "wave"]).any()
    parts = []
    for wave in WAVES:
        block = rows.loc[rows["wave"] == wave]
        block = attach(block, physical_function(wave), ["pidlink"])
        block = attach(block, grip_strength(wave), ["pidlink", "hhid"])
        block = attach(block, housing(wave), ["hhid"])
        if wave == "IFLS4":
            block = attach(block, continuing_households(), ["hhid"])
        parts.append(block)
    out = rows.merge(
        pd.concat(parts), on=["pidlink", "wave", "hhid"], how="left", validate="1:1"
    )
    out = attach(out, migration(), ["pidlink"])
    # crops of the respondent's IFLS4 household, on both of the respondent's rows
    crops = attach(
        rows.loc[rows["wave"] == "IFLS4", ["pidlink", "hhid"]],
        baseline_crops(),
        ["hhid"],
    )
    out = attach(out, crops.drop(columns="hhid"), ["pidlink"])
    # same rows, same order as the main file
    assert (
        out[["pidlink", "wave", "hhid"]]
        .reset_index(drop=True)
        .equals(rows.reset_index(drop=True))
    )
    out = REFEREE_RESPONSE_VARIABLES_SCHEMA.validate(out)
    out.to_parquet(EXTRA, index=False)
    log(
        f"wrote {len(out):,} rows to {EXTRA} (the rows of the main file; {out.shape[1] - 3} variables)"
    )
    log(
        out.drop(columns=["pidlink", "wave", "hhid", "continuing_hhid14"])
        .notna()
        .sum()
        .to_string(),
        "DEBUG",
    )


if __name__ == "__main__":
    main()
