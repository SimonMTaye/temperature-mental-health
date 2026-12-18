"""
Build the IFLS4 and IFLS5 panel used to match interviews to local weather.

Output: data/generated/01_individuals.parquet
"""

import pandas as pd
import numpy as np
from pathlib import Path
from decimal import Decimal, InvalidOperation

from data.config import GENERATED_DATA, RAW_IFLS_EXTRACTED
from data._stata import read_stata_df
from data._schemas import INDIVIDUALS_SCHEMA
from library.log import log

# Map wave-specific variables to common geographic identifiers.
IFLS4 = {
    "wave": "IFLS4",
    "file": Path(RAW_IFLS_EXTRACTED) / "IFLS4" / "hh07" / "bk_sc.dta",
    "geo_columns": {
        "hhid": "hhid07",
        "province_code": "sc010707",
        "kabupaten_code": "sc020707",
        "kecamatan_code": "sc030707",
    },
    "geo_columns_00": {
        "province_code_00": "sc010700",
        "kabupaten_code_00": "sc020700",
        "kecamatan_code_00": "sc030700",
    },
}

IFLS5 = {
    "wave": "IFLS5",
    "file": Path(RAW_IFLS_EXTRACTED) / "IFLS5" / "hh14" / "bk_sc1.dta",
    "geo_columns": {
        "hhid": "hhid14",
        "province_code": "sc01_14_14",
        "kabupaten_code": "sc02_14_14",
        "kecamatan_code": "sc03_14_14",
    },
}


def clean_gadm_code(value: object) -> str:
    """Return canonical integer-code strings, preserving comma-separated mappings."""
    if pd.isna(value):
        raise ValueError("gadm_fullcode cannot be missing")

    def clean_part(part: str) -> str:
        part = part.strip()
        try:
            numeric = Decimal(part)
        except InvalidOperation:
            raise ValueError(f"invalid GADM code component: {part}") from None
        if numeric != numeric.to_integral_value():
            raise ValueError(f"non-integer GADM code component: {part}")
        return str(int(numeric))

    return ",".join(clean_part(part) for part in str(value).split(","))


def parse_geo_codes_ifls5() -> pd.DataFrame:
    """
    Extract household geography from a wave's screening file.
    Rename and standardize
    """
    cfg = IFLS5
    screening_dataset = read_stata_df(
        cfg["file"],
        convert_categoricals=False,
    )
    # Reverse the dict so mapping works
    rename_dict = {v: k for k, v in cfg["geo_columns"].items()}
    screening_dataset = screening_dataset.rename(columns=rename_dict)
    screening_dataset = screening_dataset[cfg["geo_columns"].keys()].copy()

    # Standardize household location codes before merging them onto individual records.
    screening_dataset["province_code"] = screening_dataset.province_code.astype(int)
    screening_dataset["kabupaten_code"] = screening_dataset.kabupaten_code.astype(int)
    screening_dataset["kecamatan_code"] = screening_dataset.kecamatan_code.astype(int)
    # Generate combined code for easy matching with GADM boundary data.
    # The code is province (2 digits) + kabupaten (2 digits) + kecamatan (3 digits)
    screening_dataset["gadm_fullcode"] = (
        screening_dataset.province_code.astype(str).str.zfill(2)
        + screening_dataset.kabupaten_code.astype(str).str.zfill(2)
        + screening_dataset.kecamatan_code.astype(str).str.zfill(3)
    ).map(clean_gadm_code)
    screening_dataset["wave"] = "IFLS5"
    # Only wave 4 needs conversion to the 2014 boundaries.
    screening_dataset["kecamatan_code_map"] = "not_applicable"
    return screening_dataset[
        [
            "hhid",
            "province_code",
            "kabupaten_code",
            "gadm_fullcode",
            "kecamatan_code",
            "wave",
            "kecamatan_code_map",
        ]
    ]


def generate_mapping_data(original_col: str) -> pd.DataFrame:
    mapping = read_stata_df(
        Path(RAW_IFLS_EXTRACTED)
        / "IFLS5"
        / "IFLS5_all_doc"
        / "IFLS5_BPS_2014_codes"
        / "kec_9899000714.dta"
    )
    # Do the same for 2000 codes
    mapping = mapping[[original_col, "kecid14"]].copy()
    mapping = mapping.dropna(subset=[original_col, "kecid14"])
    mapping = mapping.drop_duplicates(subset=[original_col, "kecid14"])
    mapping[original_col] = mapping[original_col].astype(int)
    mapping["kecid14"] = mapping.kecid14.astype(int)
    mapping = (
        mapping.groupby(original_col)
        .agg(
            gadm_fullcode_2014=("kecid14", lambda x: ",".join(x.astype(str))),
        )
        .reset_index()
    )
    return mapping


def unique_bps_mapping() -> pd.DataFrame:
    """
    Using the BPS mapping file, returns a list of 2007 kecamatan codes that map uniquely to a 2014 kecamatan code
    """
    mapping = read_stata_df(
        Path(RAW_IFLS_EXTRACTED)
        / "IFLS5"
        / "IFLS5_all_doc"
        / "IFLS5_BPS_2014_codes"
        / "kec_9899000714.dta"
    )
    mapping = mapping[["kecid07", "kecid14"]].copy()
    # Count the number of times kecid07 appears; do the same for kecid14
    mapping["count_07"] = mapping.groupby("kecid07")["kecid07"].transform("count")
    mapping["count_14"] = mapping.groupby("kecid14")["kecid14"].transform("count")
    # Filter to only rows where both counts are 1, meaning it's a unique mapping
    mapping = mapping[(mapping["count_07"] == 1) & (mapping["count_14"] == 1)]
    mapping = mapping[["kecid07", "kecid14"]].copy()
    mapping["kecid07"] = mapping.kecid07.astype(int)
    mapping["kecid14"] = mapping.kecid14.astype(int)
    return mapping


def community_kecamatan_mapping() -> pd.DataFrame:
    """
    Return a 2014 BPS code for each 2007 community whose non-movers agree.
    """
    htrack_data = read_stata_df(
        Path(RAW_IFLS_EXTRACTED) / "IFLS5" / "hh14" / "htrack.dta",
        convert_categoricals=False,
    )
    htrack_data = htrack_data[
        ["commid07", "mover14", "sc01_14_14", "sc02_14_14", "sc03_14_14"]
    ].copy()
    htrack_data = htrack_data.dropna(
        subset=["commid07", "mover14", "sc01_14_14", "sc02_14_14", "sc03_14_14"]
    ).copy()
    # Generate BPS code from province, kabupaten and kecamatan codes
    htrack_data["kecid14"] = (
        htrack_data.sc01_14_14.astype(int).astype(str).str.zfill(2)
        + htrack_data.sc02_14_14.astype(int).astype(str).str.zfill(2)
        + htrack_data.sc03_14_14.astype(int).astype(str).str.zfill(3)
    ).astype(int)
    htrack_data = htrack_data[["commid07", "mover14", "kecid14"]].copy()
    htrack_data = (
        htrack_data.query("mover14 == 0")  # Keep only non-movers for consistent mapping
        .dropna(subset=["kecid14", "commid07"])
        .groupby("commid07")
        .agg(
            # Store the first value
            kecid14=("kecid14", "first"),
            # Count the number of unique kecid14 codes each community maps to
            unique_codes=("kecid14", "nunique"),
        )
        .reset_index()
        .query(
            "unique_codes == 1"
        )  # Keep only communities that map to a unique kecid14 code
        .drop(columns=["unique_codes"])
    )
    return htrack_data[["commid07", "kecid14"]].copy()


def parse_geo_codes_ifls4() -> pd.DataFrame:
    """
    Extract household geography from a wave's screening file.
    Rename and standardize

    Does additional work to convert IFLS4 2007 BPS codes to 2014 BPS codes compatible with GADM boundaries

    """
    cfg = IFLS4
    screening_dataset = read_stata_df(
        cfg["file"],
        convert_categoricals=False,
    )
    # Reverse the dict so mapping works
    rename_dict = {v: k for k, v in cfg["geo_columns"].items()}
    screening_dataset = screening_dataset.rename(columns=rename_dict)
    # Rename 2000 codes as well since mapping dict doesn't have all the 2007 codes
    rename_dict_00 = {v: k for k, v in cfg["geo_columns_00"].items()}
    screening_dataset = screening_dataset.rename(columns=rename_dict_00)
    screening_dataset = screening_dataset[
        list(rename_dict.values()) + list(rename_dict_00.values())
    ].copy()

    # Standardize household location codes before merging them onto individual records.
    screening_dataset["province_code"] = screening_dataset.province_code.astype(int)
    screening_dataset["kabupaten_code"] = screening_dataset.kabupaten_code.astype(int)
    screening_dataset["kecamatan_code"] = screening_dataset.kecamatan_code.astype(int)
    # Generate combined code for easy matching with GADM boundary data.
    # The code is province (2 digits) + kabupaten (2 digits) + kecamatan (3 digits)
    screening_dataset["gadm_fullcode_07"] = (
        screening_dataset.province_code.astype(str).str.zfill(2)
        + screening_dataset.kabupaten_code.astype(str).str.zfill(2)
        + screening_dataset.kecamatan_code.astype(str).str.zfill(3)
    ).astype(int)

    screening_dataset = screening_dataset.merge(
        unique_bps_mapping(),
        left_on=["gadm_fullcode_07"],
        right_on=["kecid07"],
        how="left",
        validate="many_to_one",
        indicator="bps_mapping",
    )

    screening_dataset["bps_mapping"] = screening_dataset.bps_mapping.map(
        {"both": "unique", "left_only": "no_2014_match", "right_only": "no_2007_match"}
    )
    # For the good matches, no further work is needed
    good_matches = screening_dataset[screening_dataset.bps_mapping == "unique"]
    good_matches["gadm_fullcode"] = good_matches.kecid14

    bad_matches = screening_dataset[screening_dataset.bps_mapping != "unique"]
    bad_matches = bad_matches.drop(columns=["kecid07", "kecid14"])
    log(
        f"{len(good_matches)} rows with unique BPS mapping, {len(bad_matches)} rows with non-unique or missing BPS mapping",
        "INFO",
    )

    # Try community codes for households without a unique crosswalk match.
    household_mapping = read_stata_df(
        Path(RAW_IFLS_EXTRACTED) / "IFLS5" / "hh14" / "htrack.dta",
        convert_categoricals=False,
    )
    community_id = (
        household_mapping[["commid07", "hhid07"]]
        .drop_duplicates(subset=["hhid07"])
        .copy()
    )
    unique_community_mapping = community_kecamatan_mapping()
    # Find all households that have a unique 2014 BPS code based on their communities
    community_based_geo_code = community_id.merge(
        unique_community_mapping,
        on="commid07",
        how="left",
        validate="many_to_one",
        indicator="community_mapping",
    ).query("community_mapping == 'both'")

    # Attach the community-based code using the 2007 household ID.
    bad_matches = bad_matches.merge(
        community_based_geo_code[["hhid07", "kecid14"]],
        left_on="hhid",
        right_on="hhid07",
        how="left",
        validate="1:1",
        indicator="community_based_mapping",
    )
    community_matches = bad_matches[
        bad_matches.community_based_mapping == "both"
    ].copy()
    community_matches["gadm_fullcode"] = community_matches.kecid14
    community_matches["bps_mapping"] = "community_based"
    bad_matches = (
        bad_matches[bad_matches.community_based_mapping == "left_only"]
        .copy()
        .drop(columns=["hhid07", "kecid14"])
    )

    log(
        f"{len(community_matches)} records matched by community, {len(bad_matches)} remain unmatched",
        "INFO",
    )
    good_matches = pd.concat([good_matches, community_matches], ignore_index=True)

    # Standardize the column names for geo codes (exclude hhid to keep hhid14 intact)
    # We use IFLS5 geo codes since we are using IFLS5 household tracking
    geo_rename = {
        v: k
        for k, v in IFLS5["geo_columns"].items()
        if k != "hhid"
    }
    household_mapping = household_mapping.rename(columns=geo_rename)
    household_mapping = household_mapping.dropna(
        subset=["province_code", "kabupaten_code", "kecamatan_code"]
    ).copy()
    household_mapping["kecid14"] = (
        household_mapping.province_code.astype(int).astype(str).str.zfill(2)
        + household_mapping.kabupaten_code.astype(int).astype(str).str.zfill(2)
        + household_mapping.kecamatan_code.astype(int).astype(str).str.zfill(3)
    ).astype(int)
    household_mapping = household_mapping[
        ["hhid07", "hhid14", "kecid14", "mover14"]
    ].copy()
    # Keep only those who haven't moved or moved within a kecamatan
    household_mapping = household_mapping[household_mapping.mover14 <= 2].copy()
    # Keep only households that existed in 2007 IFLS4
    household_mapping = household_mapping[household_mapping.hhid07.notna()].copy()
    # Drop duplicate hhid07 (household splits) to ensure 1:1 merge
    # Retain the first eligible record in the tracking file for each split household.
    household_mapping = household_mapping.drop_duplicates(
        subset=["hhid07"], keep="first"
    )

    bad_matches = bad_matches.merge(
        household_mapping,
        left_on="hhid",
        right_on="hhid07",
        how="left",
        validate="1:1",
        indicator="household_mapping",
    )
    # Retain households present in the IFLS4 sample.
    bad_matches = bad_matches[bad_matches.household_mapping != "right_only"].copy()
    bad_matches["household_mapping"] = bad_matches.household_mapping.map(
        {
            "both": "mapped",
            "left_only": "no_ifls5_match",
        }
    )
    old_household_matches = bad_matches[
        bad_matches.household_mapping == "mapped"
    ].copy()
    old_household_matches["gadm_fullcode"] = old_household_matches.kecid14
    old_household_matches["bps_mapping"] = "unique"
    good_matches = pd.concat([good_matches, old_household_matches], ignore_index=True)

    bad_matches = bad_matches[bad_matches.household_mapping == "no_ifls5_match"].copy()
    log(
        f"{len(old_household_matches)} records matched by household tracking, {len(bad_matches)} remain unmatched",
        "INFO",
    )

    # For each 2007 code use the modal 2014 code among matched records.
    # In a tie, use the first mode returned by pandas.
    good_match_mapping = (
        good_matches.groupby("gadm_fullcode_07")["gadm_fullcode"]
        .agg(lambda x: x.mode().iloc[0])
        .reset_index()
        .assign(vote_kecid14=lambda df: df.gadm_fullcode)
        .filter(items=["gadm_fullcode_07", "vote_kecid14"])
        .copy()
    )
    assert good_match_mapping.vote_kecid14.is_unique, (
        "vote_kecid14 should be unique in good match mapping"
    )
    assert good_match_mapping.vote_kecid14.isna().sum() == 0, (
        "gadm_fullcode should not have nulls in good match mapping"
    )

    bad_matches = bad_matches.merge(
        good_match_mapping,
        on="gadm_fullcode_07",
        how="left",
        validate="m:1",
        indicator="good_match_mapping",
    )
    bad_matches["good_match_mapping"] = bad_matches.good_match_mapping.map(
        {
            "both": "good_match_found",
            "left_only": "no_good_match",
            "right_only": "no_2007_match",
        }
    )
    bad_matches = bad_matches[bad_matches.good_match_mapping != "no_2007_match"].copy()

    success_count = (bad_matches.good_match_mapping == "good_match_found").sum()
    failure_count = (bad_matches.good_match_mapping == "no_good_match").sum()
    log(
        f"{success_count} unresolved records matched by modal code, {failure_count} remain unmatched",
    )
    vote_matches = bad_matches[
        bad_matches.good_match_mapping == "good_match_found"
    ].copy()
    vote_matches["gadm_fullcode"] = vote_matches.vote_kecid14
    vote_matches["bps_mapping"] = "voting_based"
    good_matches = pd.concat([good_matches, vote_matches], ignore_index=True)

    bad_matches = bad_matches[bad_matches.good_match_mapping == "no_good_match"].copy()

    log(
        f"{len(bad_matches)} records still lack a unique mapping. Use the first listed kecamatan code.",
        "INFO",
    )

    bad_matches["gadm_fullcode_00"] = (
        bad_matches.province_code_00.astype(int).astype(str).str.zfill(2)
        + bad_matches.kabupaten_code_00.astype(int).astype(str).str.zfill(2)
        + bad_matches.kecamatan_code_00.astype(int).astype(str).str.zfill(3)
    ).astype(int)

    mapping_00 = generate_mapping_data(original_col="kecid00")
    mapping_07 = generate_mapping_data(original_col="kecid07")

    bad_matches["wave"] = "IFLS4"

    bad_matches = bad_matches.merge(
        mapping_07,
        left_on=["gadm_fullcode_07"],
        right_on=["kecid07"],
        how="left",
        validate="many_to_one",
    )
    # A crosswalk entry can list several 2014 subdistricts, separated by commas.
    bad_matches["gadm_fullcode_07_2014"] = bad_matches.gadm_fullcode_2014
    bad_matches.drop(columns=["kecid07", "gadm_fullcode_2014"], inplace=True)

    bad_matches = bad_matches.merge(
        mapping_00,
        left_on=["gadm_fullcode_00"],
        right_on=["kecid00"],
        how="left",
        validate="many_to_one",
    )
    bad_matches["gadm_fullcode"] = bad_matches.gadm_fullcode_07_2014.fillna(
        bad_matches.gadm_fullcode_2014
    )
    # Take the first code in crosswalk order and flag this fallback as select_first.
    bad_matches["gadm_fullcode"] = bad_matches.gadm_fullcode.apply(
        lambda x: int(x.split(",")[0]) if isinstance(x, str) else x
    )
    bad_matches["bps_mapping"] = "select_first"


    screening_dataset = pd.concat([good_matches, bad_matches], ignore_index=True)
    screening_dataset["kecamatan_code_map"] = screening_dataset.bps_mapping

    screening_dataset = screening_dataset[
        [
            "gadm_fullcode",
            "wave",
            "hhid",
            "province_code",
            "kabupaten_code",
            "kecamatan_code",
            "kecamatan_code_map",
        ]
    ].copy()
    screening_dataset["wave"] = "IFLS4"
    screening_dataset["gadm_fullcode"] = screening_dataset.gadm_fullcode.map(
        clean_gadm_code
    )
    return screening_dataset


DATE_COLUMNS = [
    "pidlink",
    "hhid",
    "wave",
    "interview_datetime",
    "day",
    "month",
    "year",
    "hour_start",
    "hour_end",
]


def parse_ifls4_survey_info() -> pd.DataFrame:
    path = Path(RAW_IFLS_EXTRACTED) / "IFLS4" / "hh07" / "b3b_cov.dta"
    survey_info = read_stata_df(path, convert_categoricals=False)
    mapping = {
        "year": "ivwyr",
        "month": "ivwmth",
        "day": "ivwday",
        "hour_start": "beghr",
        "hour_end": "endhr",
    }
    # IFLS4 uses the interview date and time of the final reported visit.
    for col, prefix in mapping.items():
        survey_info[col] = np.select(
            [
                survey_info.numvis == 1,
                survey_info.numvis == 2,
                survey_info.numvis == 3,
            ],
            [
                survey_info[f"{prefix}1"],
                survey_info[f"{prefix}2"],
                survey_info[f"{prefix}3"],
            ],
        )
    # The raw data just has '8' or '7' for the year
    survey_info["year"] = survey_info.year + 2000

    survey_info["hhid"] = survey_info["hhid07"]
    survey_info["wave"] = "IFLS4"
    # The IFLS4 cover file has one February 30 in 2008. The analysis assigns
    # February 28 to that entry. Identify it by its date to keep IDs out of code.
    invalid_date = survey_info.year.eq(2008) & survey_info.month.eq(2) & survey_info.day.eq(30)
    if invalid_date.sum() > 1:
        raise ValueError("Expected at most one IFLS4 February 30. Check the input release.")
    survey_info.loc[invalid_date, "day"] = 28

    survey_info["interview_datetime"] = pd.to_datetime(
        dict(
            year=survey_info.year,
            month=survey_info.month,
            day=survey_info.day,
            hour=survey_info.hour_end,
        ),
        errors="coerce",
    )
    missing_dates = survey_info.interview_datetime.isna().sum()
    if missing_dates:
        log(f"IFLS4 interviews with missing dates: {missing_dates}", "WARNING")
    return survey_info[DATE_COLUMNS]


def parse_ifls5_survey_info() -> pd.DataFrame:
    path = Path(RAW_IFLS_EXTRACTED) / "IFLS5" / "hh14" / "b3b_time.dta"
    survey_info = read_stata_df(path, convert_categoricals=False)
    survey_info["year"] = survey_info.ivwyr
    survey_info["month"] = survey_info.ivwmth
    survey_info["day"] = survey_info.ivwday
    survey_info["hour_start"] = survey_info.beghr
    survey_info["hour_end"] = survey_info.endhr

    survey_info["interview_datetime"] = pd.to_datetime(
        dict(
            year=survey_info.year,
            month=survey_info.month,
            day=survey_info.day,
            hour=survey_info.hour_end,
        ),
        errors="coerce",
    )
    missing_dates = survey_info.interview_datetime.isna().sum()
    if missing_dates:
        log(f"IFLS5 interviews with missing dates: {missing_dates}", "WARNING")

    survey_info["hhid"] = survey_info["hhid14"]
    survey_info["wave"] = "IFLS5"
    # Sort by pidlink and interview time, then drop duplicates to keep the earliest interview for each person
    survey_info = survey_info.dropna(subset=["interview_datetime"], how="all")
    survey_info = survey_info.sort_values(by=["pidlink", "interview_datetime"])
    survey_info = survey_info.drop_duplicates(subset=["pidlink"], keep="first")
    return survey_info[DATE_COLUMNS]


def community_hh_map() -> pd.DataFrame:
    """
    Map households to community IDs and stack the two waves.
    """
    htrack_data = read_stata_df(
        Path(RAW_IFLS_EXTRACTED) / "IFLS5" / "hh14" / "htrack.dta",
        convert_categoricals=False,
    )
    maps = []
    for wave, community_column, household_column in [
        ("IFLS4", "commid07", "hhid07"),
        ("IFLS5", "commid14", "hhid14"),
    ]:
        mapping = (
            htrack_data[[community_column, household_column]]
            .rename(
                columns={community_column: "community_id", household_column: "hhid"}
            )
            .dropna()
            .drop_duplicates()
        )
        assert mapping.groupby("hhid")["community_id"].nunique().max() == 1
        mapping["wave"] = wave
        maps.append(mapping)
    return pd.concat(maps, ignore_index=True)


def main() -> None:
    survey_datetime_ifls4 = parse_ifls4_survey_info()
    survey_datetime_ifls5 = parse_ifls5_survey_info()
    survey_both = pd.concat(
        [survey_datetime_ifls4, survey_datetime_ifls5], ignore_index=True
    )
    # Catch missing hours tagged as 99
    survey_both.loc[survey_both.hour_start == 99, "hour_start"] = 0
    survey_both.loc[survey_both.hour_end == 99, "hour_end"] = 0

    geo_ifls4 = parse_geo_codes_ifls4()
    geo_ifls5 = parse_geo_codes_ifls5()

    geo_both = pd.concat([geo_ifls4, geo_ifls5], ignore_index=True)
    geo_both = geo_both.drop_duplicates(subset=["hhid", "wave"], keep="first")
    geo_both = geo_both.assign(
        province_full_code=lambda df: df.gadm_fullcode.astype(int) // 10000,
        kabupaten_full_code=lambda df: df.gadm_fullcode.astype(int) // 1000,
        kecamatan_full_code=lambda df: df.gadm_fullcode.astype(int),
    )
    community_map = community_hh_map()

    out = survey_both.merge(
        geo_both, on=["hhid", "wave"], how="left", validate="many_to_one"
    ).merge(community_map, on=["hhid", "wave"], how="left", validate="many_to_one")

    # Validate against schema
    out = INDIVIDUALS_SCHEMA.validate(out)
    out.to_parquet(GENERATED_DATA / "01_individuals.parquet", index=False)
    log(
        f"wrote {len(out):,} individual-wave rows to {GENERATED_DATA / '01_individuals.parquet'}"
    )


if __name__ == "__main__":
    main()
