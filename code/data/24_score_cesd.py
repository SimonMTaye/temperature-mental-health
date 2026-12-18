"""Score the ten CES-D items and standardize scores within wave.

The IFLS4 English household questionnaire (Book 3B, section KP, p. 12)
identifies E as hopeful and H as happy. Both waves reverse these two items.
The IFLS4 codebook lists a different order. Scoring follows the questionnaire.

IFLS4 uses a yes/no screen. A negative screen or an affirmative screen
without a valid frequency receives zero before reverse coding. IFLS5 asks
frequency directly. The total requires ten scored items. Table 1 uses a
cutoff of 10 and Table A.2 uses 8.
"""

import pandas as pd

from data.config import GENERATED_DATA, RAW_IFLS_EXTRACTED
from data._schemas import CESD_SCORES_SCHEMA
from data._stata import read_stata_df
from library.log import log

REVERSE_ITEMS = {"E", "H"}
CESD_ITEMS = set("ABCDEFGHIJ")
FACTOR_MAP = {
    "somatic": {"A", "B", "D", "G", "J"},
    "depraffect": {"C", "F", "I"},
    "posaffect": {"E", "H"},
}
COMPLETE_SCORE_COLUMNS = [
    "cesd_raw",
    "somatic",
    "depraffect",
    "posaffect",
    "somatic_z",
    "depraffect_z",
    "posaffect_z",
    "cesd_z",
]


def score_item_frame(df: pd.DataFrame, wave: str) -> pd.DataFrame:
    """Return long item scores with the IFLS4 screener and IFLS5 frequency rules."""
    if wave == "IFLS5":
        df = df[df.kp02.between(1, 4)].copy()
        df["score"] = df.kp02 - 1
    else:
        df = df[df.kp01.isin([1, 3])].copy()
        df["score"] = 0.0
        has_freq = df.kp01.eq(1) & df.kp02.between(1, 4)
        df.loc[has_freq, "score"] = df.loc[has_freq, "kp02"] - 1

    rev = df.kptype.isin(REVERSE_ITEMS)
    df.loc[rev, "score"] = 3 - df.loc[rev, "score"]
    guard_scored_items(df)
    return df[["pidlink", "kptype", "score"]]


def guard_scored_items(df: pd.DataFrame) -> None:
    """Fail before aggregation if item codes or scored values leave CES-D bounds."""
    bad_items = sorted(set(df.kptype.dropna()) - CESD_ITEMS)
    if bad_items:
        raise ValueError(f"unexpected CES-D item codes: {bad_items}")
    if not df.score.between(0, 3).all():
        bad = df.loc[~df.score.between(0, 3), ["pidlink", "kptype", "score"]].head()
        raise ValueError(f"CES-D item scores outside 0..3:\n{bad}")


def build_factor_scores(items: pd.DataFrame) -> pd.DataFrame:
    """Aggregate scored CES-D items to factor scores."""
    factors = []
    for factor_name, item_set in FACTOR_MAP.items():
        scores = (
            items[items.kptype.isin(item_set)]
            .groupby(["pidlink", "wave"])["score"]
            .sum()
            .rename(factor_name)
            .reset_index()
        )
        factors.append(scores)

    out = factors[0]
    for factor in factors[1:]:
        out = out.merge(factor, on=["pidlink", "wave"], how="outer", validate="1:1")
    return out


def add_factor_z_scores(df: pd.DataFrame) -> pd.DataFrame:
    """Add within-wave standardized factor scores."""
    out = df.copy()
    for factor_name in FACTOR_MAP:
        out[f"{factor_name}_z"] = out.groupby("wave")[factor_name].transform(
            lambda s: (s - s.mean()) / s.std()
        )
    out["cesd_z"] = out.groupby("wave")["cesd_raw"].transform(
        lambda s: (s - s.mean()) / s.std()
    )
    return out


def build_output(
    score_parts: list[pd.DataFrame], item_parts: list[pd.DataFrame]
) -> pd.DataFrame:
    """Build person-wave CES-D scores from wave-level score and item frames."""
    out = pd.concat(score_parts, ignore_index=True)
    factors = build_factor_scores(pd.concat(item_parts, ignore_index=True))
    out = out.merge(factors, on=["pidlink", "wave"], how="left", validate="1:1")
    out["depressed"] = (out.cesd_raw >= 10).astype(int)
    out = add_factor_z_scores(out)
    return out[list(CESD_SCORES_SCHEMA.columns)]


def complete_only(loose: pd.DataFrame) -> pd.DataFrame:
    """Return canonical CES-D rows with all 10 items and no missing scores."""
    complete = loose[loose.n_items.eq(10)].dropna(subset=COMPLETE_SCORE_COLUMNS).copy()
    complete["depressed"] = (complete.cesd_raw >= 10).astype(int)
    complete = complete.drop(columns=["somatic_z", "depraffect_z", "posaffect_z"])
    complete = add_factor_z_scores(complete)
    return complete[list(CESD_SCORES_SCHEMA.columns)]


def score_ifls5() -> tuple[pd.DataFrame, pd.DataFrame]:
    raw = read_stata_df(
        RAW_IFLS_EXTRACTED / "IFLS5/hh14/b3b_kp.dta", convert_categoricals=False
    )
    df = raw.copy()
    df = score_item_frame(df, "IFLS5")
    agg = (
        df.groupby("pidlink")
        .agg(n_items=("score", "size"), cesd_raw=("score", "sum"))
        .reset_index()
    )
    agg["wave"] = "IFLS5"
    agg["cesd10_count"] = float("nan")
    df["wave"] = "IFLS5"
    return agg, df


def score_ifls4() -> tuple[pd.DataFrame, pd.DataFrame]:
    raw = read_stata_df(
        RAW_IFLS_EXTRACTED / "IFLS4/hh07/b3b_kp.dta", convert_categoricals=False
    )
    df = raw.copy()
    yes = df[df.kp01.isin([1, 3])].copy()
    yes["yes"] = (yes.kp01 == 1).astype(int)
    yes.loc[yes.kptype.isin(REVERSE_ITEMS), "yes"] = (
        1 - yes.loc[yes.kptype.isin(REVERSE_ITEMS), "yes"]
    )

    scored = score_item_frame(df, "IFLS4")
    agg = (
        yes.groupby("pidlink")
        .agg(
            n_items=("yes", "size"),
        )
        .reset_index()
    )
    agg = agg.merge(
        yes.groupby("pidlink").agg(cesd10_count=("yes", "sum")).reset_index(),
        on="pidlink",
        how="left",
        validate="1:1",
    ).merge(
        scored.groupby("pidlink").agg(cesd_raw=("score", "sum")).reset_index(),
        on="pidlink",
        how="left",
        validate="1:1",
    )
    agg["wave"] = "IFLS4"
    scored["wave"] = "IFLS4"
    return agg, scored


def main() -> None:
    scored4, items4 = score_ifls4()
    scored5, items5 = score_ifls5()
    loose = build_output([scored4, scored5], [items4, items5])
    out = loose.pipe(complete_only).pipe(CESD_SCORES_SCHEMA.validate)
    out.to_parquet(GENERATED_DATA / "24_cesd_scores.parquet", index=False)
    log(f"wrote {len(out):,} rows to {GENERATED_DATA / '24_cesd_scores.parquet'}")
    log(
        out.groupby("wave")
        .agg(
            n=("pidlink", "size"),
            n_items_med=("n_items", "median"),
            cesd_raw_mean=("cesd_raw", "mean"),
            cesd_raw_p50=("cesd_raw", "median"),
            depressed_pct=("depressed", lambda x: 100 * x.mean()),
        )
        .round(2),
        "DEBUG",
    )


if __name__ == "__main__":
    main()
