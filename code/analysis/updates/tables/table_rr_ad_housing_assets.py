"""Table R3.1a: housing, utility and asset indicators, palm-proxy vs other farming households.

Reviewer 3, comment 1 (adaptation). For each indicator, the change from IFLS4 to IFLS5 in
palm-proxy households minus the change in other farming households. Sample: IFLS4 farming
households of the analysis file that continue as the same household in IFLS5 (not a
split-off) and are in the IFLS5 analysis file. Each row is a regression of the change on
an intercept and the palm proxy, with standard errors clustered by IFLS4 district.

The indicators and the link between the IFLS4 and IFLS5 household ids come from
data/generated/31_referee_response_variables.parquet (built by
code/data/31_build_referee_response_variables.py from the raw IFLS household files).

Run from the repository root:
uv run python code/analysis/updates/tables/table_rr_ad_housing_assets.py

Writes output/tables/table_rr_ad_housing_assets.tex (cell values in
output/stats/table_rr_ad/).
"""

import numpy as np
import pandas as pd
from library.config import TABLE_OUTPUT
from library.table_builder import make_row, stars
from library.table_stats import bottom_row, regression_cell, write_table_stats
from scipy import stats

from _rr_common import Results, load_with_extra

# (panel, variable, label, scale: 100 = share shown in percent, 1 = mean)
ROWS = [
    ("A", "adequate_ventilation", "Adequate ventilation", 100),
    ("A", "finished_floor", "Finished floor", 100),
    ("A", "masonry_walls", "Masonry walls", 100),
    ("A", "tile_concrete_roof", "Tile or concrete roof", 100),
    ("A", "kitchen_outside", "Kitchen outside the house", 100),
    ("A", "cook_sleep_same_room", "Cooking and sleeping in same room", 100),
    ("A", "rooms", "Number of rooms", 1),
    ("A", "floor_area", "Floor area (m$^2$)", 1),
    ("B", "electricity", "Electricity", 100),
    ("B", "improved_water", "Piped, pumped or bottled drinking water", 100),
    ("B", "own_toilet", "Own toilet", 100),
    ("B", "clean_stove", "Cooks with gas or electricity", 100),
    ("C", "own_house", "Owns the house", 100),
    ("C", "fridge_food_use", "Refrigerator", 100),
    ("C", "television", "Television", 100),
    ("C", "appliances", "Household appliances", 100),
    ("C", "vehicle", "Vehicle", 100),
    ("C", "savings", "Savings", 100),
    ("C", "jewellery", "Jewellery", 100),
]
PANELS = {"A": "Panel A. Dwelling", "B": "Panel B. Utilities", "C": "Panel C. Assets"}
WAVE_COLUMNS = ["palm_4", "palm_5", "palm_change", "other_4", "other_5", "other_change"]

TABLE_FILE = TABLE_OUTPUT / "table_rr_ad_housing_assets.tex"
TABLE_TEMPLATE = r"""
\begin{tabular}{@{}lccccccc}
\toprule
 & \multicolumn{3}{c}{Palm-proxy Households} & \multicolumn{3}{c}{Other Farming Households} & \shortstack{Difference\\in Changes} \\
\cmidrule(lr){2-4} \cmidrule(lr){5-7} \cmidrule(lr){8-8}
 & IFLS4 & IFLS5 & Change & IFLS4 & IFLS5 & Change & \\
 & (1) & (2) & (3) & (4) & (5) & (6) & (7) \\
{panels}
\midrule\addlinespace[2.5pt]
Households & \multicolumn{3}{c}{{palm_households}} & \multicolumn{3}{c}{{other_households}} & \\
\bottomrule
\end{tabular}
"""


def main() -> None:
    indicators, results = estimate()
    TABLE_FILE.write_text(build_table(indicators, results), encoding="utf-8")
    write_table_stats("rr_ad", table_stats(indicators, results))


def build_sample() -> pd.DataFrame:
    """Continuing IFLS4 farming households with their indicators in both waves."""
    df = load_with_extra()
    variables = [variable for _, variable, _, _ in ROWS]
    # one row per household and wave (the indicators are the same for all its respondents)
    ifls4 = df.loc[
        df["ifls5"] == 0,
        [
            "hhid",
            "palm_farmer_hh",
            "farmer_hh",
            "kabupaten_full_code",
            "continuing_hhid14",
        ]
        + variables,
    ].drop_duplicates()
    ifls5 = df.loc[df["ifls5"] == 1, ["hhid"] + variables].drop_duplicates()
    assert ifls4["hhid"].is_unique and ifls5["hhid"].is_unique
    ifls4 = ifls4.loc[(ifls4["farmer_hh"] == 1) & ifls4["continuing_hhid14"].notna()]
    ifls4 = ifls4.rename(columns={"palm_farmer_hh": "palm"})
    # keep households whose continuing IFLS5 household is in the analysis file
    s = ifls4.rename(columns={v: v + "_4" for v in variables}).merge(
        ifls5.rename(
            columns={"hhid": "continuing_hhid14", **{v: v + "_5" for v in variables}}
        ),
        on="continuing_hhid14",
        how="inner",
        validate="1:1",
    )
    cap = np.nanpercentile(
        pd.concat([s["floor_area_4"], s["floor_area_5"]]), 99
    )  # top-code floor area
    s["floor_area_4"], s["floor_area_5"] = (
        s["floor_area_4"].clip(upper=cap),
        s["floor_area_5"].clip(upper=cap),
    )
    s["palm"] = s["palm"].astype(float)
    return s


def difference_in_changes(d: pd.DataFrame, variable: str) -> dict:
    """OLS of the change on an intercept and the palm proxy; CRV1 by district, t(G-1)."""
    d = d.dropna(subset=[variable + "_4", variable + "_5"])
    y = (d[variable + "_5"] - d[variable + "_4"]).to_numpy(float)
    X = np.column_stack([np.ones(len(d)), d["palm"].to_numpy(float)])
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    residual = y - X @ beta
    cluster, labels = pd.factorize(d["kabupaten_full_code"])
    G, N = len(labels), len(d)
    scores = np.zeros((G, 2))
    np.add.at(scores, cluster, X * residual[:, None])
    bread = np.linalg.inv(X.T @ X)
    V = bread @ (scores.T @ scores) @ bread * (G / (G - 1)) * ((N - 1) / (N - 2))
    se = np.sqrt(V[1, 1])
    palm, other = d.loc[d["palm"] == 1], d.loc[d["palm"] == 0]
    return dict(
        palm_4=palm[variable + "_4"].mean(),
        palm_5=palm[variable + "_5"].mean(),
        palm_change=beta[0] + beta[1],
        other_4=other[variable + "_4"].mean(),
        other_5=other[variable + "_5"].mean(),
        other_change=beta[0],
        diff=beta[1],
        se=se,
        p=2 * stats.t.sf(abs(beta[1] / se), G - 1),
        n_palm=len(palm),
        n_other=len(other),
    )


def estimate() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per-indicator means and differences (one row per indicator), and the results."""
    s, out, indicators = build_sample(), Results("r3_1a"), {}
    for row in ROWS:
        _, variable, _, scale = row
        r = difference_in_changes(s, variable)
        indicators[variable] = r
        out.add(
            variable,
            scale * r["diff"],
            scale * r["se"],
            r["p"],
            r["n_palm"] + r["n_other"],
        )
    n_palm, n_other = int((s["palm"] == 1).sum()), int((s["palm"] == 0).sum())
    out.add("palm_households", n=n_palm)
    out.add("other_households", n=n_other)
    out.add(
        "min_palm_households_in_a_row", n=min(r["n_palm"] for r in indicators.values())
    )
    out.add(
        "min_other_households_in_a_row",
        n=min(r["n_other"] for r in indicators.values()),
    )
    return pd.DataFrame(indicators).T, out.frame()


def indicator_rows(
    indicators: pd.DataFrame, variable: str, label: str, scale: int
) -> list[str]:
    """Wave means and changes, then the difference in changes with its standard error."""
    r = indicators.loc[variable]
    digits = 2 if variable == "rooms" else 1
    label += r"$^{\dagger}$" if scale == 1 else ""
    cells = [f"{scale * r[column]:.{digits}f}" for column in WAVE_COLUMNS]
    difference = f"{scale * r['diff']:.{digits}f}{stars(r['p'])}"
    return [
        make_row(label, cells + [difference]),
        make_row("", [""] * len(WAVE_COLUMNS) + [f"({scale * r['se']:.{digits}f})"]),
    ]


def build_table(indicators: pd.DataFrame, results: pd.DataFrame) -> str:
    lines = []
    for panel, title in PANELS.items():
        lines += [
            r"\midrule\addlinespace[2.5pt]",
            rf"\multicolumn{{8}}{{l}}{{\text{{{title}}}}} \\",
            r"\midrule",
        ]
        for row_panel, variable, label, scale in ROWS:
            if row_panel == panel:
                lines += indicator_rows(indicators, variable, label, scale)
    return (
        TABLE_TEMPLATE.replace("{panels}", "\n".join(lines))
        .replace("{palm_households}", f"{int(results.loc['palm_households', 'n']):,}")
        .replace("{other_households}", f"{int(results.loc['other_households', 'n']):,}")
    )


def table_stats(indicators: pd.DataFrame, results: pd.DataFrame) -> list:
    rows = []
    for _, variable, _, scale in ROWS:
        r = indicators.loc[variable]
        rows.append(
            [{"mean": scale * r[column]} for column in WAVE_COLUMNS]
            + [regression_cell(scale * r["diff"], scale * r["se"], r["p"])]
        )
    households = [
        int(results.loc[item, "n"]) for item in ["palm_households", "other_households"]
    ]
    return rows + [bottom_row(households)]


if __name__ == "__main__":
    main()
