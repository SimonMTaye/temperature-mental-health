"""Table R3.1a: housing, utility and asset indicators, palm-proxy vs other farming households.

Reviewer 3, comment 1 (adaptation). For each indicator, the change from IFLS4 to IFLS5 in
palm-proxy households minus the change in other farming households. Sample: IFLS4 farming
households of the analysis file that continue as the same household in IFLS5 (not a
split-off) and are in the IFLS5 analysis file. Each row is a regression of the change on
an intercept and the palm proxy, with standard errors clustered by IFLS4 district.

The indicators and the link between the IFLS4 and IFLS5 household ids come from
data/generated/31_referee_response_variables.parquet (built by
code/data/31_build_referee_response_variables.py from the raw IFLS household files).

Writes output/tables/table_rr_ad_housing_assets.csv and .tex.

Run from the repository root:
uv run python code/analysis/updates/tables/table_rr_ad_housing_assets.py
"""

import numpy as np
import pandas as pd
from scipy import stats

from _rr_common import RESULTS, Results, load_with_extra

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


def write_tex(rows: list, n_palm: int, n_other: int) -> None:
    def stars(p):
        return "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.10 else ""

    def fmt(x, digits):
        return ("$-$" if round(x, digits) < 0 else "") + f"{abs(x):.{digits}f}"

    lines = [
        r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lccccccc@{}}",
        r"\toprule",
        r" & \multicolumn{3}{c}{Palm-proxy households} & \multicolumn{3}{c}{Other farming households} & Difference \\",
        r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
        r" & IFLS4 & IFLS5 & Change & IFLS4 & IFLS5 & Change & in changes \\",
        r" & (1) & (2) & (3) & (4) & (5) & (6) & (7) \\",
        r"\midrule",
    ]
    for panel, title in PANELS.items():
        lines += [
            rf"\multicolumn{{8}}{{l}}{{\textit{{{title}}}}} \\",
            r"\addlinespace[2pt]",
        ]
        for (row_panel, variable, label, scale), r in rows:
            if row_panel != panel:
                continue
            digits = 2 if variable == "rooms" else 1
            cells = [
                fmt(scale * r[k], digits)
                for k in [
                    "palm_4",
                    "palm_5",
                    "palm_change",
                    "other_4",
                    "other_5",
                    "other_change",
                ]
            ]
            label += r"$^{\dagger}$" if scale == 1 else ""
            lines.append(
                f"{label} & "
                + " & ".join(cells)
                + f" & {fmt(scale * r['diff'], digits)}{stars(r['p'])} \\\\"
            )
            lines.append(f" & & & & & & & ({scale * r['se']:.{digits}f}) \\\\")
        lines.append(r"\addlinespace[4pt]")
    lines += [
        r"\midrule",
        rf"Households & \multicolumn{{3}}{{c}}{{{n_palm:,}}} & \multicolumn{{3}}{{c}}{{{n_other:,}}} & \\",
        r"\bottomrule",
        r"\end{tabular*}",
    ]
    (RESULTS / "table_rr_ad_housing_assets.tex").write_text("\n".join(lines) + "\n")


def main():
    s, out, rows = build_sample(), Results("r3_1a", "table_rr_ad_housing_assets"), []
    for row in ROWS:
        _, variable, _, scale = row
        r = difference_in_changes(s, variable)
        rows.append((row, r))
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
    out.add("min_palm_households_in_a_row", n=min(r["n_palm"] for _, r in rows))
    out.add("min_other_households_in_a_row", n=min(r["n_other"] for _, r in rows))
    out.save()
    write_tex(rows, n_palm, n_other)


if __name__ == "__main__":
    main()
