"""Figure A.1. Pooled IFLS person-wave counts by district, matched to GADM 3.6 by BPS code."""
from __future__ import annotations

import geopandas as gpd
import matplotlib.pyplot as plt
import pandas as pd
from data.config import GADM_PATH
from library.config import FIGURE_OUTPUT
from library.specs import ANALYSIS_INPUT
from matplotlib.patches import Patch

OUT = FIGURE_OUTPUT
OUT.mkdir(parents=True, exist_ok=True)


# Map three district codes to the parent districts represented in GADM 3.6.
NEW_KABUPATEN_PARENT = {
    1612: 1603,  # Penukal Abab Lematang Ilir (2013) <- Muara Enim
    3218: 3207,  # Pangandaran (2012) <- Ciamis
    7606: 7602,  # Mamuju Tengah (2013) <- Mamuju
}


def read_gadm_layer(layer: str) -> gpd.GeoDataFrame:
    """Read a GADM 3.6 layer in WGS84 with its BPS code as an integer."""
    g = gpd.read_file(GADM_PATH, layer=layer).to_crs(4326)
    code = layer[-1]
    g["bps_code"] = pd.to_numeric(g[f"CC_{code}"], errors="coerce")
    return g


def main() -> None:
    # Count each person once per wave in the district of interview.
    df = pd.read_parquet(
        ANALYSIS_INPUT, columns=["kabupaten_full_code", "province_code"]
    )
    kabupaten = df["kabupaten_full_code"].replace(NEW_KABUPATEN_PARENT)
    n_per_kab = kabupaten.value_counts()

    # Join the counts to GADM districts by BPS code.
    g1 = read_gadm_layer("gadm36_IDN_1")
    g2 = read_gadm_layer("gadm36_IDN_2")
    g2["n_ifls"] = g2["bps_code"].map(n_per_kab).fillna(0)
    unmatched = n_per_kab[~n_per_kab.index.isin(g2["bps_code"])]
    print(
        f"kabupaten in sample without a GADM CC_2 match: {len(unmatched)} "
        f"({unmatched.sum():,} observations)"
    )

    # The legend uses the same intervals as the map.
    bins = [0, 1, 50, 200, 500, 1000, 5000]
    bin_colors = ["#f0f0f0", "#dceaf6", "#a8c8e1", "#5a9bcc", "#2c7bb6", "#08519c"]
    bin_labels = ["0", "1--49", "50--199", "200--499", "500--999", "1000+"]
    g2["bin_idx"] = pd.cut(g2.n_ifls, bins=bins, labels=False, include_lowest=True, right=False)
    g2["color"] = g2["bin_idx"].apply(lambda i: bin_colors[int(i)] if pd.notna(i) else bin_colors[0])

    fig, ax = plt.subplots(1, 1, figsize=(13, 5.0), dpi=160)

    # District fills and province boundaries
    g2.plot(ax=ax, color=g2["color"], edgecolor="white", linewidth=0.15)

    g1.boundary.plot(ax=ax, edgecolor="#888", linewidth=0.4)

    # Display Sumatra through Sulawesi and East Nusa Tenggara.
    ax.set_xlim(94.5, 126.5)
    ax.set_ylim(-11.0, 6.5)
    ax.set_aspect("equal")

    # Place the legend to the right of the map.
    legend_elements = [
        Patch(facecolor=c, edgecolor="#777", linewidth=0.3, label=f"{lab} adults")
        for c, lab in zip(bin_colors, bin_labels)
    ]
    ax.legend(
        handles=legend_elements, loc="upper left", bbox_to_anchor=(1.005, 1.0),
        title="IFLS adults per\nkabupaten",
        fontsize=8.5, title_fontsize=9, frameon=True, framealpha=0.95,
        edgecolor="#cccccc", labelspacing=0.35, handlelength=1.4,
    )

    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)

    fig.tight_layout()
    fig.savefig(OUT / "appendix_coverage_map.pdf", bbox_inches="tight", dpi=180)
    plt.close(fig)
