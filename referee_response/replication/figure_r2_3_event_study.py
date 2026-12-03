"""Figure for R2.3 / R3.3(b): event-time plot of the differential heat slope.

Table 3, column 4, with the post indicator replaced by 15-day windows around the fuel
subsidy cut of 18 November 2014. The reference window is the 15 days before the cut.
Two versions of the same regression are drawn:
  figures/fuel_event_study_15day.pdf          first window -75 to -61 days is estimated
                                               but not plotted
  figures/fuel_event_study_15day_pooled.pdf   interviews 46 or more days before the cut
                                               are pooled into one window

Run from the repository root:
uv run python referee_response/replication/figure_r2_3_event_study.py
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyfixest as pf

from _common import CLUSTER, CONTROLS, HERE, Results, load, term

HEAT = "tmean_7d"
GROUP = "urban_vehicle_hh_ifls4"
CUT_DATE = pd.Timestamp("2014-11-18")
WINDOW_DAYS = 15
LAST_WINDOW = 10  # 150 days or more
REFERENCE = -1  # -15 to -1 days
# version: (first window, plot the first window, label of the first window)
VERSIONS = {"fuel_event_study_15day": (-5, False, None),
            "fuel_event_study_15day_pooled": (-4, True, "46+ days\nbefore")}


def name(window):
    return f"w_{'m' if window < 0 else 'p'}{abs(window)}"


def estimate(df, first_window):
    df = df.copy()
    days = (pd.to_datetime(df["interview_datetime"]).dt.normalize() - CUT_DATE).dt.days
    df["window"] = np.floor(days / WINDOW_DAYS).astype(int).clip(first_window, LAST_WINDOW)
    windows = sorted(df["window"].unique())
    for window in windows:
        df[name(window)] = (df["window"] == window).astype(int)
    window_terms = " + ".join(
        f"{name(w)} + {name(w)}:{HEAT} + V:{name(w)} + V:{name(w)}:{HEAT}"
        for w in windows if w != REFERENCE)
    model = pf.feols(
        f"cesd_z ~ {HEAT} + V + V:{HEAT} + {window_terms} + {CONTROLS} | month^year + gadm_fullcode",
        data=df, vcov=CLUSTER)
    tidy = model.tidy()
    rows = []
    for window in windows:
        row = {"window": window, "respondents": int((df["window"] == window).sum())}
        if window == REFERENCE:
            row.update(estimate=0.0, se=0.0, lower=0.0, upper=0.0, p=np.nan)
        else:
            c = term(model, {"V", name(window), HEAT})
            row.update(estimate=c["Estimate"], se=c["Std. Error"], lower=c["2.5%"],
                       upper=c["97.5%"], p=c["Pr(>|t|)"])
        rows.append(row)
    return pd.DataFrame(rows), int(model._N)


def draw(results, first_window, plot_first, first_label, path):
    shown = results if plot_first else results.loc[results["window"] > first_window]
    shown = shown.reset_index(drop=True)
    x = np.arange(len(shown))
    labels = [
        first_label if (plot_first and w == first_window) else "150+" if w == LAST_WINDOW
        else f"{w * WINDOW_DAYS}\nto {w * WINDOW_DAYS + WINDOW_DAYS - 1}".replace("-", "−")
        for w in shown["window"]]
    cut_x = int(np.where(shown["window"] == 0)[0][0]) - 0.5
    reference_x = int(np.where(shown["window"] == REFERENCE)[0][0])
    estimated = shown["window"] != REFERENCE
    fig, ax = plt.subplots(figsize=(9.2, 4.6))
    ax.axvspan(cut_x, len(shown) - 0.5, color="firebrick", alpha=0.05, lw=0)
    ax.axhline(0, color="0.5", lw=0.8)
    ax.axvline(cut_x, color="firebrick", ls="--", lw=1)
    ax.errorbar(x[estimated], shown.loc[estimated, "estimate"],
                yerr=[shown.loc[estimated, "estimate"] - shown.loc[estimated, "lower"],
                      shown.loc[estimated, "upper"] - shown.loc[estimated, "estimate"]],
                fmt="o", color="navy", capsize=3, ms=5, lw=1.2)
    ax.plot(reference_x, 0, "o", mfc="white", mec="navy", ms=6)
    ax.text(reference_x, -0.03, "reference", ha="center", fontsize=8, color="0.3")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_xlim(-0.5, len(shown) - 0.5)
    ax.set_ylim(-0.15, 0.40)
    ax.set_ylabel("Heat effect on CES-D (SD per °C):\nvehicle owners minus others,\n"
                  "relative to the 15 days before the cut", fontsize=9)
    ax.set_xlabel("Days from the fuel subsidy cut (15-day windows)", fontsize=9)
    ax.text((cut_x - 0.5) / 2, 0.375, "Before the cut", ha="center", fontsize=9, color="0.3")
    ax.text((cut_x + len(shown) - 0.5) / 2, 0.375, "After the fuel subsidy cut (18 Nov 2014)",
            ha="center", fontsize=9, color="firebrick")
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    for extension in ["png", "pdf"]:
        fig.savefig(f"{path}.{extension}", dpi=200)
    plt.close(fig)


def main():
    df, out = load(), Results("figure_r2_3")
    df = df.loc[df["wave"] == "IFLS5"].dropna(subset=["cesd_z", HEAT, GROUP, "interview_datetime"]).copy()
    df = df.loc[df.groupby("gadm_fullcode")["gadm_fullcode"].transform("size") > 1].copy()
    df["V"] = df[GROUP].astype(int)
    (HERE / "figures").mkdir(exist_ok=True)
    for version, (first_window, plot_first, first_label) in VERSIONS.items():
        results, n = estimate(df, first_window)
        for _, row in results.iterrows():
            if row["window"] != REFERENCE:
                out.add(f"{version}|window_{int(row['window'])}", row["estimate"], row["se"], row["p"],
                        row["respondents"])
        post = results.loc[results["window"] >= 0, "estimate"].mean()
        out.add(f"{version}|post_cut_average", estimate=post, n=n)
        draw(results, first_window, plot_first, first_label, HERE / "figures" / version)
    out.save()


if __name__ == "__main__":
    main()
