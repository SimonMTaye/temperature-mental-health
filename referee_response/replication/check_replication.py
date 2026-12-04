"""Run every referee-response script and compare the numbers with expected_results.csv.

Run from the repository root:
    uv run python referee_response/replication/check_replication.py

What it does
1. Runs each script in SCRIPTS. Each writes results/<table>.csv.
2. Compares every estimate, standard error, p-value and count with
   expected_results.csv (the numbers behind the tables in the paper and the reply).

Exit code 0 means every number matched. Four scripts (R2.1, R3.1a, R3.1c, R3.2c) need
data/generated/31_referee_response_variables.parquet, which build_extra_variables.py
(first in SCRIPTS) builds from the raw IFLS files in data/raw/IFLS/extracted. If the raw
files are not there, these scripts are reported as SKIPPED and do not count as a failure.

To record new expected values after an intended change:
    uv run python referee_response/replication/check_replication.py --update
"""

import subprocess
import sys

import numpy as np
import pandas as pd

from _common import HERE, RESULTS, SKIP_CODE

SCRIPTS = [
    "build_extra_variables.py",
    "table_3_baseline.py",
    "a5_jobloss_sector.py",
    "a6_alternative_inference.py",
    "a9_seasonal_regional.py",
    "a13_interview_day_temperature.py",
    "r2_1_placebo_outcomes.py",
    "r2_4_equality_test.py",
    "r2_m1_winsorizing.py",
    "r3_1a_housing_assets.py",
    "r3_1b_panel_ageing.py",
    "r3_1c_non_movers.py",
    "r3_2a_agricultural_households.py",
    "r3_2c_palm_rubber.py",
    "r3_3b_placebo_cutoffs.py",
    "r3_3c_both_sides.py",
    "figure_r2_3_event_study.py",
]
EXPECTED = HERE / "expected_results.csv"
# Numbers must agree to the precision printed in the tables (three decimals): an absolute
# difference of at most 5e-4, or 0.01% for large statistics. pyfixest's iterative, parallel
# demeaning gives slightly different digits from run to run in the fourth decimal and beyond.
TOLERANCE = 5e-4
REL_TOLERANCE = 1e-4


def run_scripts():
    status = {}
    for script in SCRIPTS:
        done = subprocess.run([sys.executable, "-W", "ignore", script], cwd=HERE,
                              capture_output=True, text=True)
        if done.returncode == 0:
            status[script] = "ran"
        elif done.returncode == SKIP_CODE:
            status[script] = "SKIPPED (raw IFLS files or the extra-variables file missing)"
        else:
            status[script] = "ERROR"
            print(f"\n--- {script} failed ---\n{done.stdout[-1500:]}\n{done.stderr[-3000:]}")
        print(f"{script:45s} {status[script]}", flush=True)
    return status


def collect():
    return pd.concat([pd.read_csv(path) for path in sorted(RESULTS.glob("*.csv"))], ignore_index=True)


def compare(results, expected):
    merged = expected.merge(results, on=["table", "item"], how="outer", suffixes=("_expected", ""),
                            indicator=True)
    problems = []
    for _, row in merged.iterrows():
        key = f"{row['table']} | {row['item']}"
        if row["_merge"] == "left_only":
            problems.append(f"MISSING  {key}")
            continue
        if row["_merge"] == "right_only":
            problems.append(f"NEW      {key} (not in expected_results.csv)")
            continue
        for column in ["estimate", "se", "p", "n"]:
            want, got = row[f"{column}_expected"], row[column]
            if pd.isna(want) and pd.isna(got):
                continue
            if pd.isna(want) or pd.isna(got) or abs(want - got) > max(TOLERANCE, REL_TOLERANCE * abs(want)):
                problems.append(f"DIFFERS  {key} | {column}: expected {want:.6f}, got {got:.6f}")
    return problems


def main():
    status = run_scripts()
    results = collect()
    if "--update" in sys.argv:
        results.to_csv(EXPECTED, index=False)
        print(f"\nWrote {len(results)} expected values to {EXPECTED.name}.")
        return 0
    expected = pd.read_csv(EXPECTED)
    skipped_tables = set(expected["table"]) - set(results["table"])
    compared = expected.loc[~expected["table"].isin(skipped_tables)]
    problems = compare(results, compared)
    errors = [script for script, state in status.items() if state == "ERROR"]
    print(f"\nNumbers compared: {len(compared)} of {len(expected)}"
          + (f" (tables skipped: {', '.join(sorted(skipped_tables))})" if skipped_tables else ""))
    for line in problems:
        print(line)
    if problems or errors:
        print(f"\nFAIL: {len(problems)} numbers differ, {len(errors)} scripts with errors.")
        return 1
    print("\nPASS: every number matches expected_results.csv.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
