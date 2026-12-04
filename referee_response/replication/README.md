# Replication of the referee-response tables

This folder reproduces the tables that were added to the paper's appendix in the
revision and the tables and figure that appear only in the response to the referees.
Tables already in the paper before the revision are produced by the main code in
`code/`.

Naming: a table that is in the paper is named by its appendix number (`a5_…`, `a6_…`).
A table that appears only in the response is named by its response number (`r2_…`,
`r3_…`).

## One command

From the repository root:

    uv run python referee_response/replication/check_replication.py

It builds the extra-variables file (see Data), runs every script below except the
Figure 1 script, and compares 219 numbers
(estimates, standard errors, p-values and counts) with `expected_results.csv`, at the
precision printed in the tables (differences up to 0.0005 are accepted). It ends with
`PASS` or with a list of the numbers that differ.

The expected numbers were produced on 4 December 2026 with the repository's pinned
package versions (`uv.lock`: pyfixest 0.50.1, pandas 3.0.3, numpy 2.4.6). Repeated runs
differ slightly in the fourth decimal and beyond, because pyfixest's demeaning is
iterative and parallel. With newer pyfixest versions the printed numbers are the same
except for one p-value in Table R2.4 (0.723 instead of 0.724).

## Data

Every script reads only files inside the repository's `data/` folder. Nothing is read
from a personal or Dropbox folder.

1. All scripts read `data/generated/30_analysis_table_input.parquet`, the output of the
   repository's data build (`code/data/`, run with `uv run clean`), at or after commit
   1009e9e (20 November 2026). Checked against the file dated 25 November 2026
   (58,906 rows).
2. Four response tables (R2.1, R3.1a, R3.1c, R3.2c) use variables that the data build
   does not produce. `build_extra_variables.py` builds them from the raw IFLS files in
   `data/raw/IFLS/extracted/` (the folder the data build reads) and writes
   `data/generated/31_referee_response_variables.parquet`.

   Sampling rule: this file has exactly the rows of the main analysis file, one per
   respondent and wave, in the same order. The script only attaches variables to those
   rows; it never adds, drops or selects rows, and it stops if the rows differ. The four
   table scripts read the two files together and check the rows again.

| Used by | Variables | Raw files (under `data/raw/IFLS/extracted/`) |
|---|---|---|
| R2.1 | physical-function count, Book 3B cover age, mean grip strength | `IFLS4/hh07/` and `IFLS5/hh14/`: `b3b_kk3.dta`, `b3b_cov.dta`; `IFLS4/hh07/bus1_3.dta`; `IFLS5/hh14/bus_us.dta` |
| R3.1a | 19 housing, utility and asset indicators; link between IFLS4 and IFLS5 household ids | `IFLS4/hh07/` and `IFLS5/hh14/`: `b2_kr.dta`, `bk_krk.dta`, `b2_hr1.dta`; `IFLS5/hh14/htrack.dta` |
| R3.1c | two migration indicators | `IFLS5/hh14/b3a_mg1.dta` |
| R3.2c | crops of the IFLS4 household | `IFLS4/hh07/b2_ut1.dta` |

   R3.2c also reads crop prices from `data/raw/CMO-Historical-Data-Monthly.xlsx` (World
   Bank Pink Sheet). The check runs `build_extra_variables.py` first. If the raw files
   are missing, the four tables are reported as SKIPPED and the others are still checked.

Ethnicity and religion are categorical controls. `_common.py` stores their codes as
strings, so the regressions use indicator sets, as in the main tables.

## Scripts: one per table

Tables in the paper's appendix:

| Table | Script | Needs the extra-variables file |
|---|---|---|
| Table 3 (reference for the checks) | `table_3_baseline.py` | no |
| A.5 job loss: sector × heat controls (response Table R3.4) | `a5_jobloss_sector.py` | no |
| A.6 alternative inference: one-way and two-way clustered p-values (response Table R3.10) | `a6_alternative_inference.py` | no |
| A.9 palm price exposure: seasonal and regional controls (response Table R3.1d) | `a9_seasonal_regional.py` | no |
| A.13 interview-day temperature (response Table R3.M3) | `a13_interview_day_temperature.py` | no |
| Figure 1 with the 7-day mean added to Panel A (not part of the numeric check) | `figure_1_temperature_distribution.py` | no |

Tables and figure in the response only:

| Table | Script | Needs the extra-variables file |
|---|---|---|
| R2.1 placebo outcomes | `r2_1_placebo_outcomes.py` | yes |
| R2.4 equality of the three interactions | `r2_4_equality_test.py` | no |
| R2.M1 winsorizing | `r2_m1_winsorizing.py` | no |
| R3.1a housing, utilities and assets | `r3_1a_housing_assets.py` | yes |
| R3.1b panel ageing | `r3_1b_panel_ageing.py` | no |
| R3.1c non-movers | `r3_1c_non_movers.py` | yes |
| R3.2a agricultural households | `r3_2a_agricultural_households.py` | no |
| R3.2c palm and rubber | `r3_2c_palm_rubber.py` | yes |
| R3.3b placebo cutoffs | `r3_3b_placebo_cutoffs.py` | no |
| R3.3c both sides of the cut | `r3_3c_both_sides.py` | no |
| Event-study figure (R2.3, R3.3b) | `figure_r2_3_event_study.py` | no |

Each script writes `results/<table>.csv` with the columns `table, item, estimate, se,
p, n`. The figure script also writes `figures/`, and the R3.1a script also writes
`results/table_r3_1a.tex`.

Tables made by scripts on `main` (not in this folder):

- Appendix A.2 (CES-D ≥ 8, response Table R2.2d): columns 1–3 of
  `code/analysis/updates/tables/table_rr_p_cesd_threshold_table_b_alt.py` (cutoff 8).
- The wild cluster bootstrap rows of appendix A.6:
  `code/analysis/updates/one-off/wild_cluster_bootstrap_table_b.R`.
- Response tables R2.M2, R3.3d, R3.6 and R3.9a.

## After an intended change

Re-run with `--update` to record new expected values:

    uv run python referee_response/replication/check_replication.py --update
