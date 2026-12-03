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

It runs every script in the first table below and compares 196 numbers (estimates,
standard errors, p-values and counts) with `expected_results.csv`, at the precision printed in the tables
(differences up to 0.0005 are accepted). It ends with `PASS` or with a list of the
numbers that differ.

The expected numbers were produced on 3 December 2026 with the repository's pinned
package versions (`uv.lock`: pyfixest 0.50.1, pandas 3.0.3, numpy 2.4.6). Repeated runs
differ slightly in the fourth decimal and beyond, because pyfixest's demeaning is
iterative and parallel. With newer pyfixest versions the printed numbers are the same
except for one p-value in Table R2.4 (0.723 instead of 0.724).

Last full check: 3 December 2026, on Simon's data file and the pinned versions: PASS.

## Data

All scripts read `data/generated/30_analysis_table_input.parquet`, the output of the
repository's data build (`code/data/`, run with `uv run clean`), at or after commit
1009e9e (20 November 2026). Checked against the file in the project Dropbox dated
25 November 2026 (58,906 rows).

Ethnicity and religion are categorical controls. `_common.py` stores their codes as
strings, so the regressions use indicator sets, as in the main tables.

## Scripts: one per table

Tables in the paper's appendix:

| Table | Script | Needs extra data |
|---|---|---|
| Table 3 (reference for the checks) | `table_3_baseline.py` | no |
| A.5 job loss: sector × heat controls (response Table R3.4) | `a5_jobloss_sector.py` | no |
| A.6 alternative inference: one-way and two-way clustered p-values (response Table R3.10) | `a6_alternative_inference.py` | no |
| A.9 palm price exposure: seasonal and regional controls (response Table R3.1d) | `a9_seasonal_regional.py` | no |
| A.13 interview-day temperature (response Table R3.M3) | `a13_interview_day_temperature.py` | no |
| Figure 1 with the 7-day mean added to Panel A (not part of the numeric check) | `figure_1_temperature_distribution.py` | no |

Tables and figure in the response only:

| Table | Script | Needs extra data |
|---|---|---|
| R2.1 placebo outcomes | `r2_1_placebo_outcomes.py` | yes |
| R2.4 equality of the three interactions | `r2_4_equality_test.py` | no |
| R2.M1 winsorizing | `r2_m1_winsorizing.py` | no |
| R3.1a housing, utilities and assets | `r3_1a_housing_assets.py` | yes, raw IFLS (run by hand, see below) |
| R3.1b panel ageing | `r3_1b_panel_ageing.py` | no |
| R3.1c non-movers | `r3_1c_non_movers.py` | yes |
| R3.2a agricultural households | `r3_2a_agricultural_households.py` | no |
| R3.2c palm and rubber | `r3_2c_palm_rubber.py` | yes |
| R3.3b placebo cutoffs | `r3_3b_placebo_cutoffs.py` | no |
| R3.3c both sides of the cut | `r3_3c_both_sides.py` | no |
| Event-study figure (R2.3, R3.3b) | `figure_r2_3_event_study.py` | no |

Each script writes `results/<table>.csv` with the columns `table, item, estimate, se,
p, n`. The figure script also writes `figures/`.

Tables made by scripts on `main` (not in this folder):

- Appendix A.2 (CES-D ≥ 8, response Table R2.2d): columns 1–3 of
  `code/analysis/updates/tables/table_rr_p_cesd_threshold_table_b_alt.py` (cutoff 8).
- The wild cluster bootstrap rows of appendix A.6:
  `code/analysis/updates/one-off/wild_cluster_bootstrap_table_b.R`.
- Response tables R2.M2, R3.3d, R3.6 and R3.9a.

## R3.1a (housing, utilities and assets)

This table uses household variables from the raw IFLS files and a household linkage
file, both in the project Dropbox (`frontier_2026/`). It is not part of the one-command
check. Run:

    python referee_response/replication/r3_1a_housing_assets.py <path to frontier_2026> <output folder>

It writes the estimates (`results.csv`) and the table (`table_r3_1a.tex`).

## Extra data files

Three tables use variables from the raw IFLS files that the repository's data build does
not produce. Their scripts read prepared files from `extra_data/`:

| File | Used by | Content |
|---|---|---|
| `r2_1_grip_strength_sample.parquet` | R2.1 | physical-function count and grip strength, respondents aged 40+ at baseline |
| `r3_1c_migration_flags.parquet` | R3.1c | migration indicators by respondent |
| `r3_2c_reported_crops_sample.parquet` | R3.2c | reported crops |
| `r3_2c_crop_controls_sample.parquet` | R3.2c | crop and crop-price controls |

These files contain IFLS microdata and are not committed (see `.gitignore`). They are in
the project Dropbox under
`reviewer_response_plan_2026-11-03/replication_extra_data_2026-12-03/`. Copy them into
`extra_data/`. Without them the three scripts are reported as SKIPPED and the other
tables are still checked.

Open point: the code that builds these four files from the raw IFLS data is not in this
repository. For a public replication package it needs to be added to the data build.

## After an intended change

Re-run with `--update` to record new expected values:

    uv run python referee_response/replication/check_replication.py --update
