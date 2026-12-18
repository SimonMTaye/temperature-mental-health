"""Replicate the tables, figures and text calculations in the December 3 paper."""
from __future__ import annotations

import argparse
import gc
import hashlib
import importlib
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import tempfile

from data.config import GADM_PATH, GENERATED_DATA
from library.config import FIGURE_OUTPUT, PROJECT, STATS_OUTPUT, TABLE_OUTPUT

HERE = Path(__file__).resolve().parent
APPENDIX = HERE / "updates" / "tables"
INPUT = GENERATED_DATA / "30_analysis_table_input.parquet"

# The first temperature module produces two separate tables (2 and A.11).
TABLE_JOBS = [
    ("1", "table_h_sumstats"),
    ("2, A.11", "table_a_temperature_effects"),
    ("3", "table_b_temperature_and_shock_effects"),
    ("A.1", "table_j_palm_farmer_selfemp"),
    ("A.2", "table_rr_p_cesd_threshold_table_b_alt"),
    ("A.3", "table_e_job_loss_window_robustness"),
    ("A.4", "table_c_shock_balances"),
    ("A.5", "table_f_job_loss_controls"),
    ("A.6", "table_rr_x_alternative_inference"),
    ("A.7", "table_l_temperature_shock_cesd_breakdown"),
    ("A.8", "table_d_palm_farmer_alt_definitions"),
    ("A.9", "table_rr_u_palm_identification_controls"),
    ("A.10", "table_i_economics"),
    ("A.12", "table_n_sleep_interaction_wave5"),
    ("A.13", "table_rr_ah_interview_day_temperature"),
]
TABLE_FILES = {
    "1": "table_h_sumstats",
    "2": "table_a_temperature_effects",
    "3": "table_b_temperature_and_shock_effects",
    "A.1": "table_j_palm_farmer_selfemp",
    "A.2": "table_a2_binary",
    "A.3": "table_e_job_loss_window_robustness",
    "A.4": "table_c_shock_balances",
    "A.5": "table_f_job_loss_controls",
    "A.6": "table_rr_x_alternative_inference",
    "A.7": "table_l_temperature_shock_cesd_breakdown",
    "A.8": "table_d_palm_farmer_alt_definition",
    "A.9": "table_rr_u_palm_identification_price_gap",
    "A.10": "table_i_economics",
    "A.11": "table_a2_temperature_effects_sleep",
    "A.12": "table_n_interaction_effects_sleep",
    "A.13": "table_rr_ah_interview_day_temperature",
}
FIGURES = {
    "1": ("figure_a_temperature_descriptives", "figure_a_temperature_descriptives"),
    "A.1": ("figure_rr_f_appendix_coverage_map", "appendix_coverage_map"),
    "A.2": ("figure_rr_e_appendix_palm_price", "appendix_palm_price"),
}


def check_inputs(skip_a6: bool):
    for path in (INPUT, GADM_PATH):
        if not path.is_file():
            raise FileNotFoundError(f"Missing input {path}. See README.md for preparation.")
    with INPUT.open("rb") as stream:
        print(f"Analysis input {INPUT}\nSHA-256 {hashlib.file_digest(stream, 'sha256').hexdigest()}")
    if not skip_a6:
        rscript = os.environ.get("RSCRIPT", "Rscript")
        if not shutil.which(rscript):
            raise SystemExit("Table A.6 requires Rscript. See README.md or use --skip-a6.")
        subprocess.run([rscript, "--vanilla", "-e",
            'p <- c("fixest","nanoparquet","fwildclusterboot","dqrng"); '
            'missing <- p[!vapply(p, requireNamespace, logical(1), quietly=TRUE)]; '
            'if(length(missing)) stop(paste("Install for A.6:",paste(missing,collapse=", ")))'
        ], check=True)


def make_tables(skip_a6):
    for label, module in TABLE_JOBS:
        if label == "A.6" and skip_a6:
            continue
        print(f"Table {label}", flush=True)
        if module.startswith("table_rr_"):
            importlib.import_module(module).main()
        else:
            importlib.import_module("analysis.tables_v2." + module).make_table()
        gc.collect()


def make_figures():
    for label, (script, _) in FIGURES.items():
        print(f"Figure {label}", flush=True)
        namespace = runpy.run_path(str(HERE / "figures" / (script + ".py")), run_name="__main__")
        if label != "1":
            namespace["main"]()
        del namespace
        gc.collect()


def publish(target: Path, skip_a6: bool, numbers: Path):
    """Validate a closed list of files, then publish the whole directory together."""
    files = {}
    for label, source in TABLE_FILES.items():
        if label == "A.6" and skip_a6:
            continue
        file = TABLE_OUTPUT / (source + ".tex")
        table = file.read_text(encoding="utf-8")
        if r"\begin{tabular}" not in table or r"\end{tabular}" not in table:
            raise ValueError(f"Invalid table {label}")
        if any(token in table for token in ("{observations_row}", "{group_mean_row}", "{footer_rows}", " & nan", "(nan)")):
            raise ValueError(f"Unresolved cell in table {label}")
        if label == "A.6" and "Wild cluster bootstrap" not in table:
            raise ValueError("Missing bootstrap rows in A.6")
        files[f"tables/table_{label.replace('.', '')}.tex"] = file
    for label, (_, source) in FIGURES.items():
        file = FIGURE_OUTPUT / (source + ".pdf")
        with file.open("rb") as stream:
            if stream.read(5) != b"%PDF-":
                raise ValueError(f"Invalid figure {label}")
        files[f"figures/figure_{label.replace('.', '')}.pdf"] = file
    files["text_numbers.csv"] = numbers
    if len(files) != 20 - int(skip_a6):
        raise ValueError("Unexpected output list")
    target.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as work:
        prepared = Path(work) / "paper"
        for name, file in files.items():
            dest = prepared / name
            dest.parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(file, dest)
        if target.exists():
            raise FileExistsError(f"Output already exists: {target}")
        prepared.rename(target)
    print(f"Saved {len(files)} files to {target}")
    if skip_a6:
        print("Partial replication. Table A.6 was excluded by --skip-a6.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="New folder for the results")
    parser.add_argument("--skip-a6", action="store_true", help="Run without R, omitting Table A.6")
    parser.add_argument("--check", action="store_true", help="Check inputs and R dependencies only")
    parser.add_argument("--benchmark-sd", type=float, help="External intervention effect in SD for the page 22 comparison")
    args = parser.parse_args()
    if args.benchmark_sd is not None and not (0 < args.benchmark_sd < float("inf")):
        parser.error("The intervention effect magnitude must be positive and finite.")
    target = (args.out or PROJECT / ("output_partial" if args.skip_a6 else "output")).resolve()
    if not args.check and target.exists():
        parser.error(f"{target} already exists. Choose a new directory with --out.")
    check_inputs(args.skip_a6)
    if args.check:
        return
    os.environ.setdefault("MPLBACKEND", "Agg")
    for folder in (TABLE_OUTPUT, STATS_OUTPUT, FIGURE_OUTPUT):
        folder.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(APPENDIX))
    try:
        make_tables(args.skip_a6)
        from analysis.text_numbers import write_numbers
        numbers = STATS_OUTPUT / "text_numbers.csv"
        write_numbers(numbers, args.benchmark_sd)
        make_figures()
        publish(target, args.skip_a6, numbers)
    finally:
        sys.path.remove(str(APPENDIX))


if __name__ == "__main__":
    main()
