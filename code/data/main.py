"""Prepare the canonical analysis input from raw data with uv run clean."""

import importlib
import io
import shutil
import zipfile
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

from tqdm.auto import tqdm

from data.config import RAW_IFLS, RAW_IFLS_EXTRACTED, GENERATED_DATA
from library.log import DEFAULT_LOG_FILE, configure_logging, log

# Archives are relative to raw/IFLS. The destinations sit under raw/IFLS/extracted.
ARCHIVES = {
    "IFLS4/cf07_all_dta.zip": ("IFLS4/cf07", "bk1_a.dta"),
    "IFLS4/hh07_all_dta.zip": ("IFLS4/hh07", "b3b_cov.dta"),
    "IFLS5/cf14_all_dta.zip": ("IFLS5/cf14", "bk1_a1.dta"),
    "IFLS5/hh14_all_dta.zip": ("IFLS5/hh14", "b3b_time.dta"),
    "IFLS consumption_expenditure/pce-1993-1997_2000-2007.zip": (
        "consumption/pce/pce-1993-1997_2000-2007", "pce07nom.dta"
    ),
}


def extract_stata(archive, target: Path, only: str | None = None):
    """Read Stata files from a RAND archive regardless of its top-level folder."""
    target.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as zf:
        for entry in zf.infolist():
            name = Path(entry.filename).name.lower()
            if (entry.is_dir() or name.startswith(".") or not name.endswith(".dta")
                    or (only and name != only) or (target / name).exists()):
                continue
            with zf.open(entry) as src, (target / name).open("xb") as dst:
                shutil.copyfileobj(src, dst)


def extract_crosswalk():
    docs = RAW_IFLS_EXTRACTED / "IFLS5/IFLS5_all_doc"
    folder = docs / "IFLS5_BPS_2014_codes"
    name = "kec_9899000714.dta"
    if (folder / name).is_file():
        return
    nested = "IFLS5_BPS_2014_codes.zip"
    for path in [docs / nested, RAW_IFLS / "IFLS5" / nested]:
        if path.is_file():
            extract_stata(path, folder, name)
            break
    else:
        path = RAW_IFLS / "IFLS5/IFLS5_all_doc.zip"
        if path.is_file():
            with zipfile.ZipFile(path) as zf:
                member = next((n for n in zf.namelist() if Path(n).name == nested), None)
                if member:
                    extract_stata(io.BytesIO(zf.read(member)), folder, name)
                else:
                    extract_stata(path, folder, name)
    if not (folder / name).is_file():
        raise FileNotFoundError(f"Missing IFLS5 crosswalk {folder / name}. See README.md.")


def extract() -> None:
    """Use existing extracted surveys or extract the required RAND files."""
    for source, (dest, check) in ARCHIVES.items():
        archive, target = RAW_IFLS / source, RAW_IFLS_EXTRACTED / dest
        if (target / check).is_file():
            continue
        if archive.is_file():
            extract_stata(archive, target, check if check == "pce07nom.dta" else None)
        if not (target / check).is_file():
            raise FileNotFoundError(f"Supply {archive} or extracted data in {target}.")
        log(f"Extracted {archive.name}")
    extract_crosswalk()


@dataclass(frozen=True)
class PipelineStep:
    module: str
    label: str


PIPELINE_LAYERS: tuple[tuple[PipelineStep, ...], ...] = (
    (
        PipelineStep("01_extract_individuals", "individuals"),
        PipelineStep("02_build_geography", "geography"),
        PipelineStep("03_extract_conversions", "currency conversions"),
        PipelineStep("04_extract_us_cpi", "US CPI deflator"),
        PipelineStep("04_community_info", "community travel information"),
    ),
    (PipelineStep("11_fetch_temperature_hourly_gee", "hourly temperature"),),
    (
        PipelineStep("20_build_economic_exposures", "economic exposures"),
        PipelineStep("21_build_health_exposures", "health exposures"),
        PipelineStep("22_build_person_covariates", "person covariates"),
        PipelineStep("23_build_finance_distress", "finance distress"),
        PipelineStep("24_score_cesd", "CES-D scores"),
        PipelineStep("25_build_expenditure_data", "expenditure data"),
    ),
    (
        PipelineStep("26_process_temperature_data", "processed temperature"),
        PipelineStep("27_asset_expenditure", "Asset and expenditure"),
        PipelineStep("28_build_sleep_duration", "sleep duration"),
    ),
    (PipelineStep("30_build_analysis_table_input", "analysis table input"),),

)


def run_step(step: PipelineStep) -> None:
    if step.module == "04_extract_us_cpi" and (GENERATED_DATA / "04_us_cpi.parquet").is_file():
        log("Using existing CPI input")
        return
    if step.module.startswith("11_") and (GENERATED_DATA / "11_hourly_temperature_kab.parquet").is_file():
        log("Using existing hourly temperature input")
        return
    log(f"--- start {step.module}: {step.label} ---")
    module = importlib.import_module(f"data.{step.module}")
    module.main()
    log(f"--- done  {step.module}: {step.label} ---")


def run_layer(layer_index: int, steps: tuple[PipelineStep, ...]) -> None:
    log(f"=== layer {layer_index}: {', '.join(step.module for step in steps)} ===")
    if len(steps) == 1:
        with tqdm(
            steps,
            desc=f"layer {layer_index}",
            unit="step",
            leave=True,
        ) as progress:
            for step in progress:
                progress.set_postfix_str(step.label, refresh=False)
                run_step(step)
        return

    with ThreadPoolExecutor(max_workers=len(steps)) as executor:
        futures = {executor.submit(run_step, step): step for step in steps}
        with tqdm(
            total=len(steps),
            desc=f"layer {layer_index}",
            unit="step",
            leave=True,
        ) as progress:
            for future in as_completed(futures):
                step = futures[future]
                try:
                    future.result()
                except Exception as exc:
                    raise RuntimeError(f"{step.module} failed") from exc
                progress.set_postfix_str(step.label, refresh=False)
                progress.update()


def parse_args() -> tuple[str, Path]:
    parser = ArgumentParser(description="Run the IFLS data pipeline.")
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
        help="Minimum level written to the pipeline log.",
    )
    parser.add_argument(
        "--log-file",
        type=Path,
        default=DEFAULT_LOG_FILE,
        help="Path to the pipeline log file.",
    )
    args = parser.parse_args()
    return args.log_level, args.log_file


def main() -> None:
    """
    Run independent steps in parallel within each layer of the data pipeline.
    """
    log_level, log_file = parse_args()
    if (GENERATED_DATA / "30_analysis_table_input.parquet").exists():
        raise FileExistsError("Existing analysis file. Run results, or use a fresh data root to rebuild.")
    configure_logging(output="file", level=log_level, log_file=log_file)
    GENERATED_DATA.mkdir(parents=True, exist_ok=True)
    extract()
    layers = tqdm(
        enumerate(PIPELINE_LAYERS),
        total=len(PIPELINE_LAYERS),
        desc="pipeline layers",
        unit="layer",
    )
    for layer_index, steps in layers:
        layers.set_postfix_str(f"layer {layer_index}", refresh=False)
        run_layer(layer_index, steps)


if __name__ == "__main__":
    main()
