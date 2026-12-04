"""Generate every paper result in one go:

    uv run results

Runs, in order: the main tables (tables_v2, A-N), the referee-response tables
(updates/tables), the derived statistics quoted in the paper (updates/stats.py,
which reads the table stats files), the main figures (figures/) and the
referee-response figures (updates/figures). Needs the analysis dataset built by
`uv run clean`. Outputs go to output/tables, output/stats and output/figures.

The referee-response and figure scripts are standalone files, so each is run
exactly as `uv run python <file>` would run it. New scripts in those folders are
picked up automatically. One-off scripts in updates/one-off are not run.
"""

import runpy
import sys
from pathlib import Path

from analysis.tables_v2.main import main as make_main_tables
from library.config import FIGURE_OUTPUT, STATS_OUTPUT, TABLE_OUTPUT
from library.log import log

ANALYSIS = Path(__file__).resolve().parent

RR_TABLES = sorted((ANALYSIS / "updates" / "tables").glob("table_rr_*.py"))
DERIVED_STATS = ANALYSIS / "updates" / "stats.py"
FIGURES = sorted((ANALYSIS / "figures").glob("figure_*.py"))
RR_FIGURES = sorted((ANALYSIS / "updates" / "figures").glob("figure_rr_*.py"))


def run_script(script: Path) -> None:
    """Run one standalone result script as if called from the command line."""
    name = script.relative_to(ANALYSIS)
    log(f"{name} started")
    # `python <file>` puts the script's folder on sys.path; run_path does not.
    sys.path.insert(0, str(script.parent))
    try:
        runpy.run_path(str(script), run_name="__main__")
    finally:
        sys.path.remove(str(script.parent))
    log(f"{name} completed")


def create_output_folders() -> None:
    """Make sure the output folders exist; the main tables do not create them."""
    for folder in (TABLE_OUTPUT, FIGURE_OUTPUT, STATS_OUTPUT):
        folder.mkdir(parents=True, exist_ok=True)


def main() -> None:
    create_output_folders()
    make_main_tables()
    for script in [*RR_TABLES, DERIVED_STATS, *FIGURES, *RR_FIGURES]:
        run_script(script)


if __name__ == "__main__":
    main()
