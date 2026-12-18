import tempfile
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]

# Each process starts from empty directories. Only the manuscript files are published.
_workspace = tempfile.TemporaryDirectory(prefix="heat-paper-")
OUTPUT = Path(_workspace.name)
TABLE_OUTPUT = OUTPUT / "tables"
FIGURE_OUTPUT = OUTPUT / "figures"

# Temporary cell values used for text calculations.
STATS_OUTPUT = OUTPUT / "stats"
STATS_DECIMALS = 12
