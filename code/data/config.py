"""Project path configuration shared by data and analysis scripts."""

import os
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[2]

# IFLS archives and extracted Stata files share a data root.
DATA = Path(os.environ.get("HEAT_DATA", PROJECT / "data")).expanduser().resolve()
RAW_ROOT = DATA / "raw"
RAW_IFLS = RAW_ROOT / "IFLS"
RAW_IFLS_EXTRACTED = RAW_IFLS / "extracted"
IFLS4_FOLDER = RAW_IFLS_EXTRACTED / "IFLS4" / "hh07"
IFLS5_FOLDER = RAW_IFLS_EXTRACTED / "IFLS5" / "hh14"

# Intermediate files and the analysis dataset.
CODE = PROJECT / "code"
DATA_CODE = CODE / "data"
ANALYSIS_CODE = CODE / "analysis"
GENERATED_DATA = DATA / "generated"

RESULTS = GENERATED_DATA / "results"
TMP_TEMPERATURE = GENERATED_DATA / "_tmp_temperature"
TMP_TEMPERATURE_HOURLY = GENERATED_DATA / "_tmp_temperature_hourly"

# Repo-local paper outputs.
OUTPUT = PROJECT / "output"
TABLES = OUTPUT / "tables"
FIGURES = OUTPUT / "figures"

# Shared external resources.
GADM_PATH = RAW_ROOT / "gadm36_IDN.gpkg"
PINK_SHEET_PATH = RAW_ROOT / "CMO-Historical-Data-Monthly.xlsx"

# Where the palm-oil price series in _commodity_prices.py comes from:
#   "manual"     - values hard-coded in _commodity_prices.py (default; no file needed)
#   "pink_sheet" - read from PINK_SHEET_PATH (World Bank Pink Sheet, any release)
COMMODITY_PRICE_SOURCE = "manual"

# Only needed to build hourly weather from Earth Engine.
GEE_PROJECT_ID = os.environ.get("GEE_PROJECT_ID")
