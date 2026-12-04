

# Setup

- Install [uv](https://docs.astral.sh/uv/getting-started/installation/)
- Run `uv sync` to fetch all dependencies

## Cleaning

To run the cleaning pipeline:

`uv run clean`

Note: this requires access to the raw data


# Sources

- GADM 3.6 Indonesia boundaries (geographic boundaries): download
  [gadm36_IDN_gpkg.zip](https://geodata.ucdavis.edu/gadm/gadm3.6/gpkg/gadm36_IDN_gpkg.zip),
  unzip, and place `gadm36_IDN.gpkg` at `data/raw/gadm36_IDN.gpkg`
  (`GADM_PATH` in `code/data/config.py`). The pipeline reads layers
  `gadm36_IDN_1`/`2`/`3`, so GADM 4.1 will not work as a drop-in.
- World Bank Commodity Price Data (the "Pink Sheet"): monthly prices from
  [CMO-Historical-Data-Monthly.xlsx](https://thedocs.worldbank.org/en/doc/18675f1d1639c7a34d463f59263ba0a2-0050012025/related/CMO-Historical-Data-Monthly.xlsx)
  ([landing page](https://www.worldbank.org/en/research/commodity-markets)),
  kept at `data/raw/CMO-Historical-Data-Monthly.xlsx`. The palm-oil series
  (Malaysia FOB, USD/MT, January 2025 release) is hard-coded in
  `code/data/_commodity_prices.py`, so by default the pipeline does not need the
  file. To read the series from the spreadsheet instead, set
  `COMMODITY_PRICE_SOURCE = "pink_sheet"` in `code/data/config.py`; both
  sources give identical values. The reader
  (`code/data/_commodity_prices_from_pinksheet.py`) fails unless the file is the
  January 06, 2025 release, because the link serves the latest release and the
  World Bank revises past prices.
