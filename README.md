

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
  kept at `data/raw/CMO-Historical-Data-Monthly.xlsx`. The pipeline does not
  read the file at run time: the palm-oil series (Malaysia FOB, USD/MT, January
  2025 release) is hard-coded in `code/data/_commodity_prices.py`. The link
  serves the latest release, whose historical values may be revised.
