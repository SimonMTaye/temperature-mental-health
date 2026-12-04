
# Running the replication pacakge

- Install [uv](https://docs.astral.sh/uv/getting-started/installation/)
- Run `uv sync` to fetch all dependencies
- Run `uv run results`
  - Outputs go to `./output`

Alternatively, you can run different pieces of the replication package

## Cleaning

`uv run clean`

Note: this requires access to the raw data (see below)

## Tables

`uv run tables`

Builds the main tables (A-N) only.

# Sources for raw data

The code requires the following raw data (to be placed under `./data/raw/`:

- GADM 3.6 Indonesia boundaries (geographic boundaries): download
  [gadm36_IDN_gpkg.zip](https://geodata.ucdavis.edu/gadm/gadm3.6/gpkg/gadm36_IDN_gpkg.zip),
  unzip, and place `gadm36_IDN.gpkg` at `data/raw/gadm36_IDN.gpkg`
  (`GADM_PATH` in `code/data/config.py`)

- World Bank Commodity Price Data (the "Pink Sheet"): monthly prices from
  [CMO-Historical-Data-Monthly.xlsx](https://thedocs.worldbank.org/en/doc/18675f1d1639c7a34d463f59263ba0a2-0050012025/related/CMO-Historical-Data-Monthly.xlsx)
  ([landing page](https://www.worldbank.org/en/research/commodity-markets)),
  - Note:
    - The palm-oil series (Malaysia FOB, USD/MT, January 2025 release) is hard-coded in
    `code/data/_commodity_prices.py`, so by default the pipeline does not need the file. 
    - To read the series from the spreadsheet instead, set
  `COMMODITY_PRICE_SOURCE = "pink_sheet"` in `code/data/config.py`. The hardocded values use data released in January 2025; 
    the World Bank may revise past prices, so a newer data might shift results

- IFLS4 and IFLS5: the Indonesia Family Life Survey comes from RAND, at https://www.rand.org/well-being/social-and-economic-well-being/data/FLS/IFLS.html. 
  - An account is needed to download the datasets
  - The pipeline expects the following file in `data/raw/IFLS/`:
    - IFLS-4: IFLS4/hh07_all_dta.zip, cf07_all_dta.zip, crp_dta.zip, plus the _doc zips.
    - IFLS-5: IFLS5/hh14_all_dta.zip, cf14_all_dta.zip, IFLS5_all_doc.zip.
    - Consumption expenditure (also from RAND's IFLS pages): IFLS consumption_expenditure/IFLS-consumption-expenditure-aggregates.zip and pce-1993-1997_2000-2007.zip
    - **Note**: you simply need to extract the downloaded archives. The list is provided for debugging purposes.
