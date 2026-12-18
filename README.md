# Heat, Economic Stress, and Mental Health

**Evidence from Indonesia · Replication package for the December 3, 2026 manuscript**

This package produces 16 LaTeX tables, three PDF figures and a CSV of calculations reported in the text. It includes the data preparation and analysis code, provincial crop statistics and commodity prices. Obtain the survey microdata, geographic boundaries and other external inputs separately.

Start with [software setup](#software-setup). If you have the prepared analysis file, go to [run the analysis](#run-the-analysis). Otherwise, [build the analysis file](#build-the-analysis-file) first.

## Software setup

Open a terminal in the directory containing `pyproject.toml`. Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and run the following command to set up Python 3.13 and the dependencies recorded in `uv.lock`.

```sh
uv sync --locked --no-dev
```

Table A.6 also requires R. Install the following packages in R.

```r
install.packages(c("fixest", "nanoparquet", "dqrng"),
                 repos = "https://cloud.r-project.org")
install.packages("fwildclusterboot",
                 repos = c("https://s3alfisc.r-universe.dev", "https://cloud.r-project.org"))
```

Make `Rscript` available on your system path or set `RSCRIPT` to the full path of the executable. The packages must be available to `Rscript --vanilla`. To run the analysis without R, see [run the analysis](#run-the-analysis).

## Data directory

All data paths below are relative to `data/` in the package directory. To use a different location, set `HEAT_DATA` to the absolute path of the folder containing `raw/` and `generated/`. For example, in PowerShell run the following command in the same terminal you will use for the analysis.

```powershell
$env:HEAT_DATA = 'D:\research\data'
```

Both ways of running the package require the [GADM 3.6 map of Indonesia](https://geodata.ucdavis.edu/gadm/gadm3.6/gpkg/gadm36_IDN_gpkg.zip). Extract `gadm36_IDN.gpkg` into `raw/`. Keep the survey files and individual-level analysis data private.

## Run the analysis

The two required files are `generated/30_analysis_table_input.parquet` and `raw/gadm36_IDN.gpkg`. The first contains one observation per respondent and survey wave. The second supplies the district boundaries for Figure A.1.

```sh
uv run --no-sync results --check
uv run --no-sync results
```

The first command checks the input paths and R packages and prints the SHA-256 digest of the analysis file. The second estimates the models, runs the bootstrap and writes the complete set of files to `output/`. Each run starts with an empty regression cache. For a repeat run, choose a new directory with `uv run --no-sync results --out output_2`.

**Without R**, run `uv run --no-sync results --skip-a6`. This writes 15 tables, all three figures and the CSV to `output_partial/`. It omits Table A.6 entirely.

## Build the analysis file

Skip this step if you already have `generated/30_analysis_table_input.parquet`. For a new build, use a separate data directory, add the GADM map described above and prepare the following inputs.

| Location | Required input |
|---|---|
| `raw/IFLS/IFLS4/` | [RAND Indonesia Family Life Survey](https://www.rand.org/well-being/social-and-economic-well-being/data/FLS/IFLS.html) archives `cf07_all_dta.zip` and `hh07_all_dta.zip` |
| `raw/IFLS/IFLS5/` | RAND archives `cf14_all_dta.zip`, `hh14_all_dta.zip` and `IFLS5_all_doc.zip`. The separate `IFLS5_BPS_2014_codes.zip` can replace the documentation archive. |
| `raw/IFLS/IFLS consumption_expenditure/` | RAND expenditure archive `pce-1993-1997_2000-2007.zip` |
| `raw/dataset_2026*.csv` | One [IMF](https://data.imf.org/) export of monthly exchange rates for Indonesia, covering 2007–2015. See the required fields below. |
| `generated/04_us_cpi.parquet` or `FRED_API_KEY` | Supply the CPI file or set the environment variable to a personal FRED API key. Step 04 retrieves [CPIAUCSL](https://fred.stlouisfed.org/series/CPIAUCSL) and uses the 2010 average as the base. |
| `generated/11_hourly_temperature_kab.parquet` or `GEE_PROJECT_ID` | Supply the hourly temperature file or run `uv run --no-sync earthengine authenticate` and set the environment variable to an authorized Earth Engine project. Downloading ERA5-Land can take several hours and requires substantial memory and disk space. |

The IMF file must contain `INDICATOR`, `FREQUENCY`, `TYPE_OF_TRANSFORMATION`, `TIME_PERIOD` and `OBS_VALUE`. Select “US Dollar per domestic currency”, “Monthly” and “Period average”. Use monthly dates such as `2007-M01`.

The program extracts the RAND archives automatically. If you have already extracted them, place the Stata files under `raw/IFLS/extracted/` in the following folders.

- `IFLS4/cf07/` and `IFLS4/hh07/`
- `IFLS5/cf14/` and `IFLS5/hh14/`
- `IFLS5/IFLS5_all_doc/IFLS5_BPS_2014_codes/`, including `kec_9899000714.dta`
- `consumption/pce/pce-1993-1997_2000-2007/`, including `pce07nom.dta`

```sh
uv run --no-sync clean
```

This command builds the analysis file and stops if that file already exists. It reuses the CPI and hourly temperature files when available. The preparation log is `generated/logs/data_pipeline.log`. The expected sample contains 58,906 person-wave observations from 38,703 respondents. Once preparation finishes, [run the analysis](#run-the-analysis).

## Output guide

| Files under the output directory | Manuscript content | PDF pages |
|---|---|---|
| `tables/table_1.tex` through `table_3.tex` | Descriptive statistics, heat effects and interactions with economic stress | 29–31 |
| `tables/table_A1.tex` through `table_A5.tex` | Employment status, CES-D threshold, job-loss windows, balance and sector controls | 38–42 |
| `tables/table_A6.tex` | One-way and two-way clustering and wild cluster bootstrap inference | 42 |
| `tables/table_A7.tex` through `table_A10.tex` | Symptom subscales, palm classifications, price exposure and income | 43–46 |
| `tables/table_A11.tex` through `table_A13.tex` | Sleep and interview-day heat | 47–49 |
| `figures/figure_1.pdf` | Temperature distribution and seasonal variation | 32 |
| `figures/figure_A1.pdf` and `figure_A2.pdf` | District coverage and world palm-oil prices | 50 |
| `text_numbers.csv` | Page, quantity, numeric value, unit and calculation | 8–25 |

The LaTeX files contain the table bodies. Supply captions and notes in the manuscript and load `booktabs`, `amsmath` and `makecell`. To fit a wide table, load `graphicx` and use `\resizebox{\linewidth}{!}{\input{output/tables/table_3.tex}}`.

## Calculation notes

- **Geography and fuel policy.** Geographic match rates count distinct household-wave records. The post-cut interview share uses all IFLS5 observations before restrictions for the fuel model.
- **Palm-oil prices, page 8.** The monthly series in `code/data/_commodity_prices.py` comes from the January 2025 World Bank Pink Sheet. The printed USD 1,096 per tonne uses July 2007 through August 2008. The text and Figure A.2 end in July 2008. The CSV identifies the longer window and the console reports the calculation for the stated dates.
- **Crop shares, page 17.** `inputs/plantation_2007.csv` contains land and production statistics for eight crops in 14 provinces from BPS, *Statistical Yearbook of Indonesia 2009*, with revised oil-palm area from *Indonesian Oil Palm Statistics 2009*, Table 3.1. `inputs/prices_2007.csv` gives World Bank and FAO prices, units and conversions. The denominator covers those eight crops in those provinces.
- **Effect sizes, pages 21–22.** The program estimates two stacked Wald tests and the difference between the 90th and 10th percentiles of residual temperature. The CSV reports the two warm–cool contrasts in standard deviations. The 19%–38% comparison requires an external intervention effect that the manuscript does not specify precisely. To calculate the ratios, add `--benchmark-sd` followed by the positive magnitude of that effect in standard deviations to the `results` command.
- **Inference, Table A.6.** Standard errors are clustered by district (kabupaten) unless indicated otherwise. The wild cluster bootstrap imposes the null and uses 9,999 Rademacher draws with seed 20261120. The R and Python estimates must agree on coefficients, sample sizes and district counts. In the reference run, bootstrap p-values differed from the manuscript in columns 4–6 and confidence limits differed in columns 2, 4 and 5. These differences did not change significance at 1%, 5% or 10%.

## Software versions

The reference run used Windows, R 4.4.3, `fixest` 0.14.0, `fwildclusterboot` 0.14.3, `dqrng` 0.4.1, `nanoparquet` 0.5.1, `summclust` 0.7.0 and `collapse` 2.1.0. The Windows binaries for `fwildclusterboot` and `summclust` were built under R 4.5.3.

The reference run used Python 3.12.14 and PyFixest 0.60.0 with an existing analysis file. The installation instructions use Python 3.13 and PyFixest 0.50.1 as specified in the package files. A fresh installation with those versions remains untested.
