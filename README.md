# Heat, Economic Stress, and Mental Health

**Evidence from Indonesia · Replication files for the December 3, 2026 manuscript**

The full run produces 16 LaTeX tables, three PDF figures and one CSV of calculations used in the text. The paper supplies the surrounding captions and notes. This branch contains the code and two aggregate crop inputs. Obtain IFLS and the other external inputs separately. Keep the data directory private.

The source is [SimonMTaye/temperature-mental-health at 1a2d82a](https://github.com/SimonMTaye/temperature-mental-health/tree/1a2d82a326167c9512b3f288a91fda6b2aba673d), main branch checked December 18, 2026. The analysis entry point selects the manuscript outputs, integrates the R bootstrap for A.6 and calculates the in-text quantities. Each run starts with an empty regression cache.

## Verification status

This is a working version for the December 3 manuscript. The December 18 check used the existing analysis file and GADM map. It produced all 16 tables, three figures and 42 text calculations. The other 15 tables matched the manuscript across 554 numeric entries checked. For Table A.6, the original and packaged bootstrap scripts agreed at three decimals. Relative to the manuscript, the bootstrap p-values differ in columns 4–6 and the 95% confidence limits differ in columns 2, 4 and 5. No significance threshold at 1%, 5% or 10% changed. The calculation notes below explain the date window on page 8 and the external benchmark on page 22.

The check used Python 3.12.14 with PyFixest 0.60.0 from a local environment and R 4.4.3 on Windows. The Python 3.13 environment in `uv.lock` specifies PyFixest 0.50.1 and still needs a clean installation test. The R versions below record the run. The installation commands install available versions.

| R package | Version used |
|---|---|
| fixest | 0.14.0 |
| fwildclusterboot | 0.14.3 |
| dqrng | 0.4.1 |
| nanoparquet | 0.5.1 |
| summclust | 0.7.0 |
| collapse | 2.1.0 |

The Windows binaries for fwildclusterboot and summclust were built under R 4.5.3. The separate data preparation check reused existing CPI and processed weather files.

## Run from an existing analysis file

1. Check out the `replication-package` branch or extract its ZIP. Open a terminal in the directory containing `pyproject.toml`. Install [uv](https://docs.astral.sh/uv/getting-started/installation/). The upstream Python 3.13 environment is specified by `.python-version` and `uv.lock`.
2. Place the files below under `data`. Alternatively set `HEAT_DATA` to the absolute path of the existing directory that contains `generated` and `raw`. For example, in PowerShell use `$env:HEAT_DATA = 'D:\research\data'`. There is no need to copy the rest of a working project.

   - `generated/30_analysis_table_input.parquet` is the individual-by-wave file built by step 30.
   - `raw/gadm36_IDN.gpkg` is [GADM 3.6 for Indonesia](https://geodata.ucdavis.edu/gadm/gadm3.6/gpkg/gadm36_IDN_gpkg.zip), unzipped, for Figure A.1.

3. Install R with `Rscript` on the executable path. Alternatively set `RSCRIPT` to the full path of the executable. Install the four R packages for Table A.6 in a library visible to `Rscript --vanilla`. The R dependencies are separate from the Python lockfile.

```r
install.packages(c("fixest", "nanoparquet", "dqrng"), repos = "https://cloud.r-project.org")
install.packages("fwildclusterboot",
    repos = c("https://s3alfisc.r-universe.dev", "https://cloud.r-project.org"))
```

4. Run the following commands in the package directory.

```sh
uv sync --locked --no-dev
uv run --no-sync results --check
uv run --no-sync results
```

The check verifies input paths, prints the analysis file's SHA-256 digest and checks that the R packages load. The full run writes `output` only after every expected file passes the output checks. To repeat the run, specify a new destination such as `uv run --no-sync results --out output_2`. Existing output directories are never overwritten.

**Python-only run.** After syncing, use `uv run --no-sync results --skip-a6` to produce 15 tables, three figures and the CSV in `output_partial`. This explicitly omits all of Table A.6. The full command stops if the bootstrap cannot run. It never inserts stored bootstrap results.

## Output guide

| Files under the output directory | Manuscript content | PDF pages |
|---|---|---|
| `tables/table_1.tex` through `table_3.tex` | Descriptives, heat effects and interactions with economic stress | 29–31 |
| `tables/table_A1.tex` through `table_A5.tex` | Employment status, CES-D threshold, job-loss windows, balance and sector controls | 38–42 |
| `tables/table_A6.tex` | One-way, two-way and wild cluster inference | 42 |
| `tables/table_A7.tex` through `table_A10.tex` | Symptom subscales, palm classifications, price exposure and income | 43–46 |
| `tables/table_A11.tex` through `table_A13.tex` | Sleep and interview-day heat | 47–49 |
| `figures/figure_1.pdf` | Distribution of temperature and seasonal variation | 32 |
| `figures/figure_A1.pdf` and `figure_A2.pdf` | District coverage and world palm-oil prices | 50 |
| `text_numbers.csv` | Page, quantity, numeric value, unit and calculation | 8–25 |

The LaTeX files contain tabular material. Use `booktabs`, `amsmath` and `makecell`. Wide tables can use `graphicx` and `\resizebox{\linewidth}{!}{\input{output/tables/table_3.tex}}`. The data preparation steps write intermediate data under `generated`. Temporary estimates, cell values and bootstrap files are discarded at the end of the results run.

## Rebuild the analysis file from raw inputs

This is optional when using an existing analysis file. Start with a separate data directory. Do not mix intermediate files from different releases. Set `HEAT_DATA` to that directory or use the package's `data` directory. Prepare the GADM file above and the following inputs.

| Location relative to the data directory | Source and content |
|---|---|
| `raw/IFLS/IFLS4/` | [RAND IFLS](https://www.rand.org/well-being/social-and-economic-well-being/data/FLS/IFLS.html) archives `cf07_all_dta.zip` and `hh07_all_dta.zip` |
| `raw/IFLS/IFLS5/` | RAND archives `cf14_all_dta.zip`, `hh14_all_dta.zip` and `IFLS5_all_doc.zip`. The separate `IFLS5_BPS_2014_codes.zip` also works in place of the documentation archive. |
| `raw/IFLS/IFLS consumption_expenditure/` | RAND expenditure archive `pce-1993-1997_2000-2007.zip` |
| `raw/dataset_2026*.csv` | Exactly one [IMF](https://data.imf.org/) exchange-rate export for Indonesia only, covering 2007–2015. Use the series “US Dollar per domestic currency”, monthly frequency and period averages. Required fields are `INDICATOR`, `FREQUENCY`, `TYPE_OF_TRANSFORMATION`, `TIME_PERIOD` (e.g. 2007-M01) and `OBS_VALUE`. |
| `generated/04_us_cpi.parquet` or `FRED_API_KEY` | Use an existing step 04 file or provide a personal FRED key in the environment. Step 04 fetches [CPIAUCSL](https://fred.stlouisfed.org/series/CPIAUCSL) and uses the 2010 average as the base. |
| `generated/11_hourly_temperature_kab.parquet` or `GEE_PROJECT_ID` | Use the existing step 11 file or authenticate with `uv run --no-sync earthengine authenticate` and set the environment variable to an authorized Earth Engine project. The hourly ERA5-Land download can take hours and uses substantial memory and disk space. |

Previously extracted RAND files can be used directly. The required folders under `raw/IFLS/extracted` are `IFLS4/hh07`, `IFLS4/cf07`, `IFLS5/hh14`, `IFLS5/cf14`, `IFLS5/IFLS5_all_doc/IFLS5_BPS_2014_codes` and `consumption/pce/pce-1993-1997_2000-2007`. The last two must contain `kec_9899000714.dta` and `pce07nom.dta`, respectively.

```sh
uv sync --locked --no-dev
uv run --no-sync clean
uv run --no-sync results --check
uv run --no-sync results
```

The `clean` command builds data. It stops if step 30 already exists. Step 11 reuses an existing hourly file and step 04 reuses an existing CPI file. Preparation logs are in `generated/logs/data_pipeline.log`. Check the expected pooled sample of 58,906 person-wave observations from 38,703 respondents. A changed upstream source can alter the sample or estimates.

## Calculation notes

- Standard errors use kabupaten clusters unless the table specifies another method. A.6 uses a null-imposed wild cluster bootstrap with 9,999 Rademacher draws and seed 20261120. The R refits must match the Python coefficients, sample sizes and district counts. The package versions used in the test are listed above.
- The CSV covers empirical calculations outside the tables. Values printed directly in tables or figures remain there. Survey design facts, policy dates, the statutory 30% price change and estimates cited from other studies are external inputs. `code/analysis/main.py` maps every table and figure to its source script.
- For page 8 the printed USD 1,096 uses July 2007 through August 2008. The stated window and Figure A.2 end in July 2008. The CSV labels the longer window, and the run also prints the calculation using the stated dates. The graph uses observed interview dates. The monthly price series is in `code/data/_commodity_prices.py`.
- For page 17, `inputs/plantation_2007.csv` gives provincial land and production quantities for eight crops in 14 provinces. These are transcriptions from BPS, *Statistical Yearbook of Indonesia 2009*, with revised oil-palm area from *Indonesian Oil Palm Statistics 2009*, Table 3.1. `inputs/prices_2007.csv` identifies the World Bank and FAO benchmarks, units and conversions used to value production. These shares refer to the eight crops in those provinces.
- For page 21 the program refits the two stacked Wald tests and computes the residual 90th–10th percentile spread. For page 22 the paper gives a 19%–38% comparison without identifying the precise intervention effect used as the denominator. The default CSV reports the two underlying SD changes. Supply `--benchmark-sd` followed by the documented positive comparator to add the two ratios. No comparator is assumed.
- The household geography check counts distinct household-wave records. The post-cut share uses all IFLS5 observations before restrictions for the fuel model. For reproducibility the code retains the IFLS4 E/H scoring convention, the geographic crosswalk order and the published table definitions.
