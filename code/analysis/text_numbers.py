"""Derived quantities reported in the text. Table letters are the source module IDs."""
import csv
from functools import cache
from math import isfinite
from pathlib import Path

import numpy as np
import pandas as pd
import pyfixest as pf
from data._commodity_prices import PALM_PRICE_FULL, PALM_PROVS
from library.config import PROJECT, STATS_OUTPUT
from library.specs import analysis_df, CONTROLS, FE_NO_WAVE
from equality import equality_pvalues


@cache
def temperature_gap() -> float:
    """Page 21 uses the residualized weekly temperature distribution of the pooled sample."""
    sample = analysis_df.dropna(subset=["cesd_z", "tmean_7d"])
    model = pf.feols(f"tmean_7d ~ {CONTROLS} | {FE_NO_WAVE}", data=sample)
    low, high = np.quantile(model.resid(), [0.1, 0.9])
    return float(high - low)


def palm_price(start, end):
    months = pd.period_range(start, end, freq="M")
    return np.mean([PALM_PRICE_FULL[m.year, m.month] for m in months])


def palm_shares():
    area = pd.read_csv(PROJECT / "inputs/plantation_2007.csv")
    prices = pd.read_csv(PROJECT / "inputs/prices_2007.csv")
    if set(area.province_code) != set(PALM_PROVS) or len(area) != 14 * 8:
        raise ValueError("The province and crop list differs from the reference data.")
    if area.duplicated(["province_code", "crop"]).any():
        raise ValueError("Duplicate crop record")
    crops = area.merge(prices, on="crop", validate="many_to_one")
    if len(crops) != len(area):
        raise ValueError("Missing crop price")
    palm = crops.crop.eq("palm")
    value = crops.tonnes * crops.price_usd_per_tonne
    return (100 * crops.hectares[palm].sum() / crops.hectares.sum(),
            100 * value[palm].sum() / value.sum())


TABLE_A_HEAT_MEASURE_COLUMNS = [1, 2, 3, 4, 5, 6]
TABLE_A_7DAY_TEMPERATURE_COLUMN = 1
TABLE_B_COLUMNS = [1, 2, 3, 4, 5, 6, 7]
TABLE_B_CASH_TRANSFER_COLUMN = 6
TABLE_B_BINARY_SHOCK_COLUMNS = [1, 2, 4, 5, 7]
TABLE_B_TEMPERATURE_DIFFERENTIAL_ROW = 1
TABLE_B_WETBULB_DIFFERENTIAL_ROW = 3
TABLE_B_STRESSED_PROPORTION_ROW = 6
TABLE_B_PALM_COLUMN = 1
FUEL_PRICE_INCREASE_PERCENT = 30  # Statutory increase reported on page 10.


# ---------------------------------------------------------------------------
# Read the unrounded numeric cells from this run.
# ---------------------------------------------------------------------------


def stat(table: str, name: str, column: int, row: int) -> float:
    path = (
        STATS_OUTPUT / f"table_{table}" / f"table_{table}_{name}_c{column}_r{row}.tex"
    )
    return float(path.read_text(encoding="utf-8").rstrip("%"))


def _helper_table_b_differentials_excluding_cash_transfer() -> list[
    tuple[float, float]
]:
    """(coefficient, p-value) for both differential rows, all columns but cash transfer."""
    return [
        (stat("b", "coeff", column, row), stat("b", "pval", column, row))
        for row in [
            TABLE_B_TEMPERATURE_DIFFERENTIAL_ROW,
            TABLE_B_WETBULB_DIFFERENTIAL_ROW,
        ]
        for column in TABLE_B_COLUMNS
        if column != TABLE_B_CASH_TRANSFER_COLUMN
    ]


def _helper_table_b_binary_shock_differentials(row: int) -> list[float]:
    return [stat("b", "coeff", column, row) for column in TABLE_B_BINARY_SHOCK_COLUMNS]


# ---------------------------------------------------------------------------
# Table A: heat main effects
# ---------------------------------------------------------------------------


def table_a_ci95_lower_7day_temperature() -> float:
    column = TABLE_A_7DAY_TEMPERATURE_COLUMN
    return stat("a", "coeff", column, 1) - 1.96 * stat("a", "se", column, 1)


def table_a_ci95_upper_7day_temperature() -> float:
    column = TABLE_A_7DAY_TEMPERATURE_COLUMN
    return stat("a", "coeff", column, 1) + 1.96 * stat("a", "se", column, 1)


def table_b_count_differentials_excluding_cash_transfer() -> int:
    return len(_helper_table_b_differentials_excluding_cash_transfer())


def table_b_count_differentials_significant_5pct_excluding_cash_transfer() -> int:
    return sum(
        p < 0.05 for _, p in _helper_table_b_differentials_excluding_cash_transfer()
    )


def table_b_count_differentials_significant_10pct_only_excluding_cash_transfer() -> int:
    """Significant at 10% but not at 5%."""
    return sum(
        0.05 <= p < 0.10
        for _, p in _helper_table_b_differentials_excluding_cash_transfer()
    )


def table_b_min_differential_temperature_binary_shocks() -> float:
    return min(
        _helper_table_b_binary_shock_differentials(TABLE_B_TEMPERATURE_DIFFERENTIAL_ROW)
    )


def table_b_max_differential_temperature_binary_shocks() -> float:
    return max(
        _helper_table_b_binary_shock_differentials(TABLE_B_TEMPERATURE_DIFFERENTIAL_ROW)
    )


def table_b_min_differential_wetbulb_binary_shocks() -> float:
    return min(
        _helper_table_b_binary_shock_differentials(TABLE_B_WETBULB_DIFFERENTIAL_ROW)
    )


def table_b_max_differential_wetbulb_binary_shocks() -> float:
    return max(
        _helper_table_b_binary_shock_differentials(TABLE_B_WETBULB_DIFFERENTIAL_ROW)
    )


def table_b_min_warm_week_effect_binary_shocks() -> float:
    """CES-D gap (SD) between the 90th and 10th percentile week, smallest binary differential."""
    return (
        temperature_gap() * table_b_min_differential_temperature_binary_shocks()
    )


def table_b_max_warm_week_effect_binary_shocks() -> float:
    """CES-D gap (SD) between the 90th and 10th percentile week, largest binary differential."""
    return (
        temperature_gap() * table_b_max_differential_temperature_binary_shocks()
    )


def table_b_percent_stressed_palm() -> float:
    return 100 * stat("b", "stat", TABLE_B_PALM_COLUMN, TABLE_B_STRESSED_PROPORTION_ROW)


def table_b_population_effect_palm() -> float:
    """Palm differential spread over the whole population, assuming zero effect elsewhere."""
    return stat(
        "b", "coeff", TABLE_B_PALM_COLUMN, TABLE_B_TEMPERATURE_DIFFERENTIAL_ROW
    ) * stat("b", "stat", TABLE_B_PALM_COLUMN, TABLE_B_STRESSED_PROPORTION_ROW)


# ---------------------------------------------------------------------------
# Table C: balance (column 4 = urban vehicle owners after the cut; row 8 = transport)
# ---------------------------------------------------------------------------


def table_c_percent_change_transport_vehicle_owners() -> float:
    """Post-cut change in transport spending relative to the sample mean."""
    return 100 * stat("c", "coeff", 4, 8) / stat("c", "mean", 1, 8)


def table_c_percent_gap_fuel_price_vs_transport() -> float:
    return (
        FUEL_PRICE_INCREASE_PERCENT - table_c_percent_change_transport_vehicle_owners()
    )


# ---------------------------------------------------------------------------
# Table D: palm farmer definitions
# ---------------------------------------------------------------------------


def table_d_min_differential() -> float:
    return min(stat("d", "coeff", column, 1) for column in [1, 2, 3])


def table_d_max_differential() -> float:
    return max(stat("d", "coeff", column, 1) for column in [1, 2, 3])


# ---------------------------------------------------------------------------
# Table E: job loss windows (columns 1-3 up to nine months, 4-6 a year or more)
# ---------------------------------------------------------------------------


def table_e_min_differential_up_to_9_months() -> float:
    return min(stat("e", "coeff", column, 1) for column in [1, 2, 3])


def table_e_max_differential_up_to_9_months() -> float:
    return max(stat("e", "coeff", column, 1) for column in [1, 2, 3])


def table_e_min_differential_1_year_or_more() -> float:
    return min(stat("e", "coeff", column, 1) for column in [4, 5, 6])


def table_e_max_differential_1_year_or_more() -> float:
    return max(stat("e", "coeff", column, 1) for column in [4, 5, 6])


# ---------------------------------------------------------------------------
# Table H: summary statistics (shares shown as percentages in the text)
# ---------------------------------------------------------------------------


def table_h_percent_depressed() -> float:
    return 100 * stat("h", "mean", 1, 2)


def table_h_percent_job_loss() -> float:
    return 100 * stat("h", "mean", 1, 7)


def table_h_percent_palm_farmers() -> float:
    return 100 * stat("h", "mean", 1, 8)


def table_h_percent_urban_vehicle_owners() -> float:
    return 100 * stat("h", "mean", 1, 9)


# ---------------------------------------------------------------------------
# Table I: stressor effects on household income (row 2 = DV mean)
# ---------------------------------------------------------------------------


def table_i_abs_income_loss_palm() -> float:
    return abs(stat("i", "coeff", 1, 1))


def table_i_abs_income_loss_job_loss() -> float:
    return abs(stat("i", "coeff", 2, 1))


def table_i_percent_of_mean_income_loss_palm() -> float:
    return 100 * table_i_abs_income_loss_palm() / stat("i", "stat", 1, 2)


def table_i_percent_of_mean_income_loss_job_loss() -> float:
    return 100 * table_i_abs_income_loss_job_loss() / stat("i", "stat", 2, 2)


# ---------------------------------------------------------------------------
# Table J: palm smallholders (column 2 self-employed, column 3 wage workers)
# ---------------------------------------------------------------------------


def table_j_percent_difference_self_employed_vs_wage() -> float:
    return 100 * (stat("j", "coeff", 2, 1) / stat("j", "coeff", 3, 1) - 1)


# ---------------------------------------------------------------------------
# Table N: sleep (column 1 urban vehicle owners; coefficients in hours)
# ---------------------------------------------------------------------------


def table_n_minutes_sleep_lost_vehicle_owners() -> float:
    return -60 * stat("n", "coeff", 1, 1)


def write_numbers(path: Path, benchmark_sd=None):
    """Write one row per text calculation. Values already shown in tables stay there."""
    rows = []
    def add(page, quantity, value, unit, source):
        if not isfinite(value):
            raise ValueError(f"Non-finite result for {quantity}")
        rows.append([page, quantity, f"{value:.10g}", unit, source])

    # The printed IFLS4 price used an older endpoint. Make that choice visible.
    first = palm_price("2007-07", "2008-08")
    second = palm_price("2014-09", "2015-09")
    add(8, "IFLS4 palm price", first, "USD/MT", "July 2007–August 2008, legacy endpoint used for the printed value. The text says July 2008.")
    add(8, "IFLS5 palm price", second, "USD/MT", "September 2014–September 2015")
    add(8, "Palm price decline", 100*(1-second/first), "%", "Monthly series and legacy IFLS4 endpoint")
    current = palm_price("2007-07", "2008-07")
    print(f"Page 8 check: ending in July 2008 gives {current:.2f} USD/MT and a {100*(1-second/current):.2f}% decline.")
    hh = analysis_df.drop_duplicates(["wave", "hhid"])
    add(8, "Household-wave records without a kecamatan match", 100*hh.match_level.ne("kecamatan").mean(), "%", "Canonical file, one row per wave and household. Includes district and province fallback.")
    wave5 = analysis_df.loc[analysis_df["ifls5"]]
    add(10, "Interviewed after the fuel cut", 100*wave5.post_subsidy.mean(), "%", "All IFLS5 observations before the fuel-model restrictions")
    for label, func in [
        ("Depressed", table_h_percent_depressed), ("Job loss", table_h_percent_job_loss),
        ("Palm proxy", table_h_percent_palm_farmers), ("Urban vehicle owners", table_h_percent_urban_vehicle_owners),
    ]:
        add(12, label, func(), "%", "Table 1, nonmissing values for the corresponding indicator")
    land, production = palm_shares()
    add(17, "Palm share of eight-crop area", land, "%", "Revised palm area and seven yearbook areas in the 14 provinces")
    add(17, "Palm share of estimated output value", production, "%", "Yearbook production times common 2007 prices")
    for bound, func in [("lower", table_a_ci95_lower_7day_temperature), ("upper", table_a_ci95_upper_7day_temperature)]:
        add(20, "Mean effect, 95% CI " + bound, func(), "SD/°C", "Table 2, column 1, coefficient ± 1.96 SE")
    for label, func in [
        ("Interactions", table_b_count_differentials_excluding_cash_transfer),
        ("Significant at 5%", table_b_count_differentials_significant_5pct_excluding_cash_transfer),
        ("Significant at 10% only", table_b_count_differentials_significant_10pct_only_excluding_cash_transfer),
    ]:
        add(21, label, func(), "count", "Table 3, both panels excluding column 6, unadjusted p-values")
    for heat, p in equality_pvalues().items():
        add(21, "Equal effects, " + heat, p, "p-value", "Table 3, columns 1, 4 and 7, stacked Wald test")
    for name, func in [
        ("Temperature, minimum", table_b_min_differential_temperature_binary_shocks),
        ("Temperature, maximum", table_b_max_differential_temperature_binary_shocks),
        ("Wet-bulb, minimum", table_b_min_differential_wetbulb_binary_shocks),
        ("Wet-bulb, maximum", table_b_max_differential_wetbulb_binary_shocks),
    ]:
        add(21, name, func(), "SD/°C", "Table 3, columns 1, 2, 4, 5 and 7")
    add(21, "Residual temperature P90 minus P10", temperature_gap(), "°C", "Pooled controls and fixed effects of Table 2")
    for label, func in [("minimum", table_b_min_warm_week_effect_binary_shocks),
                        ("maximum", table_b_max_warm_week_effect_binary_shocks)]:
        value = func()
        add(21, "Warm versus cool week, " + label, value, "SD", "Dry-temperature interaction multiplied by the residual spread")
        if benchmark_sd is not None:
            add(22, "Relative to intervention, " + label, 100*value/benchmark_sd, "%",
                f"External comparator supplied by user, {benchmark_sd:g} SD")
    add(22, "Palm-weighted population effect", table_b_population_effect_palm(), "SD/°C", "Table 3, column 1, zero effect elsewhere")
    for label, func, source in [
        ("Palm definition, minimum", table_d_min_differential, "A.8"),
        ("Palm definition, maximum", table_d_max_differential, "A.8"),
        ("Up to nine months, minimum", table_e_min_differential_up_to_9_months, "A.3"),
        ("Up to nine months, maximum", table_e_max_differential_up_to_9_months, "A.3"),
        ("One year or more, minimum", table_e_min_differential_1_year_or_more, "A.3"),
        ("One year or more, maximum", table_e_max_differential_1_year_or_more, "A.3"),
    ]:
        add(23, label, func(), "SD/°C", "Table " + source)
    add(23, "Self-employed relative to wage group", table_j_percent_difference_self_employed_vs_wage(), "%", "Table A.1, column 2 divided by column 3, minus one")
    add(24, "Post-cut transport spending change", stat("c", "coeff", 4, 8), "2010 USD", "Table A.4, column 4")
    add(24, "Post-cut transport spending p-value", stat("c", "pval", 4, 8), "p-value", "Table A.4, column 4")
    add(24, "Transport spending change", table_c_percent_change_transport_vehicle_owners(), "%", "Table A.4, coefficient divided by overall mean")
    add(24, "Fuel price increase less spending change", table_c_percent_gap_fuel_price_vs_transport(), "percentage points", "Page 10 policy change less Table A.4 spending change")
    for name, func, pct in [
        ("Palm", table_i_abs_income_loss_palm, table_i_percent_of_mean_income_loss_palm),
        ("Job loss", table_i_abs_income_loss_job_loss, table_i_percent_of_mean_income_loss_job_loss),
    ]:
        add(24, name + ", income loss", func(), "2010 USD", "Table A.10, absolute coefficient")
        add(24, name + ", share of mean income", pct(), "%", "Table A.10, absolute coefficient divided by reported mean")
    add(25, "Sleep lost by urban vehicle owners", table_n_minutes_sleep_lost_vehicle_owners(), "minutes/°C", "Table A.12, column 1, hours times -60")
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["page", "quantity", "value", "unit", "calculation"])
        writer.writerows(rows)
