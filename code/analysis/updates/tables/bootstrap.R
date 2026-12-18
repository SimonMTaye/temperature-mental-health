# Table A.6. Null-imposed wild cluster bootstrap with district-level Rademacher weights.
# The bootstrap absorbs kecamatan effects and includes the other fixed effects
# as indicators. In column 2 it absorbs person effects instead, since movers
# can appear in different districts across waves.
#
# The specifications follow Table 3. Both implementations drop singletons.

suppressPackageStartupMessages({
  library(fixest)
  library(fwildclusterboot)
  library(nanoparquet)
})

args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(args) == 2L)
ANALYSIS_INPUT <- args[1]
OUTPUT_CSV <- args[2]
CLUSTER <- "kabupaten_full_code"
HEAT <- "tmean_7d"
BOOTSTRAP_DRAWS <- 9999
SEED <- 20261120
CONTROLS <- paste(
  "age + female + edu_yrs_nullable + married + widowed + divorced",
  "+ ethnicity_nullable + religion_nullable"
)
FE <- "month_year + gadm_fullcode"
FE_PANEL <- "month_year + gadm_fullcode + pidlink + ifls5"
# Bootstrap version of the panel model: project out pidlink and enter kecamatan
# and month-year as factor regressors. With person FE, most kecamatan dummies
# are collinear (only cross-wave movers vary), and fwildclusterboot cannot drop
# collinear FE dummies itself; fixest drops them when they are regressors.
# ifls5 is absorbed by month-year (each month-year falls in one wave).
FE_PANEL_BOOT <- "factor(gadm_fullcode) + factor(month_year) | pidlink"

load_analysis_data <- function() {
  df <- as.data.frame(read_parquet(ANALYSIS_INPUT))
  for (key in c("ethnicity_nullable", "religion_nullable")) df[[key]] <- as.factor(df[[key]])
  df$ifls5 <- as.integer(df$wave == "IFLS5")
  # Single month-by-year FE column (pyfixest's month*year); fwildclusterboot
  # cannot parse fixest's month^year syntax.
  df$month_year <- paste(df$year, df$month, sep = "-")
  # fwildclusterboot evaluates the FE part of the formula as R arithmetic when
  # building its model frame, which errors on character columns. Integer codes
  # avoid that; fixest treats FE variables as categories either way.
  for (fe in c("month_year", "gadm_fullcode", "pidlink")) {
    df[[fe]] <- as.integer(factor(df[[fe]]))
  }
  df
}

# All models include kecamatan and month-year effects. Column 2 also
# includes person effects.
triple_diff <- function(group, post) {
  sprintf("cesd_z ~ %s * %s * %s + %s | %s", group, post, HEAT, CONTROLS, FE)
}

triple_diff_panel <- function(group, post, fe = FE_PANEL) {
  sprintf(
    "cesd_z ~ %3$s + %1$s:%2$s:%3$s + %1$s:%3$s + %2$s:%3$s + %1$s:%2$s + %4$s %5$s %6$s",
    group, post, HEAT, CONTROLS, if (fe == FE_PANEL) "|" else "+", fe
  )
}

table_b_specs <- function(df) {
  wave5 <- df[df$ifls5 == 1, ]
  list(
    list(label = "Palm Shock", data = df, projected_fe = "gadm_fullcode",
         formula = triple_diff("palm_farmer_hh_ifls4", "ifls5"),
         param = "palm_farmer_hh_ifls4:ifls5:tmean_7d"),
    list(label = "\\shortstack{Palm Shock\\\\Panel}", data = df, projected_fe = "pidlink",
         formula = triple_diff_panel("palm_farmer_hh_ifls4", "ifls5"),
         boot_formula = triple_diff_panel("palm_farmer_hh_ifls4", "ifls5", FE_PANEL_BOOT),
         param = "palm_farmer_hh_ifls4:ifls5:tmean_7d"),
    list(label = "\\shortstack{Palm Shock\\\\Price Drop}", data = df, projected_fe = "gadm_fullcode",
         formula = triple_diff("palm_price_gap_z", "ifls5"),
         param = "palm_price_gap_z:ifls5:tmean_7d"),
    list(label = "Urban Vehicle Owners", data = wave5, projected_fe = "gadm_fullcode",
         formula = triple_diff("urban_vehicle_hh_ifls4", "post_subsidy"),
         param = "urban_vehicle_hh_ifls4:post_subsidy:tmean_7d"),
    list(label = "\\shortstack{Urban Vehicle Owners\\\\No Cash Transfer}", data = wave5,
         projected_fe = "gadm_fullcode",
         formula = triple_diff("urban_vehicle_transfer_nonrecipient_ifls4", "post_subsidy"),
         param = "urban_vehicle_transfer_nonrecipient_ifls4:post_subsidy:tmean_7d"),
    list(label = "\\shortstack{Urban Vehicle Owners\\\\Cash Transfer}", data = wave5,
         projected_fe = "gadm_fullcode",
         formula = triple_diff("urban_vehicle_transfer_recipient_ifls4", "post_subsidy"),
         param = "urban_vehicle_transfer_recipient_ifls4:post_subsidy:tmean_7d"),
    list(label = "Job Loss", data = df, projected_fe = "gadm_fullcode",
         formula = sprintf("cesd_z ~ job_loss_180d * %s + %s | %s", HEAT, CONTROLS, FE),
         param = "job_loss_180d:tmean_7d")
  )
}

# fixest may reorder the parts of an interaction name (a:b:c -> c:a:b).
coefficient_name <- function(fit, param) {
  parts <- function(name) sort(strsplit(name, ":", fixed = TRUE)[[1]])
  matches <- Filter(function(name) identical(parts(name), parts(param)), names(coef(fit)))
  stopifnot(length(matches) == 1)
  matches
}

# Refit on the Table 3 estimation sample after excluding missing values and
# singletons. The bootstrap specification must reproduce the original
# interaction coefficient, including in the model with person effects.
fit_models <- function(spec) {
  table_b <- feols(as.formula(spec$formula), data = spec$data, fixef.rm = "singleton",
                   cluster = CLUSTER, notes = FALSE, warn = FALSE)
  estimation_sample <<- spec$data[obs(table_b), ]
  boot_formula <- if (is.null(spec$boot_formula)) spec$formula else spec$boot_formula
  boot <- feols(as.formula(boot_formula), data = estimation_sample, cluster = CLUSTER,
                notes = FALSE, warn = FALSE)
  table_b_term <- coefficient_name(table_b, spec$param)
  boot_term <- coefficient_name(boot, spec$param)
  stopifnot(isTRUE(all.equal(coef(boot)[[boot_term]], coef(table_b)[[table_b_term]],
                             tolerance = 1e-6)))
  list(table_b = table_b, table_b_term = table_b_term, boot = boot, boot_term = boot_term)
}

bootstrap_column <- function(spec) {
  models <- fit_models(spec)
  set.seed(SEED)
  dqrng::dqset.seed(SEED)
  boot <- boottest(
    models$boot,
    param = models$boot_term,
    clustid = CLUSTER,
    fe = spec$projected_fe,
    B = BOOTSTRAP_DRAWS,
    type = "rademacher",
    conf_int = TRUE,
    impose_null = TRUE
  )
  ci <- confint(boot)
  term <- models$table_b_term
  data.frame(
    label = spec$label,
    b = unname(coef(models$table_b)[term]),
    se = unname(se(models$table_b)[term]),
    p = unname(pvalue(models$table_b)[term]),
    wcb_p = pval(boot),
    wcb_ci_low = ci[1],
    wcb_ci_high = ci[2],
    n = nobs(models$table_b),
    clusters = length(unique(estimation_sample[[CLUSTER]]))
  )
}


specs <- table_b_specs(load_analysis_data())
results <- do.call(rbind, lapply(seq_along(specs), function(i) {
  message("Table A.6, bootstrap column ", i, " of ", length(specs))
  cbind(column = i, bootstrap_column(specs[[i]]))
}))
write.csv(results, OUTPUT_CSV, row.names = FALSE)
