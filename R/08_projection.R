# Empirical-Bayes projection, independent R implementation of
# python/08_projection.py.
#
# Reads the three raw NBA shot files, measures each season under its own
# model (2023-24 with the coefficients from R/02_model.R, later seasons
# refit), and scores four projections of next season's points per shot:
# the EB rule (diet plus shrunken making), naive carry-forward, diet-only,
# and plain shrinkage of raw PPS toward the league mean (no split).
# Run: Rscript R/08_projection.R    (after R/02_model.R)

suppressPackageStartupMessages(library(tidyverse))

root <- normalizePath(file.path(dirname(sub("--file=", "", grep("--file=",
  commandArgs(trailingOnly = FALSE), value = TRUE))), ".."))
source(file.path(root, "R", "functions.R"))
out <- file.path(root, "output")

SEASONS <- c("2023-24" = "shotdetail_2023", "2024-25" = "shotdetail_2024",
             "2025-26" = "shotdetail_2025")
PAIRS <- list(c("2023-24", "2024-25"), c("2024-25", "2025-26"))
MIN_FGA <- 300

beta23 <- read_csv(file.path(out, "coefficients_r.csv"), show_col_types = FALSE)$coef
tables <- imap(SEASONS, \(f, s) {
  df <- read_shots(file.path(root, "data", paste0(f, ".csv")))
  beta <- if (s == "2023-24") beta23 else
    logistic_irls(design_matrix(df), df$SHOT_MADE_FLAG)
  scored <- price_shots(df, beta)
  pps_se <- scored |>
    group_by(PLAYER_ID) |>
    summarise(pps_se = sd(points) / sqrt(n()), .groups = "drop")
  player_table(scored) |>
    filter(fga >= MIN_FGA) |>
    inner_join(pps_se, by = "PLAYER_ID")
})

results <- map(PAIRS, \(p) {
  pair <- paste(p[1], "to", p[2])
  pool <- tables[[p[1]]]
  hm <- eb_hyper(pool$making_100, pool$making_100_se)
  hp <- eb_hyper(pool$pps, pool$pps_se)
  proj <- pool |>
    inner_join(select(tables[[p[2]]], PLAYER_ID, pps_next = pps), by = "PLAYER_ID") |>
    mutate(pair = pair,
           weight = hm$tau2 / (hm$tau2 + making_100_se^2),
           making_eb = hm$mu + weight * (making_100 - hm$mu),
           proj_pps = xpps + making_eb / 100,
           weight_pps = hp$tau2 / (hp$tau2 + pps_se^2),
           proj_pps_shrink = hp$mu + weight_pps * (pps - hp$mu),
           actual_pps_next = pps_next)
  preds <- list(
    "eb (diet + shrunken making)" = proj$proj_pps,
    "naive carry-forward (raw pps)" = proj$pps,
    "diet-only (xpps + league making)" = proj$xpps + hm$mu / 100,
    "pps shrink (raw pps to league mean, no split)" = proj$proj_pps_shrink)
  metrics <- imap(preds, \(pr, method) tibble(
    pair = pair, method = method,
    mae = mean(abs(pr - proj$actual_pps_next)),
    rmse = sqrt(mean((pr - proj$actual_pps_next)^2)),
    r = cor(pr, proj$actual_pps_next),
    n = nrow(proj))) |>
    bind_rows()
  hyper <- tibble(season = p[1], mu_making_100 = hm$mu, tau2 = hm$tau2,
                  tau = sqrt(hm$tau2), mu_pps = hp$mu, tau_pps = sqrt(hp$tau2),
                  n_pool = nrow(pool))
  list(proj = proj, metrics = metrics, hyper = hyper)
})

map(results, "proj") |>
  bind_rows() |>
  select(PLAYER_ID, PLAYER_NAME, fga, pps, xpps, making_100, making_100_se,
         pps_se, pair, weight, making_eb, proj_pps, weight_pps,
         proj_pps_shrink, actual_pps_next) |>
  write_csv(file.path(out, "projection_r.csv"))
map(results, "metrics") |> bind_rows() |>
  write_csv(file.path(out, "projection_metrics_r.csv"))
map(results, "hyper") |> bind_rows() |>
  write_csv(file.path(out, "projection_hyperparams_r.csv"))

cat("R projection outputs written\n")
