# Season-out backtest, independent R implementation of python/06_backtest.py.
#
# Reads the three raw NBA shot files, scores them with the 2023-24
# coefficients from R/02_model.R, refits each held-out season, and writes
# the same tables with an _r suffix: out-of-season and own-refit
# calibration, 5-fold game-grouped cross-validated calibration, coefficient
# drift, year-over-year persistence with Fisher intervals and two role
# checks, the clock tables per season, and the 2024-25 play-by-play gate.
# Run: Rscript R/06_backtest.R    (after R/02_model.R)

suppressPackageStartupMessages(library(tidyverse))

root <- normalizePath(file.path(dirname(sub("--file=", "", grep("--file=",
  commandArgs(trailingOnly = FALSE), value = TRUE))), ".."))
source(file.path(root, "R", "functions.R"))
out <- file.path(root, "output")

SEASONS <- c("2023-24" = "shotdetail_2023", "2024-25" = "shotdetail_2024",
             "2025-26" = "shotdetail_2025")
HELD_OUT <- c("2024-25", "2025-26")
MIN_FGA <- 300
MIN_THREES <- 100
CV_FOLDS <- 5
HEAVE_LONG_FT <- 36
BASE_BUCKET <- "37s+"

frames <- map(SEASONS, \(f) read_shots(file.path(root, "data", paste0(f, ".csv"))))
X <- map(frames, design_matrix)
y <- map(frames, "SHOT_MADE_FLAG")
beta23 <- read_csv(file.path(out, "coefficients_r.csv"), show_col_types = FALSE)$coef

log_loss <- function(p, y) {
  p <- pmin(pmax(p, 1e-12), 1 - 1e-12)
  -mean(y * log(p) + (1 - y) * log(1 - p))
}

# ---- 1. transfer: 2023-24 pricing on every season --------------------------
pred23 <- map(names(SEASONS), \(s) predict_make(X[[s]], beta23)) |>
  set_names(names(SEASONS))
cals <- imap(pred23, \(p, s) decile_calibration(p, y[[s]]) |> mutate(season = s))
bind_rows(cals) |> write_csv(file.path(out, "backtest_calibration_r.csv"))

# ---- 2. refits per season; own-refit calibration; drift --------------------
betas <- c(list("2023-24" = beta23),
           map(set_names(HELD_OUT), \(s) logistic_irls(X[[s]], y[[s]])))
own_gap <- imap_dbl(betas, \(b, s) worst_gap(decile_calibration(
  predict_make(X[[s]], b), y[[s]])))

metrics <- tibble(
  season = names(SEASONS),
  held_out = season %in% HELD_OUT,
  n = map_int(frames, nrow),
  actual_make = map_dbl(y, mean),
  pred_make = map_dbl(pred23, mean),
  worst_decile_gap = map_dbl(cals, worst_gap),
  log_loss = map2_dbl(pred23, y, log_loss),
  own_fit_worst_decile_gap = own_gap[season])
write_csv(metrics, file.path(out, "backtest_metrics_r.csv"))

drift <- tibble(term = colnames(X[["2023-24"]]))
for (s in names(SEASONS)) drift[[paste0("coef_", s)]] <- betas[[s]]
for (s in names(SEASONS)) drift[[paste0("shots_", s)]] <- colSums(X[[s]] != 0)
drift |>
  mutate(max_drift = pmax(abs(`coef_2024-25` - `coef_2023-24`),
                          abs(`coef_2025-26` - `coef_2023-24`))) |>
  write_csv(file.path(out, "coefficient_drift_r.csv"))

# ---- 2b. 5-fold game-grouped cross-validated calibration, 2023-24 ----------
gid <- as.numeric(frames[["2023-24"]]$GAME_ID)
games <- sort(unique(gid))
fold <- (match(gid, games) - 1L) %% CV_FOLDS
oof <- numeric(length(gid))
for (k in seq_len(CV_FOLDS) - 1L) {
  tr <- fold != k
  b <- logistic_irls(X[["2023-24"]][tr, , drop = FALSE], y[["2023-24"]][tr])
  oof[!tr] <- predict_make(X[["2023-24"]][!tr, , drop = FALSE], b)
}
decile_calibration(oof, y[["2023-24"]]) |>
  write_csv(file.path(out, "backtest_cv_calibration_r.csv"))

# ---- 3. persistence, with Fisher intervals and two role checks -------------
scored <- imap(frames, \(df, s) price_shots(df, betas[[s]]))
mixes <- map(scored, \(df) df |>
  group_by(PLAYER_ID) |>
  summarise(rim_share = mean(SHOT_ZONE_BASIC == "Restricted Area"),
            three_share = mean(value == 3),
            n_three = sum(value == 3),
            three_xmake = mean(xmake[value == 3]),
            .groups = "drop"))
tables <- imap(scored, \(df, s) player_table(df) |>
  filter(fga >= MIN_FGA) |>
  select(PLAYER_ID, PLAYER_NAME, fga, pps, xpps, making_100) |>
  inner_join(mixes[[s]], by = "PLAYER_ID"))

resid_on_mix <- function(xpps, rim, three) {
  unname(residuals(lm(xpps ~ rim + three)))
}

pairs <- list(c("2023-24", "2024-25"), c("2024-25", "2025-26"))
persistence <- map(pairs, \(p) {
  j <- inner_join(tables[[p[1]]], tables[[p[2]]], by = "PLAYER_ID",
                  suffix = c("", "_2"))
  t3 <- inner_join(filter(mixes[[p[1]]], n_three >= MIN_THREES),
                   filter(mixes[[p[2]]], n_three >= MIN_THREES),
                   by = "PLAYER_ID", suffix = c("", "_2"))
  bind_rows(
    fisher_row(j$xpps, j$xpps_2) |> mutate(metric = "xpps"),
    fisher_row(j$making_100, j$making_100_2) |> mutate(metric = "making_100"),
    fisher_row(j$pps, j$pps_2) |> mutate(metric = "pps"),
    fisher_row(resid_on_mix(j$xpps, j$rim_share, j$three_share),
               resid_on_mix(j$xpps_2, j$rim_share_2, j$three_share_2)) |>
      mutate(metric = "xpps_resid_mix"),
    fisher_row(t3$three_xmake, t3$three_xmake_2) |> mutate(metric = "three_xmake")
  ) |>
    mutate(pair = paste(p[1], "to", p[2]))
}) |>
  bind_rows() |>
  select(pair, metric, r, n, r_lo, r_hi)
write_csv(persistence, file.path(out, "persistence_r.csv"))

# ---- 4. clock tables per season --------------------------------------------
clock <- imap(scored, \(df, s) clock_decomposition(df) |> mutate(season = s))
bind_rows(clock) |> write_csv(file.path(out, "clock_backtest_r.csv"))

imap(scored, \(df, s) {
  c <- clock[[s]]
  b <- filter(c, bucket == BASE_BUCKET)
  long <- df |>
    mutate(bucket = clock_bucket(MINUTES_REMAINING, SECONDS_REMAINING)) |>
    group_by(bucket) |>
    summarise(n_long = sum(SHOT_DISTANCE >= HEAVE_LONG_FT), .groups = "drop")
  c |>
    inner_join(long, by = "bucket") |>
    transmute(season = s, bucket, n, n_long,
              selection_100 = (xpps - b$xpps) * 100,
              execution_step_100 = execution_100 - b$execution_100,
              total_100 = (pps - b$pps) * 100) |>
    arrange(bucket)
}) |>
  bind_rows() |>
  write_csv(file.path(out, "clock_steps_r.csv"))

# ---- gates -------------------------------------------------------------------
gaps <- pbp_gaps(frames[["2024-25"]],
                 pbp_shot_totals(file.path(root, "data", "nbastats_2024.csv")))
tibble(
  check = c("2024-25 FGA matches independent play-by-play (relative)",
            "2024-25 FGM matches independent play-by-play (relative)",
            "2024-25 3PM matches independent play-by-play (relative)",
            "worst OUT-OF-SEASON decile gap (2023-24 model)"),
  value = c(gaps[["fga"]], gaps[["fgm"]], gaps[["fg3m"]],
            max(metrics$worst_decile_gap[metrics$held_out])),
  threshold = c(2e-3, 2e-3, 2e-3, 0.02)) |>
  mutate(passed = value <= threshold) |>
  write_csv(file.path(out, "backtest_validation_r.csv"))

cat("R backtest outputs written\n")
