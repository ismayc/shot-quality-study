# Bootstrap intervals, independent R implementation of python/11_intervals.py.
#
# Same quantities, same resampling units (games for the clock steps and the
# G League gaps, players for the projection gains), same B, its own random
# draws. Point estimates must match Python exactly; interval endpoints
# within 10% of the interval's width (03_reconcile.py).
# Run: Rscript R/11_intervals.R    (after R/02_model.R and R/08_projection.R)

suppressPackageStartupMessages(library(tidyverse))

root <- normalizePath(file.path(dirname(sub("--file=", "", grep("--file=",
  commandArgs(trailingOnly = FALSE), value = TRUE))), ".."))
source(file.path(root, "R", "functions.R"))
out <- file.path(root, "output")

B <- 4000
set.seed(20261128)
BASE <- "37s+"
WINDOWS <- c("00-04s (rush)", "05-24s", "25-36s (2-for-1 window)")
N_CLOCK_TESTS <- 6
ADJ <- 0.05 / N_CLOCK_TESTS

beta <- read_csv(file.path(out, "coefficients_r.csv"), show_col_types = FALSE)$coef

#' B x G matrix of how often each of G games appears in each draw.
game_draws <- function(G) {
  t(vapply(seq_len(B), \(b) tabulate(sample.int(G, G, replace = TRUE), G),
           numeric(G)))
}

interval_row <- function(quantity, scope, unit, est, draws, n_units,
                         adjust = FALSE) {
  q <- quantile(draws, c(0.025, 0.975), names = FALSE)
  qa <- if (adjust) quantile(draws, c(ADJ / 2, 1 - ADJ / 2), names = FALSE) else
    c(NA_real_, NA_real_)
  tibble(quantity = quantity, scope = scope, unit = unit, estimate = est,
         lo95 = q[1], hi95 = q[2], lo_adj = qa[1], hi_adj = qa[2],
         adj_level = if (adjust) 1 - ADJ else NA_real_,
         n_units = n_units, B = B)
}

# ---- clock steps, 2023-24, game-clustered ------------------------------------
nba <- read_shots(file.path(root, "data", "shotdetail_2023.csv")) |>
  price_shots(beta) |>
  mutate(bucket = clock_bucket(MINUTES_REMAINING, SECONDS_REMAINING))
buckets <- c(BASE, WINDOWS)
per_game <- nba |>
  group_by(GAME_ID, bucket) |>
  summarise(n = n(), pts = sum(points), xpts = sum(xpts), .groups = "drop") |>
  mutate(GAME_ID = as.numeric(GAME_ID))
games <- sort(unique(per_game$GAME_ID))
as_matrix <- function(col) {
  m <- matrix(0, length(games), length(buckets))
  m[cbind(match(per_game$GAME_ID, games), match(per_game$bucket, buckets))] <-
    per_game[[col]]
  m
}
arr <- map(c(n = "n", pts = "pts", xpts = "xpts"), as_matrix)
W <- game_draws(length(games))
tot <- map(arr, \(m) matrix(colSums(m), nrow = 1))
bs <- map(arr, \(m) W %*% m)

steps <- function(t, k) {
  pps <- t$pts[, k] / t$n[, k]
  xpps <- t$xpts[, k] / t$n[, k]
  pps0 <- t$pts[, 1] / t$n[, 1]
  xpps0 <- t$xpts[, 1] / t$n[, 1]
  list(selection_100 = (xpps - xpps0) * 100,
       execution_step_100 = ((pps - xpps) - (pps0 - xpps0)) * 100,
       total_100 = (pps - pps0) * 100)
}
clock_rows <- map(seq_along(WINDOWS) + 1, \(k) {
  est <- steps(tot, k)
  dr <- steps(bs, k)
  map(names(est), \(q) interval_row(
    paste("clock", q), paste("2023-24", buckets[k], "vs", BASE), "game",
    est[[q]], dr[[q]], length(games), adjust = q != "total_100")) |>
    bind_rows()
}) |>
  bind_rows()

# ---- G League gaps, game-clustered -------------------------------------------
game_sums <- function(df) df |>
  group_by(GAME_ID) |>
  summarise(n = n(), pts = sum(points), xpts = sum(xpts), .groups = "drop") |>
  arrange(as.numeric(GAME_ID))
gl <- read_shots(file.path(root, "data", "gleague_shotdetail_2023.csv")) |>
  price_shots(beta) |>
  game_sums()
ng <- game_sums(nba)
Wg <- game_draws(nrow(gl))
Wn <- game_draws(nrow(ng))
gl_rows <- bind_rows(
  interval_row("G League execution gap /100", "G League 2023-24, NBA model", "game",
               (sum(gl$pts) - sum(gl$xpts)) / sum(gl$n) * 100,
               as.vector((Wg %*% gl$pts - Wg %*% gl$xpts) / (Wg %*% gl$n) * 100),
               nrow(gl)),
  interval_row("G League minus NBA xPPS /100", "2023-24, NBA model", "game",
               (sum(gl$xpts) / sum(gl$n) - sum(ng$xpts) / sum(ng$n)) * 100,
               as.vector((Wg %*% gl$xpts) / (Wg %*% gl$n) -
                           (Wn %*% ng$xpts) / (Wn %*% ng$n)) * 100,
               nrow(gl) + nrow(ng)))

# ---- projection gains, player bootstrap (paired) -----------------------------
proj <- read_csv(file.path(out, "projection_r.csv"), show_col_types = FALSE)
proj_rows <- proj |>
  group_split(pair, .keep = TRUE) |>
  map(\(p) {
    a <- p$actual_pps_next
    err <- list(eb = abs(p$proj_pps - a), naive = abs(p$pps - a),
                shrink = abs(p$proj_pps_shrink - a))
    n <- length(a)
    idx <- matrix(sample.int(n, n * B, replace = TRUE), nrow = B)
    map2(c("naive", "shrink"),
         c("EB gain vs naive carry-forward", "EB gain vs raw-PPS shrink"),
         \(other, label) interval_row(
           label, p$pair[1], "player",
           1 - mean(err$eb) / mean(err[[other]]),
           1 - rowMeans(matrix(err$eb[idx], nrow = B)) /
             rowMeans(matrix(err[[other]][idx], nrow = B)),
           n)) |>
      bind_rows()
  }) |>
  bind_rows()

bind_rows(clock_rows, gl_rows, proj_rows) |>
  write_csv(file.path(out, "intervals_r.csv"), na = "")
cat("R interval outputs written\n")
