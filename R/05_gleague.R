# G League extension, independent R implementation of python/05_gleague.py.
#
# Prices every 2023-24 G League shot with the NBA 2023-24 coefficients from
# R/02_model.R (not refit), then compares the leagues on identical shot
# definitions. Exploratory and ungated, as on the Python side.
# Run: Rscript R/05_gleague.R    (after R/02_model.R)

suppressPackageStartupMessages(library(tidyverse))

root <- normalizePath(file.path(dirname(sub("--file=", "", grep("--file=",
  commandArgs(trailingOnly = FALSE), value = TRUE))), ".."))
source(file.path(root, "R", "functions.R"))
out <- file.path(root, "output")

beta <- read_csv(file.path(out, "coefficients_r.csv"), show_col_types = FALSE)$coef
nba <- read_shots(file.path(root, "data", "shotdetail_2023.csv")) |> price_shots(beta)
gl <- read_shots(file.path(root, "data", "gleague_shotdetail_2023.csv")) |>
  price_shots(beta)

league_row <- function(df, name) {
  df |>
    summarise(league = name, n_shots = n(), pps = mean(points),
              xpps_nba_model = mean(xpts), pct_three = mean(value == 3),
              pct_rim = mean(SHOT_ZONE_BASIC == "Restricted Area"),
              pct_off_dribble = mean(action_family == "off_dribble"),
              pct_jump_shot = mean(ACTION_TYPE == "Jump Shot"))
}

bind_rows(league_row(nba, "NBA"), league_row(gl, "G League")) |>
  mutate(execution_gap_100 = (pps - xpps_nba_model) * 100) |>
  write_csv(file.path(out, "gleague_comparison_r.csv"))

cal <- decile_calibration(gl$xmake, gl$SHOT_MADE_FLAG)
write_csv(cal, file.path(out, "gleague_calibration_r.csv"))
cat(sprintf("NBA-model-on-G-League worst decile gap: %.3f\n", worst_gap(cal)))
