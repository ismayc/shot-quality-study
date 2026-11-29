# WNBA extension, independent R implementation of python/07_wnba.py.
#
# Reads the raw WNBA 2024 and 2025 shot files and NBA 2024-25, refits the
# model per WNBA season, and writes the league structure, calibration,
# player table, persistence (with Fisher intervals), and the play-by-play
# gate, each with an _r suffix.
# Run: Rscript R/07_wnba.R

suppressPackageStartupMessages(library(tidyverse))

root <- normalizePath(file.path(dirname(sub("--file=", "", grep("--file=",
  commandArgs(trailingOnly = FALSE), value = TRUE))), ".."))
source(file.path(root, "R", "functions.R"))
out <- file.path(root, "output")

WNBA_SEASONS <- c("2024", "2025")
MIN_FGA_W <- 200

wnba <- map(set_names(WNBA_SEASONS), \(s)
  read_shots(file.path(root, "data", paste0("wnba_shotdetail_", s, ".csv"))))
nba <- read_shots(file.path(root, "data", "shotdetail_2024.csv"))

structure_row <- function(df, league) {
  three <- filter(df, value == 3)
  corner <- filter(three, SHOT_ZONE_BASIC %in% c("Left Corner 3", "Right Corner 3"))
  arc <- filter(three, SHOT_ZONE_BASIC == "Above the Break 3")
  tibble(
    league = league,
    n_shots = nrow(df),
    pps = mean(df$points),
    make = mean(df$SHOT_MADE_FLAG),
    pct_three = mean(df$value == 3),
    pct_rim = mean(df$SHOT_ZONE_BASIC == "Restricted Area"),
    pct_midrange = mean(df$SHOT_ZONE_BASIC == "Mid-Range"),
    rim_make = mean(df$SHOT_MADE_FLAG[df$SHOT_ZONE_BASIC == "Restricted Area"]),
    three_make = mean(three$SHOT_MADE_FLAG),
    corner_share_of_3s = nrow(corner) / nrow(three),
    corner_3_make = mean(corner$SHOT_MADE_FLAG),
    dunks_per_1000 = mean(df$action_family == "dunk") * 1000,
    corner_gap_ft = median(arc$SHOT_DISTANCE) - median(corner$SHOT_DISTANCE))
}

c(list(structure_row(nba, "NBA 2024-25")),
  unname(imap(wnba, \(df, s) structure_row(df, paste("WNBA", s))))) |>
  list_rbind() |>
  write_csv(file.path(out, "wnba_league_structure_r.csv"))

# ---- per-season refits, calibration, player tables -------------------------
scored <- map(wnba, \(df) price_shots(df, logistic_irls(design_matrix(df),
                                                        df$SHOT_MADE_FLAG)))
iwalk(scored, \(df, s)
  decile_calibration(df$xmake, df$SHOT_MADE_FLAG) |>
    mutate(season = s) |>
    write_csv(file.path(out, paste0("wnba_calibration_", s, "_r.csv"))))
tables <- map(scored, \(df) player_table(df) |> filter(fga >= MIN_FGA_W))
write_csv(tables[["2025"]], file.path(out, "wnba_player_table_r.csv"))

# ---- persistence -------------------------------------------------------------
j <- inner_join(tables[["2024"]], tables[["2025"]], by = "PLAYER_ID",
                suffix = c("", "_2"))
map(c("xpps", "making_100", "pps"), \(metric)
  fisher_row(j[[metric]], j[[paste0(metric, "_2")]]) |> mutate(metric = metric)) |>
  bind_rows() |>
  mutate(pair = "WNBA 2024 to 2025") |>
  select(pair, metric, r, n, r_lo, r_hi) |>
  write_csv(file.path(out, "wnba_persistence_r.csv"))

# ---- gates -------------------------------------------------------------------
gaps <- pbp_gaps(wnba[["2024"]],
                 pbp_shot_totals(file.path(root, "data", "wnba_nbastats_2024.csv")))
worst <- max(map_dbl(scored, \(df) worst_gap(decile_calibration(df$xmake,
                                                                df$SHOT_MADE_FLAG))))
tibble(
  check = c("WNBA 2024 FGA matches independent play-by-play (relative)",
            "WNBA 2024 FGM matches independent play-by-play (relative)",
            "WNBA 2024 3PM matches independent play-by-play (relative)",
            "worst WNBA decile calibration gap (own-season fits)"),
  value = c(gaps[["fga"]], gaps[["fgm"]], gaps[["fg3m"]], worst),
  threshold = c(2e-3, 2e-3, 2e-3, 0.02)) |>
  mutate(passed = value <= threshold) |>
  write_csv(file.path(out, "wnba_validation_r.csv"))

cat("R WNBA outputs written\n")
