# Pure functions for the shot-quality model, extracted so both the pipeline
# (02_model.R) and the test suite (../../tests/R) can source them.
#
# Mirrors ../python/02_model.py definition-for-definition: same feature
# names, same column order, same IRLS with the same stabilizer and stopping
# rule, so the two implementations reconcile numerically, not approximately.

DIST_KNOTS <- c(1, 3, 6, 10, 16, 22, 26)
DIST_CAP <- 35
HEAVE_FT <- 30

# family -> keywords; FIRST match wins, so order is part of the definition.
ACTION_FAMILIES <- list(
  putback = c("Tip", "Putback"),
  alley_oop = c("Alley Oop"),
  dunk = c("Dunk"),
  hook = c("Hook"),
  floater = c("Floating"),
  layup = c("Layup"),
  off_dribble = c("Pullup", "Pull-Up", "Step Back"),
  post_jumper = c("Fadeaway", "Turnaround"),
  jumper = character(0)                       # reference level / fallback
)
ZONES <- c("Restricted Area", "In The Paint (Non-RA)", "Above the Break 3",
           "Left Corner 3", "Right Corner 3", "Backcourt")  # ref: Mid-Range
INTERACT_DIST <- c("putback", "hook", "floater", "layup")
MOVE_MODIFIERS <- c("Driving", "Cutting", "Running")
AREAS <- c("Left Side(L)", "Left Side Center(LC)", "Right Side Center(RC)",
           "Right Side(R)", "Back Court(BC)")               # ref: Center(C)

#' First-match action family for a vector of raw ACTION_TYPE strings.
action_family <- function(action_type) {
  out <- rep("jumper", length(action_type))
  undecided <- rep(TRUE, length(action_type))
  for (family in names(ACTION_FAMILIES)) {
    kws <- ACTION_FAMILIES[[family]]
    if (!length(kws)) next
    hit <- rep(FALSE, length(action_type))
    for (k in kws) hit <- hit | grepl(k, action_type, fixed = TRUE)
    out[undecided & hit] <- family
    undecided <- undecided & !hit
  }
  out
}

#' Absolute angle from the straight-on line to the rim, radians in [0, pi].
shot_angle <- function(loc_x, loc_y) atan2(abs(loc_x), loc_y)

#' Deterministic model matrix; column order is part of the contract.
design_matrix <- function(df) {
  n <- nrow(df)
  dist <- pmin(df$SHOT_DISTANCE, DIST_CAP)
  cols <- list(intercept = rep(1, n), dist = dist)
  for (k in DIST_KNOTS) cols[[sprintf("dist_gt%g", k)]] <- pmax(dist - k, 0)
  cols[["heave"]] <- as.numeric(df$SHOT_DISTANCE >= HEAVE_FT)
  cols[["angle"]] <- shot_angle(df$LOC_X, df$LOC_Y)
  for (z in ZONES) {
    nm <- paste0("zone_", gsub("[()]", "", gsub(" ", "_", tolower(z))))
    cols[[nm]] <- as.numeric(df$SHOT_ZONE_BASIC == z)
  }
  fams <- head(names(ACTION_FAMILIES), -1)     # jumper = reference
  for (f in fams) cols[[paste0("act_", f)]] <- as.numeric(df$action_family == f)
  for (f in INTERACT_DIST) {
    cols[[paste0("act_", f, "_x_dist")]] <-
      as.numeric(df$action_family == f) * dist
  }
  for (m in MOVE_MODIFIERS) {
    cols[[paste0("mod_", tolower(m))]] <-
      as.numeric(grepl(m, df$ACTION_TYPE, fixed = TRUE))
  }
  for (a in AREAS) {
    nm <- paste0("area_", gsub(" ", "_", tolower(trimws(sub("\\(.*", "", a)))))
    cols[[nm]] <- as.numeric(df$SHOT_ZONE_AREA == a)
  }
  X <- do.call(cbind, cols)
  colnames(X) <- names(cols)
  X
}

#' Newton/IRLS logistic regression, identical to the Python implementation.
logistic_irls <- function(X, y, ridge = 1e-8, tol = 1e-10, max_iter = 50) {
  beta <- rep(0, ncol(X))
  for (i in seq_len(max_iter)) {
    eta <- as.vector(X %*% beta)
    p <- 1 / (1 + exp(-eta))
    w <- p * (1 - p)
    H <- crossprod(X, X * w) + diag(ridge, ncol(X))
    step <- solve(H, crossprod(X, y - p))
    beta <- beta + as.vector(step)
    if (max(abs(step)) < tol) break
  }
  beta
}

predict_make <- function(X, beta) 1 / (1 + exp(-as.vector(X %*% beta)))

#' Mean predicted vs actual by prediction decile. Rank-based with stable
#' ties (predictions rounded to 10 decimals first, then original row order)
#' so both languages bin identically despite ~1e-14 prediction differences.
decile_calibration <- function(pred, made) {
  n <- length(pred)
  ord <- order(round(pred, 10))               # radix sort: stable
  decile <- integer(n)
  decile[ord] <- ((seq_len(n) - 1L) * 10L) %/% n
  tibble::tibble(decile = decile + 1L, pred = pred, made = made) |>
    dplyr::group_by(decile) |>
    dplyr::summarise(n = dplyr::n(), mean_pred = mean(pred),
                     actual = mean(made), .groups = "drop") |>
    dplyr::arrange(decile)
}

#' Per-player selection (xPPS) vs execution (making per 100), analytic SE.
player_table <- function(df) {
  df |>
    dplyr::group_by(PLAYER_ID, PLAYER_NAME) |>
    # making_sd MUST precede the xpts sum: summarise() evaluates sequentially,
    # so once `xpts = sum(xpts)` runs, `xpts` is a scalar and sd(points - xpts)
    # silently becomes sd(points). The reconcile gate caught exactly this.
    dplyr::summarise(fga = dplyr::n(), pts = sum(points),
                     making_sd = sd(points - xpts), xpts = sum(xpts),
                     .groups = "drop") |>
    dplyr::mutate(pps = pts / fga, xpps = xpts / fga,
                  making_100 = (pts - xpts) / fga * 100,
                  making_100_se = making_sd / sqrt(fga) * 100) |>
    dplyr::select(-making_sd) |>
    dplyr::arrange(dplyr::desc(making_100))
}

#' Seconds-left window of each shot (the clock tables' buckets).
clock_bucket <- function(minutes, seconds) {
  secs <- minutes * 60 + seconds
  dplyr::case_when(
    secs <= 4 ~ "00-04s (rush)",
    secs <= 24 ~ "05-24s",
    secs <= 36 ~ "25-36s (2-for-1 window)",
    TRUE ~ "37s+")
}

#' Selection vs execution by seconds left in the period.
clock_decomposition <- function(df) {
  df |>
    dplyr::mutate(bucket = clock_bucket(MINUTES_REMAINING, SECONDS_REMAINING)) |>
    dplyr::group_by(bucket) |>
    dplyr::summarise(n = dplyr::n(), pps = mean(points), xpps = mean(xpts),
                     .groups = "drop") |>
    dplyr::mutate(execution_100 = (pps - xpps) * 100) |>
    dplyr::arrange(bucket)
}

# ---- helpers for the extension scripts (05 to 08, 11) ----------------------
# Each extension script reads the raw shot files itself, so no R table is
# built from a Python output.

NUMERIC_COLS <- c("SHOT_DISTANCE", "LOC_X", "LOC_Y", "PERIOD",
                  "MINUTES_REMAINING", "SECONDS_REMAINING", "SHOT_MADE_FLAG",
                  "PLAYER_ID")
Z975 <- stats::qnorm(0.975)

#' Read a ShotChartDetail CSV and add value, action family, and points.
read_shots <- function(path) {
  readr::read_csv(path, col_types = readr::cols(.default = "c"),
                  progress = FALSE) |>
    dplyr::mutate(
      dplyr::across(dplyr::any_of(NUMERIC_COLS), as.numeric),
      value = dplyr::if_else(SHOT_TYPE == "3PT Field Goal", 3, 2),
      action_family = action_family(ACTION_TYPE),
      points = SHOT_MADE_FLAG * value)
}

#' Price every shot with the given coefficients: xmake and xpts columns.
price_shots <- function(df, beta) {
  p <- predict_make(design_matrix(df), beta)
  df |> dplyr::mutate(xmake = p, xpts = p * value)
}

#' Worst decile gap of a calibration table.
worst_gap <- function(cal) max(abs(cal$mean_pred - cal$actual))

#' FGA, FGM, and 3PM counted from a season play-by-play file.
pbp_shot_totals <- function(path) {
  pbp <- readr::read_csv(path, col_types = readr::cols(.default = "c"),
                         col_select = c(EVENTMSGTYPE, HOMEDESCRIPTION,
                                        VISITORDESCRIPTION),
                         progress = FALSE) |>
    dplyr::mutate(type = as.integer(EVENTMSGTYPE),
                  three = dplyr::coalesce(stringr::str_detect(HOMEDESCRIPTION, "3PT"), FALSE) |
                    dplyr::coalesce(stringr::str_detect(VISITORDESCRIPTION, "3PT"), FALSE))
  list(fga = sum(pbp$type %in% c(1L, 2L)),
       fgm = sum(pbp$type == 1L, na.rm = TRUE),
       fg3m = sum(pbp$type == 1L & pbp$three, na.rm = TRUE))
}

#' Relative gaps of shot-file totals against play-by-play totals.
pbp_gaps <- function(shots, totals) {
  c(fga = abs(nrow(shots) - totals$fga) / totals$fga,
    fgm = abs(sum(shots$SHOT_MADE_FLAG) - totals$fgm) / totals$fgm,
    fg3m = abs(sum(shots$value == 3 & shots$SHOT_MADE_FLAG == 1) - totals$fg3m) /
      totals$fg3m)
}

#' Pearson r with a Fisher-z 95% interval (unit: player).
fisher_row <- function(a, b) {
  r <- stats::cor(a, b)
  se <- 1 / sqrt(length(a) - 3)
  tibble::tibble(r = r, n = length(a),
                 r_lo = tanh(atanh(r) - Z975 * se),
                 r_hi = tanh(atanh(r) + Z975 * se))
}

#' Normal-normal empirical Bayes hyperparameters by method of moments.
eb_hyper <- function(obs, se) {
  list(mu = mean(obs), tau2 = max(0, stats::var(obs) - mean(se^2)))
}
