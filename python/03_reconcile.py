"""Verify the R and Python shot-quality implementations agree.

Same discipline as the other studies: two independent implementations of the
same definitions, compared numerically, non-zero exit on mismatch so this can
gate a commit. The model is deterministic in both languages (same IRLS, same
stopping rule), so coefficients are compared to 1e-6, not "directionally".

Coverage (since November 28, 2026): every table the README, story page, and
BRIEF quote. Each R script reads the raw shot files itself (R/02, 05, 06,
07, 08, 11), never a Python output.

  - deterministic tables (model, calibration, player tables, clock tables,
    backtest, cross-validation, drift, persistence with Fisher intervals,
    G League, WNBA, projection, validation gates): every numeric column
    within 1e-6 absolute;
  - bootstrap intervals (intervals.csv): the two languages draw different
    random resamples, so point estimates must agree within 1e-6 and each
    interval endpoint within 10% of the Python interval's width.

Not covered: output/source_check.csv and source_disagreements.csv
(09_check_sources.py), a data-integrity join of the shot file against the
play-by-play feed, which is Python only.

Run:  python python/03_reconcile.py   (after the Python and R pipelines)
"""
from __future__ import annotations

import sys
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output"
TOL = 1e-6
INTERVAL_WIDTH_SHARE = 0.10

# (python file, join keys, numeric cols); the R file is <stem>_r.csv
TABLES = [
    ("coefficients.csv", ["term"], ["coef"]),
    ("calibration.csv", ["decile"], ["n", "mean_pred", "actual"]),
    ("player_table.csv", ["PLAYER_ID"],
     ["fga", "pts", "xpts", "pps", "xpps", "making_100", "making_100_se"]),
    ("clock_decomposition.csv", ["bucket"],
     ["n", "pps", "xpps", "execution_100"]),
    ("shot_prices.csv", ["shot"], ["n", "xpts"]),
    ("validation.csv", ["check"], ["value", "threshold"]),
    # 05 G League
    ("gleague_comparison.csv", ["league"],
     ["n_shots", "pps", "xpps_nba_model", "pct_three", "pct_rim",
      "pct_off_dribble", "pct_jump_shot", "execution_gap_100"]),
    ("gleague_calibration.csv", ["decile"], ["n", "mean_pred", "actual"]),
    # 06 backtest
    ("backtest_metrics.csv", ["season"],
     ["n", "actual_make", "pred_make", "worst_decile_gap", "log_loss",
      "own_fit_worst_decile_gap"]),
    ("backtest_calibration.csv", ["season", "decile"],
     ["n", "mean_pred", "actual"]),
    ("backtest_cv_calibration.csv", ["decile"], ["n", "mean_pred", "actual"]),
    ("coefficient_drift.csv", ["term"],
     ["coef_2023-24", "coef_2024-25", "coef_2025-26", "shots_2023-24",
      "shots_2024-25", "shots_2025-26", "max_drift"]),
    ("persistence.csv", ["pair", "metric"], ["r", "n", "r_lo", "r_hi"]),
    ("clock_backtest.csv", ["season", "bucket"],
     ["n", "pps", "xpps", "execution_100"]),
    ("clock_steps.csv", ["season", "bucket"],
     ["n", "n_long", "selection_100", "execution_step_100", "total_100"]),
    ("backtest_validation.csv", ["check"], ["value", "threshold"]),
    # 07 WNBA
    ("wnba_league_structure.csv", ["league"],
     ["n_shots", "pps", "make", "pct_three", "pct_rim", "pct_midrange",
      "rim_make", "three_make", "corner_share_of_3s", "corner_3_make",
      "dunks_per_1000", "corner_gap_ft"]),
    ("wnba_calibration_2024.csv", ["decile"], ["n", "mean_pred", "actual"]),
    ("wnba_calibration_2025.csv", ["decile"], ["n", "mean_pred", "actual"]),
    ("wnba_player_table.csv", ["PLAYER_ID"],
     ["fga", "pts", "xpts", "pps", "xpps", "making_100", "making_100_se"]),
    ("wnba_persistence.csv", ["pair", "metric"], ["r", "n", "r_lo", "r_hi"]),
    ("wnba_validation.csv", ["check"], ["value", "threshold"]),
    # 08 projection
    ("projection.csv", ["pair", "PLAYER_ID"],
     ["fga", "pps", "xpps", "making_100", "making_100_se", "pps_se",
      "weight", "making_eb", "proj_pps", "weight_pps", "proj_pps_shrink",
      "actual_pps_next"]),
    ("projection_metrics.csv", ["pair", "method"], ["mae", "rmse", "r", "n"]),
    ("projection_hyperparams.csv", ["season"],
     ["mu_making_100", "tau2", "tau", "mu_pps", "tau_pps", "n_pool"]),
]


def r_name(py_name: str) -> str:
    return py_name.replace(".csv", "_r.csv")


def load_pair(py_name: str, keys: list[str]) -> tuple[pl.DataFrame, pl.DataFrame,
                                                      pl.DataFrame]:
    py = pl.read_csv(OUT / py_name, null_values=["NA", ""])
    r = pl.read_csv(OUT / r_name(py_name), null_values=["NA", ""])
    # Key columns may be typed differently (a season "2024" read as int).
    py = py.with_columns(pl.col(keys).cast(pl.String))
    r = r.with_columns(pl.col(keys).cast(pl.String))
    return py, r, py.join(r, on=keys, how="full", suffix="_r", coalesce=True)


def compare(py_name: str, keys: list[str], cols: list[str]) -> tuple[bool, str]:
    py, r, merged = load_pair(py_name, keys)
    if merged.height != py.height or py.height != r.height:
        return False, (f"row counts differ: py={py.height} r={r.height} "
                       f"joined={merged.height}")
    worst = 0.0
    for c in cols:
        a, b = merged[c].cast(pl.Float64), merged[f"{c}_r"].cast(pl.Float64)
        # Nulls must agree (e.g. SE undefined for 1-FGA players in BOTH
        # languages); then compare where defined.
        if (a.is_null() != b.is_null()).any():
            return False, f"column {c}: null pattern differs"
        d = (a - b).abs().max()
        worst = max(worst, 0.0 if d is None else d)
    return worst <= TOL, f"{py.height} rows, max abs diff {worst:.2e}"


def compare_intervals() -> tuple[bool, str]:
    keys = ["quantity", "scope"]
    py, r, merged = load_pair("intervals.csv", keys)
    if merged.height != py.height or py.height != r.height:
        return False, f"row counts differ: py={py.height} r={r.height}"
    est = float((merged["estimate"] - merged["estimate_r"]).abs().max())
    if est > TOL:
        return False, f"point estimates differ by {est:.2e}"
    worst_share = 0.0
    for lo, hi in (("lo95", "hi95"), ("lo_adj", "hi_adj")):
        width = (merged[hi] - merged[lo]).abs()
        for c in (lo, hi):
            a, b = merged[c], merged[f"{c}_r"]
            if (a.is_null() != b.is_null()).any():
                return False, f"column {c}: null pattern differs"
            share = ((a - b).abs() / width).max()
            worst_share = max(worst_share, 0.0 if share is None else share)
    ok = worst_share <= INTERVAL_WIDTH_SHARE
    return ok, (f"{py.height} rows, estimates max abs diff {est:.2e}, "
                f"endpoints max {worst_share:.1%} of interval width "
                f"(limit {INTERVAL_WIDTH_SHARE:.0%})")


def main() -> int:
    print("Reconciling R and Python shot-quality implementations\n")
    all_ok = True
    for py_name, keys, cols in TABLES:
        ok, msg = compare(py_name, keys, cols)
        all_ok &= ok
        print(f"  {'PASS' if ok else 'FAIL'}  {py_name:30s} {msg}")
    ok, msg = compare_intervals()
    all_ok &= ok
    print(f"  {'PASS' if ok else 'FAIL'}  {'intervals.csv':30s} {msg}")
    print(f"\n{len(TABLES) + 1} tables compared")
    print("ALL CHECKS PASS" if all_ok else "MISMATCHES FOUND")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
