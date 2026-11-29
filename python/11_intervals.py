"""Bootstrap intervals for the headline numbers that have no closed form.

Added after the review of November 28, 2026. Each interval resamples the
unit that matches the dependence in its data:

  clock steps (2023-24)     game-clustered: shots in one game share teams,
                            officials, and score state, so whole games are
                            resampled. Selection, execution, and total steps
                            of each late-clock window against normal play
                            (37 s+), in points per 100 shots. The 2023-24
                            coefficients are held fixed, so model
                            uncertainty is not in these intervals.
  G League gaps             game-clustered, G League games (NBA games for
                            the NBA side of the xPPS difference). The NBA
                            coefficients are held fixed, so model
                            uncertainty is not in these intervals.
  projection gains          player bootstrap, paired: each draw resamples
                            players and recomputes the MAE ratio of two
                            methods on the same players. Hyperparameters
                            (mu, tau) stay at their source-season values.

Six clock steps (selection and execution in three windows) were examined,
so each clock row also carries a Bonferroni-adjusted interval at
1 - 0.05/6. Year-over-year r intervals are analytic (Fisher z) and live in
persistence.csv and wnba_persistence.csv.

Percentile intervals, B = 4,000. R/11_intervals.R computes the same
quantities with its own random draws: point estimates must agree exactly
(1e-6), interval endpoints within 10% of the interval's width
(03_reconcile.py).

Run: python python/11_intervals.py   (after 02, 05, and 08)
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "output"

spec = importlib.util.spec_from_file_location(
    "shotq_model", ROOT / "python" / "02_model.py")
m = importlib.util.module_from_spec(spec)
sys.modules["shotq_model"] = m
spec.loader.exec_module(m)

B = 4000
SEED = 20261128
BASE = "37s+"
WINDOWS = ["00-04s (rush)", "05-24s", "25-36s (2-for-1 window)"]
N_CLOCK_TESTS = 6          # selection and execution in three windows
ADJ = 0.05 / N_CLOCK_TESTS


def prepare(path: Path) -> pl.DataFrame:
    return (pl.read_csv(path, infer_schema_length=0)
            .with_columns(pl.col("SHOT_DISTANCE", "LOC_X", "LOC_Y",
                                 "MINUTES_REMAINING", "SECONDS_REMAINING",
                                 "SHOT_MADE_FLAG").cast(pl.Int64))
            .with_columns(
                value=pl.when(pl.col("SHOT_TYPE") == "3PT Field Goal")
                .then(3).otherwise(2),
                action_family=pl.col("ACTION_TYPE")
                .map_elements(m.action_family, return_dtype=pl.String))
            .with_columns(points=pl.col("SHOT_MADE_FLAG") * pl.col("value")))


def priced(df: pl.DataFrame, beta: np.ndarray) -> pl.DataFrame:
    X, _ = m.design_matrix(df)
    return df.with_columns(xpts=pl.Series(m.predict_make(X, beta))
                           * pl.col("value"))


def per_game(df: pl.DataFrame, keys: list[str]) -> pl.DataFrame:
    """Per-game sums, so a game bootstrap is a weighted sum of rows."""
    return (df.group_by(["GAME_ID", *keys])
            .agg(n=pl.len(), pts=pl.col("points").sum(),
                 xpts=pl.col("xpts").sum()))


def game_draws(n_games: int, rng: np.random.Generator) -> np.ndarray:
    """B x n_games matrix: how often each game appears in each draw."""
    idx = rng.integers(0, n_games, size=(B, n_games))
    counts = np.zeros((B, n_games))
    np.add.at(counts, (np.repeat(np.arange(B), n_games), idx.ravel()), 1)
    return counts


def row(quantity, scope, unit, est, draws, n_units, adjust=False) -> dict:
    lo, hi = np.percentile(draws, [2.5, 97.5])
    out = {"quantity": quantity, "scope": scope, "unit": unit,
           "estimate": float(est), "lo95": float(lo), "hi95": float(hi),
           "lo_adj": None, "hi_adj": None, "adj_level": None,
           "n_units": n_units, "B": B}
    if adjust:
        a_lo, a_hi = np.percentile(draws, [100 * ADJ / 2, 100 * (1 - ADJ / 2)])
        out.update(lo_adj=float(a_lo), hi_adj=float(a_hi),
                   adj_level=float(1 - ADJ))
    return out


def clock_rows(rng: np.random.Generator) -> list[dict]:
    beta = pl.read_csv(OUT / "coefficients.csv")["coef"].to_numpy()
    shots = priced(prepare(DATA / "shotdetail_2023.csv"), beta)
    secs = pl.col("MINUTES_REMAINING") * 60 + pl.col("SECONDS_REMAINING")
    shots = shots.with_columns(
        bucket=pl.when(secs <= 4).then(pl.lit(WINDOWS[0]))
        .when(secs <= 24).then(pl.lit(WINDOWS[1]))
        .when(secs <= 36).then(pl.lit(WINDOWS[2]))
        .otherwise(pl.lit(BASE)))
    g = per_game(shots, ["bucket"])
    games = np.sort(g["GAME_ID"].unique().to_numpy())
    gi = {v: i for i, v in enumerate(games)}
    buckets = [BASE, *WINDOWS]
    # games x buckets arrays of n, points, xpts
    arr = {k: np.zeros((len(games), len(buckets))) for k in ("n", "pts", "xpts")}
    for r in g.iter_rows(named=True):
        i, b = gi[r["GAME_ID"]], buckets.index(r["bucket"])
        for k in arr:
            arr[k][i, b] = r[k]
    W = game_draws(len(games), rng)
    tot = {k: arr[k].sum(axis=0) for k in arr}            # point estimate
    bs = {k: W @ arr[k] for k in arr}                     # B x buckets
    rows = []
    for bi, name in enumerate(buckets[1:], start=1):
        def steps(t):
            pps = t["pts"][..., bi] / t["n"][..., bi]
            xpps = t["xpts"][..., bi] / t["n"][..., bi]
            pps0 = t["pts"][..., 0] / t["n"][..., 0]
            xpps0 = t["xpts"][..., 0] / t["n"][..., 0]
            return {"selection_100": (xpps - xpps0) * 100,
                    "execution_step_100": ((pps - xpps) - (pps0 - xpps0)) * 100,
                    "total_100": (pps - pps0) * 100}
        est, dr = steps(tot), steps(bs)
        for q in ("selection_100", "execution_step_100", "total_100"):
            rows.append(row(f"clock {q}", f"2023-24 {name} vs {BASE}",
                            "game", est[q], dr[q], len(games),
                            adjust=q != "total_100"))
    return rows


def gleague_rows(rng: np.random.Generator) -> list[dict]:
    beta = pl.read_csv(OUT / "coefficients.csv")["coef"].to_numpy()
    gl = priced(prepare(DATA / "gleague_shotdetail_2023.csv"), beta)
    nba = priced(prepare(DATA / "shotdetail_2023.csv"), beta)
    out = {}
    for name, df in (("G League", gl), ("NBA", nba)):
        g = per_game(df, []).sort("GAME_ID")
        a = {k: g[k].to_numpy().astype(float) for k in ("n", "pts", "xpts")}
        W = game_draws(g.height, rng)
        out[name] = (a, W, g.height)
    a, W, ng = out["G League"]
    est_gap = (a["pts"].sum() - a["xpts"].sum()) / a["n"].sum() * 100
    dr_gap = (W @ a["pts"] - W @ a["xpts"]) / (W @ a["n"]) * 100
    an, Wn, nn = out["NBA"]
    est_diff = (a["xpts"].sum() / a["n"].sum()
                - an["xpts"].sum() / an["n"].sum()) * 100
    dr_diff = ((W @ a["xpts"]) / (W @ a["n"])
               - (Wn @ an["xpts"]) / (Wn @ an["n"])) * 100
    return [row("G League execution gap /100", "G League 2023-24, NBA model",
                "game", est_gap, dr_gap, ng),
            row("G League minus NBA xPPS /100", "2023-24, NBA model",
                "game", est_diff, dr_diff, ng + nn)]


def projection_rows(rng: np.random.Generator) -> list[dict]:
    proj = pl.read_csv(OUT / "projection.csv")
    rows = []
    for pair in proj["pair"].unique(maintain_order=True).to_list():
        p = proj.filter(pl.col("pair") == pair)
        a = p["actual_pps_next"].to_numpy()
        err = {"eb": np.abs(p["proj_pps"].to_numpy() - a),
               "naive": np.abs(p["pps"].to_numpy() - a),
               "shrink": np.abs(p["proj_pps_shrink"].to_numpy() - a)}
        n = len(a)
        idx = rng.integers(0, n, size=(B, n))
        for other, label in (("naive", "EB gain vs naive carry-forward"),
                             ("shrink", "EB gain vs raw-PPS shrink")):
            est = 1 - err["eb"].mean() / err[other].mean()
            dr = 1 - err["eb"][idx].mean(axis=1) / err[other][idx].mean(axis=1)
            rows.append(row(label, pair, "player", est, dr, n))
    return rows


def main() -> int:
    rng = np.random.default_rng(SEED)
    rows = clock_rows(rng) + gleague_rows(rng) + projection_rows(rng)
    out = pl.DataFrame(rows, schema_overrides={
        "lo_adj": pl.Float64, "hi_adj": pl.Float64, "adj_level": pl.Float64})
    out.write_csv(OUT / "intervals.csv")
    with pl.Config(fmt_str_lengths=50, tbl_rows=30, tbl_cols=12):
        print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
