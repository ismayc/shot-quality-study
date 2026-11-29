"""Season-out backtest: the 2023-24 model scored on seasons it never saw.

The core study's stated limitation was "in-sample calibration; a season-out
backtest is the natural extension." This closes it, on TWO held-out seasons
(2024-25 and 2025-26), and asks the three questions a backtest can answer
that a fit cannot:

  1. TRANSFER   — does 2023-24 shot pricing hold on unseen seasons?
                  (out-of-season decile calibration)
  2. STABILITY  — do the coefficients move when refit per season?
  3. PERSISTENCE — which player skills repeat year over year: shot
                  SELECTION (xPPS) or shot MAKING (points above expected)?
                  Each season's making uses its own refit model, so level
                  drift cannot masquerade as skill.

Reuses the core model's functions by import; the design matrix is
data-independent by construction, which is what makes cross-season scoring
valid. R/06_backtest.R rebuilds every table here from the raw shot files,
and 03_reconcile.py compares the two.

Also written here, for the review of November 28, 2026:
  - 5-fold game-grouped cross-validated calibration on 2023-24
    (backtest_cv_calibration.csv), so the in-sample gate can be read
    against an out-of-fold one;
  - each season's own-refit calibration (own_fit_worst_decile_gap);
  - clock steps per season against normal play, with the count of 36+ ft
    shots in each window (clock_steps.csv): 2025-26 records far fewer
    end-of-period heaves, which moves the selection step;
  - Fisher 95% intervals on every year-over-year r, plus two role checks on
    selection: xPPS after removing each season's rim and three-point shares,
    and mean xMake on threes alone (players with 100+ threes both seasons).

Run: python python/06_backtest.py   (after 02_model.py; harvests are cached)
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
FIG = ROOT / "figures"

spec = importlib.util.spec_from_file_location(
    "shotq_model", ROOT / "python" / "02_model.py")
m = importlib.util.module_from_spec(spec)
sys.modules["shotq_model"] = m
spec.loader.exec_module(m)

SEASONS = {"2023-24": "shotdetail_2023", "2024-25": "shotdetail_2024",
           "2025-26": "shotdetail_2025"}
HELD_OUT = ["2024-25", "2025-26"]
MIN_FGA = 300
MIN_THREES = 100          # threes per season for the within-threes check
CV_FOLDS = 5
HEAVE_LONG_FT = 36        # "heave" for the per-season disclosure (SQ-3)
Z975 = 1.959963984540054  # qnorm(0.975), typed once so R and Python agree
BASE_BUCKET = "37s+"


def fisher_ci(r: float, n: int) -> tuple[float, float]:
    """95% interval for a Pearson r by Fisher's z (unit: player)."""
    z, se = np.arctanh(r), 1.0 / np.sqrt(n - 3)
    return float(np.tanh(z - Z975 * se)), float(np.tanh(z + Z975 * se))


def cv_folds(game_ids: pl.Series) -> np.ndarray:
    """Fold of each shot: games sorted by numeric id, fold = rank mod K.
    Deterministic, so R assigns the same folds."""
    g = game_ids.cast(pl.Int64)
    uniq = np.sort(g.unique().to_numpy())
    fold_of = {gid: i % CV_FOLDS for i, gid in enumerate(uniq)}
    return np.array([fold_of[v] for v in g.to_numpy()])


def player_mix(df: pl.DataFrame) -> pl.DataFrame:
    """Per-player diet shares and mean xMake on threes (role checks)."""
    return (df.group_by("PLAYER_ID")
            .agg(rim_share=(pl.col("SHOT_ZONE_BASIC") == "Restricted Area").mean(),
                 three_share=(pl.col("value") == 3).mean(),
                 n_three=(pl.col("value") == 3).sum(),
                 three_xmake=pl.col("xmake").filter(pl.col("value") == 3).mean()))


def resid_on_mix(t: pl.DataFrame) -> np.ndarray:
    """xPPS residual after OLS on rim share and three-point share."""
    A = np.column_stack([np.ones(t.height), t["rim_share"].to_numpy(),
                         t["three_share"].to_numpy()])
    yv = t["xpps"].to_numpy()
    coef, *_ = np.linalg.lstsq(A, yv, rcond=None)
    return yv - A @ coef


def prepare(path: Path) -> pl.DataFrame:
    return (pl.read_csv(path, infer_schema_length=0)
            .with_columns(pl.col("SHOT_DISTANCE", "LOC_X", "LOC_Y", "PERIOD",
                                 "MINUTES_REMAINING", "SECONDS_REMAINING",
                                 "SHOT_MADE_FLAG", "PLAYER_ID").cast(pl.Int64))
            .with_columns(
                value=pl.when(pl.col("SHOT_TYPE") == "3PT Field Goal")
                .then(3).otherwise(2),
                action_family=pl.col("ACTION_TYPE")
                .map_elements(m.action_family, return_dtype=pl.String))
            .with_columns(points=pl.col("SHOT_MADE_FLAG") * pl.col("value")))


def log_loss(pred: np.ndarray, y: np.ndarray) -> float:
    p = np.clip(pred, 1e-12, 1 - 1e-12)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


def main() -> int:
    frames: dict[str, pl.DataFrame] = {}
    X: dict[str, np.ndarray] = {}
    y: dict[str, np.ndarray] = {}
    for season, name in SEASONS.items():
        frames[season] = prepare(DATA / f"{name}.csv")
        X[season], names = m.design_matrix(frames[season])
        y[season] = frames[season]["SHOT_MADE_FLAG"].to_numpy().astype(float)
        print(f"{season}: {frames[season].height:,} shots")

    beta23 = pl.read_csv(OUT / "coefficients.csv")["coef"].to_numpy()

    # ---- 1. transfer: 2023-24 pricing on unseen seasons ---------------------
    rows = []
    cal_frames = []
    for season in SEASONS:
        pred = m.predict_make(X[season], beta23)
        cal = m.decile_calibration(pred, y[season])
        cal_frames.append(cal.with_columns(season=pl.lit(season)))
        rows.append({
            "season": season,
            "held_out": season in HELD_OUT,
            "n": frames[season].height,
            "actual_make": float(y[season].mean()),
            "pred_make": float(pred.mean()),
            "worst_decile_gap": float((cal["mean_pred"] - cal["actual"])
                                      .abs().max()),
            "log_loss": log_loss(pred, y[season]),
        })
    pl.concat(cal_frames).write_csv(OUT / "backtest_calibration.csv")

    # ---- 2. stability: refit per season, compare coefficients ---------------
    betas = {"2023-24": beta23}
    for season in HELD_OUT:
        betas[season] = m.logistic_irls(X[season], y[season])
    # Each season's own refit, gated nowhere before: report its calibration.
    own_gap = {}
    for season in SEASONS:
        cal = m.decile_calibration(m.predict_make(X[season], betas[season]),
                                   y[season])
        own_gap[season] = float((cal["mean_pred"] - cal["actual"]).abs().max())
    metrics = pl.DataFrame(rows).with_columns(
        own_fit_worst_decile_gap=pl.Series([own_gap[s] for s in SEASONS]))
    metrics.write_csv(OUT / "backtest_metrics.csv")
    print(metrics)

    # ---- 2b. 5-fold game-grouped cross-validated calibration, 2023-24 -------
    fold = cv_folds(frames["2023-24"]["GAME_ID"])
    oof = np.empty(len(fold))
    for k in range(CV_FOLDS):
        tr, te = fold != k, fold == k
        b = m.logistic_irls(X["2023-24"][tr], y["2023-24"][tr])
        oof[te] = m.predict_make(X["2023-24"][te], b)
    m.decile_calibration(oof, y["2023-24"]).write_csv(
        OUT / "backtest_cv_calibration.csv")
    # shots_<season>: attempts with a nonzero value in the term's design
    # column, so a large drift can be read against how little data drives it
    drift = pl.DataFrame({
        "term": names,
        **{f"coef_{s}": betas[s] for s in SEASONS},
        **{f"shots_{s}": (X[s] != 0).sum(axis=0) for s in SEASONS},
    }).with_columns(
        max_drift=pl.max_horizontal(
            (pl.col("coef_2024-25") - pl.col("coef_2023-24")).abs(),
            (pl.col("coef_2025-26") - pl.col("coef_2023-24")).abs()))
    drift.write_csv(OUT / "coefficient_drift.csv")

    # ---- 3. persistence: which shot skill repeats? --------------------------
    tables, mixes, scored = {}, {}, {}
    for season in SEASONS:
        pred_own = m.predict_make(X[season], betas[season])
        f = frames[season].with_columns(
            xmake=pl.Series(pred_own),
            xpts=pl.Series(pred_own) * pl.col("value"))
        scored[season] = f
        mixes[season] = player_mix(f)
        tables[season] = (m.player_table(f)
                          .filter(pl.col("fga") >= MIN_FGA)
                          .select("PLAYER_ID", "PLAYER_NAME", "fga", "pps",
                                  "xpps", "making_100")
                          .join(mixes[season], on="PLAYER_ID"))

    pairs = [("2023-24", "2024-25"), ("2024-25", "2025-26")]
    prows = []

    def prow(pair: str, metric: str, a: np.ndarray, b: np.ndarray) -> dict:
        r = float(np.corrcoef(a, b)[0, 1])
        lo, hi = fisher_ci(r, len(a))
        return {"pair": pair, "metric": metric, "r": r, "n": len(a),
                "r_lo": lo, "r_hi": hi}

    for s1, s2 in pairs:
        pair = f"{s1} to {s2}"
        j = tables[s1].join(tables[s2], on="PLAYER_ID", suffix="_2")
        for metric in ["xpps", "making_100", "pps"]:
            prows.append(prow(pair, metric, j[metric].to_numpy(),
                              j[f"{metric}_2"].to_numpy()))
        # Role check 1: xPPS with each season's rim and three shares removed.
        prows.append(prow(pair, "xpps_resid_mix",
                          resid_on_mix(j), resid_on_mix(
                              j.select(xpps="xpps_2", rim_share="rim_share_2",
                                       three_share="three_share_2"))))
        # Role check 2: mean xMake on threes alone, 100+ threes both seasons.
        t3 = (mixes[s1].filter(pl.col("n_three") >= MIN_THREES)
              .join(mixes[s2].filter(pl.col("n_three") >= MIN_THREES),
                    on="PLAYER_ID", suffix="_2"))
        prows.append(prow(pair, "three_xmake", t3["three_xmake"].to_numpy(),
                          t3["three_xmake_2"].to_numpy()))
    persistence = pl.DataFrame(prows)
    persistence.write_csv(OUT / "persistence.csv")
    print(persistence)

    # ---- 4. clock decomposition replication on unseen seasons ---------------
    secs = pl.col("MINUTES_REMAINING") * 60 + pl.col("SECONDS_REMAINING")
    bucket = (pl.when(secs <= 4).then(pl.lit("00-04s (rush)"))
              .when(secs <= 24).then(pl.lit("05-24s"))
              .when(secs <= 36).then(pl.lit("25-36s (2-for-1 window)"))
              .otherwise(pl.lit("37s+")))
    clock_frames, step_frames = [], []
    for season in SEASONS:
        f = scored[season]
        c = m.clock_decomposition(f)
        clock_frames.append(c.with_columns(season=pl.lit(season)))
        heaves = (f.with_columns(bucket=bucket)
                  .group_by("bucket")
                  .agg(n_long=(pl.col("SHOT_DISTANCE") >= HEAVE_LONG_FT).sum()))
        b = c.filter(pl.col("bucket") == BASE_BUCKET).row(0, named=True)
        step_frames.append(
            c.join(heaves, on="bucket")
            .with_columns(
                season=pl.lit(season),
                selection_100=(pl.col("xpps") - b["xpps"]) * 100,
                execution_step_100=pl.col("execution_100") - b["execution_100"],
                total_100=(pl.col("pps") - b["pps"]) * 100)
            .select("season", "bucket", "n", "n_long", "selection_100",
                    "execution_step_100", "total_100")
            .sort("bucket"))
    pl.concat(clock_frames).write_csv(OUT / "clock_backtest.csv")
    pl.concat(step_frames).write_csv(OUT / "clock_steps.csv")

    # ---- gates --------------------------------------------------------------
    totals24 = m.pbp_shot_totals(DATA / "nbastats_2024.csv")
    f24 = frames["2024-25"]
    fga24, fgm24 = f24.height, int(f24["SHOT_MADE_FLAG"].sum())
    fg3m24 = f24.filter((pl.col("value") == 3)
                        & (pl.col("SHOT_MADE_FLAG") == 1)).height
    worst_oos = float(metrics.filter(pl.col("held_out"))
                      ["worst_decile_gap"].max())
    checks = pl.DataFrame({
        "check": [
            "2024-25 FGA matches independent play-by-play (relative)",
            "2024-25 FGM matches independent play-by-play (relative)",
            "2024-25 3PM matches independent play-by-play (relative)",
            "worst OUT-OF-SEASON decile gap (2023-24 model)",
        ],
        "value": [
            abs(fga24 - totals24["fga"]) / totals24["fga"],
            abs(fgm24 - totals24["fgm"]) / totals24["fgm"],
            abs(fg3m24 - totals24["fg3m"]) / totals24["fg3m"],
            worst_oos,
        ],
        "threshold": [2e-3, 2e-3, 2e-3, 0.02],
    }).with_columns(passed=pl.col("value") <= pl.col("threshold"))
    checks.write_csv(OUT / "backtest_validation.csv")
    print(checks)
    print("note: no bulk play-by-play exists yet for 2025-26, so its totals "
          "have no independent cross-check; reported, not gated.")

    # ---- figure: does shot-making repeat? -----------------------------------
    import plotly.graph_objects as go
    j = tables["2023-24"].join(tables["2024-25"], on="PLAYER_ID", suffix="_2")
    fig = go.Figure(go.Scatter(
        x=j["making_100"], y=j["making_100_2"], mode="markers",
        text=j["PLAYER_NAME"],
        hovertemplate="%{text}<br>2023-24 %{x:+.1f}<br>2024-25 %{y:+.1f}"
        "<extra></extra>"))
    r_mk = persistence.filter((pl.col("pair") == "2023-24 to 2024-25")
                              & (pl.col("metric") == "making_100"))["r"][0]
    fig.update_layout(
        title=f"Does shot-making repeat? 2023-24 vs 2024-25 (r = {r_mk:.2f}, "
              f"players with {MIN_FGA}+ FGA both seasons)",
        xaxis_title="2023-24 points above expected /100",
        yaxis_title="2024-25 points above expected /100",
        template="plotly_white")
    fig.write_html(FIG / "fig3_persistence_py.html", include_plotlyjs="cdn")

    ok = bool(checks["passed"].all())
    print("BACKTEST VALIDATION PASSED" if ok else "BACKTEST VALIDATION FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
