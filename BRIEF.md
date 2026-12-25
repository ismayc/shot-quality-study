# Shot-quality model: the same findings for three audiences

## For the front office

Every shot last season has a fair price: a dunk is worth about 1.8 points
before it leaves the hand, a long two about 0.8. Once you price
every shot, player skill splits cleanly in two: **taking good shots** and
**making shots at a rate the shot's location and type don't explain**
(with no defender data, that includes how open the shots were). Those are different
skills with different names on the leaderboards: the make-above-expected list
is Jokić, Curry, Dončić, Durant; the shot-selection list is rim-runners like
Gobert and Gafford. A player's box-score efficiency mixes the two. This
separates them, which matters when you're deciding whether a shooter's cold
season is bad shots or bad shooting.

<!-- gen:fo-clock -->
One tactical read: final-four-second shots aside, the shots taken in the
two-for-one window (every shot with 25 to 36 seconds left in any period)
are priced almost as well as normal play (about
0.8 points per hundred shots lower), but they score about
7 points per hundred fewer, a late-period execution drop shared
with other late-clock shots. The earlier possession-count study reports
a small shot-quality cost for the two-for-one; this model puts almost
none of such a drop in shot price and most of it in execution.
<!-- /gen:fo-clock -->

<!-- gen:fo-projection -->
Two follow-ups matter for player evaluation. Tested on two later seasons
the model never saw, a player's shot **diet** repeats almost perfectly year
to year (r ≈ 0.9) while conversion above expectation only half-repeats
(r ≈ 0.6). Part of the diet number is role and position. So when
projecting a shooter, trust what he takes and regress what he made. That
rule is implemented and scored: the empirical-Bayes projection predicts
next season's scoring efficiency 10% to 11% better than carrying last
season's number forward, but no better than simply pulling last season's
number toward the league average. The split tells you which part to
trust; it does not make the forecast more accurate than that. The WNBA shows the
same ordering on a sample too small to confirm it alone. The WNBA run is
also consistent with shot selection following the rulebook: with no
meaningful corner distance discount there, the corner three (a quarter of
NBA threes) is about half as common.
<!-- /gen:fo-projection -->

## For analytics peers

Logistic xMake on all 218,701 FGA of 2023-24: zone dummies, linear distance
splines (knots 1-26 ft), rim angle, nine deterministic action families,
family×distance interactions for close-range families, on-the-move modifiers,
court-side dummies. Hand-rolled IRLS (ridge 1e-8 stabilizer, |Δβ|<1e-10),
implemented independently in R and Python; coefficients reconcile at ~2e-13.
Deliberately no clock features, so clock effects live in the residual:
final-4s shots lose ~17 xPTS/100 to selection and a further ~22/100 to
execution, the decomposition an eFG proxy can't do. qSQ/qSI lineage
acknowledged; no per-shot defender distance in public data, so
player-specific openness lands in the making term, and the study says so.
Gates: cross-dataset totals vs
the independent pbp feed (≤0.003%), decile calibration ≤0.01, league xPTS
ties out. The reconcile gate caught a dplyr
sequential-summarise masking bug that silently degraded the SE column while
every sum and ranking still matched. <!-- gen:peers-extensions -->
Extensions, each rebuilt
independently in R from the raw shot files and reconciled: season-out
backtest on 2024-25 and 2025-26 (worst OOS decile 0.014, against a 0.02
gate; 0.009 under one game-grouped cross-validation split; coefficients stable; the
clock execution step replicates, the selection step moves in 2025-26 when
the feed drops most end-of-period heaves), skill persistence (selection r
0.91/0.87, making r 0.60/0.59, n=215/207 at 300+ FGA, Fisher intervals that do
not overlap; consistent ordering in the WNBA at n=50, where the intervals
overlap), an empirical-Bayes projection (normal-normal shrinkage of making
with method-of-moments tau; beats naive PPS carry-forward by 11.4%/10.0%
MAE, player-bootstrap intervals 6.5% to 16.0% and 5.5% to 14.0%, but ties a
plain raw-PPS shrinkage baseline: +0.2% and -2.9%, intervals spanning zero),
and WNBA 2024-25 refits with a play-by-play gate, where the near-uniform
arc removes the corner discount and corner share of threes halves vs the
NBA.
<!-- /gen:peers-extensions -->

## For the executive summary (three bullets)

<!-- gen:exec-bullets -->
- Priced every shot of three NBA seasons plus two WNBA seasons and a
  G League season from location and shot type; verified against independent
  data feeds, calibrated within a point at the worst decile in-sample
  (1.4 points out of season, 1.5 in the WNBA, 3.2 for the
  G League transfer), and **backtested on two seasons the model never saw**.
- Shot *selection* and shot *making* are separate, measurable skills, and
  selection repeats year over year more reliably than making (r ≈ 0.9
  vs ≈ 0.6) in the
  NBA; the WNBA is consistent on a small sample. The empirical-Bayes
  projection beats naive carry-forward by 10% to 11% out of sample on two
  season pairs, and a plain regression to the mean does as well.
- End-of-period shots are bad for two separable reasons; shots in the
  2-for-1 window are priced near normal play but score less, like other late-clock
  shots; and where the corner-three distance discount does not exist
  (WNBA), the corner economy vanishes, consistent with the rulebook.
<!-- /gen:exec-bullets -->
