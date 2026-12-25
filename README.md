# Shot quality: an xMake / xPTS model for every 2023-24 shot

**Question.** What should each shot have been worth? And once every shot is
priced, which players are good because of the shots they *take* (selection)
versus the shots they *make* (execution)?

This is the public-data descendant of the qSQ/qSI idea (Chang et al., Sloan
2014): team versions price shots with defender distance from tracking data;
the public per-shot feed caps out at location + shot type, and this study
is explicit about what that leaves inside its <abbr title="Actual minus expected points per 100 shots: conversion above or below what the shot diet itself explains. Positive means making shots the model prices as hard.">shot-making</abbr> number.

<!-- terms -->
> **Terms used in this analysis.** Dotted-underlined terms anywhere below repeat these definitions on hover ([full glossary](https://github.com/ismayc/basketball-data-science/blob/main/docs/glossary.md)).
>
> - **PPS**: Points per shot: total points on field-goal attempts divided by attempts. Free throws excluded.
> - **xPPS**: Expected points per shot - the model's fair price of a shot diet: what an average shooter would score on the same attempts, judged from location and shot type alone, before knowing what went in.
> - **xPTS**: Expected points: the modeled make probability times the shot's point value, summed over attempts.
> - **xMake**: The model's probability that a given shot goes in, estimated from location and shot type; the per-shot building block behind xPPS and xPTS.
> - **shot-making**: Actual minus expected points per 100 shots: conversion above or below what the shot diet itself explains. Positive means making shots the model prices as hard.
> - **FGA**: Field-goal attempts.
> - **eFG%**: Effective field-goal percentage: field-goal percentage with made threes counted 1.5x, putting twos and threes on one points scale.
> - **2-for-1**: Shooting early with 25-36 seconds left in a period so your team gets two possessions to the opponent's one before the buzzer.
> - **rush**: Shots in the final four seconds of a period - the desperation window where both shot selection and execution collapse.
> - **decile calibration**: Split shots into ten bins by predicted make probability and compare predicted vs actual rates per bin; the reported number is the worst bin's gap.
> - **IRLS**: Iteratively reweighted least squares - the standard algorithm for fitting a logistic regression.
> - **empirical Bayes**: Estimate the spread of true skill across the league from the data, then pull each individual's noisy estimate toward the league mean in proportion to its noise.
> - **shrinkage weight**: The fraction of an observed number that survives empirical-Bayes regression: 1 means fully trusted, 0 means replaced by the league mean.
> - **tau**: The estimated spread of true, noise-free skill across players (per 100 shots here); the knob that sets how hard empirical Bayes shrinks.
> - **MAE**: Mean absolute error.
> - **corner three**: A three-pointer from the corner, where the NBA line is about 1.75 ft closer than the arc (22 ft vs 23 ft 9 in) - the geometry discount that makes it the cheapest three.
<!-- /terms -->

## Data

| Source | What | Size |
|---|---|---|
| [shufinskiy/nba_data](https://github.com/shufinskiy/nba_data) `shotdetail_2023` | every ShotChartDetail row of 2023-24: x/y location, zone, action type, clock, make/miss | 218,701 shots |
| `../lineup-valuation-study/data/pbp_bulk/nbastats_2023.csv` (sibling checkout) | independent play-by-play feed | cross-dataset validation only |
| `../playbyplay-study/data/raw_pbp/` (sibling checkout) | `PlayByPlayV3` field-goal events, NBA 2023-24 to 2025-26 and WNBA 2024 and 2025 | per-shot source check only |

One bulk download (`python/01_harvest_shots.py`), no per-game API calls.

## Model

Logistic regression fit by hand-rolled <abbr title="Iteratively reweighted least squares - the standard algorithm for fitting a logistic regression.">IRLS</abbr>: identical algorithm, stopping
rule, and stabilizer in both languages, so R and Python coefficients
reconcile to ~1e-13 rather than "approximately". Features: shot-zone dummies,
linear distance splines (knots 1/3/6/10/16/22/26 ft), rim angle, heave flag,
nine deterministic action families, family-specific distance slopes for
close-range families, driving/cutting/running modifiers, and court-side
dummies. **No clock features**, deliberately, so end-of-period effects can
be read off the residuals instead of being absorbed by the model.

Per shot: `xMake` = P(make), `xPTS = xMake x shot value`. Per player:
`xPPS` (selection) and actual-minus-expected points per 100 shots
(<abbr title="Actual minus expected points per 100 shots: conversion above or below what the shot diet itself explains. Positive means making shots the model prices as hard.">shot-making</abbr>), with analytic SEs. <abbr title="Actual minus expected points per 100 shots: conversion above or below what the shot diet itself explains. Positive means making shots the model prices as hard.">Shot-making</abbr> is everything the
location-and-type price does not see: shooter skill, and also how open a
player's shots were, since there are no defender positions per shot.

## Pipeline

```
python/01_harvest_shots.py   bulk download (idempotent)
python/02_model.py           features, IRLS fit, tables, gates, figures
python/05_gleague.py         exploratory: the NBA model on 94k G League shots
python/06_backtest.py        season-out backtest on 2024-25 and 2025-26,
                             cross-validated calibration, clock steps per
                             season, skill persistence with Fisher intervals
python/07_wnba.py            the identical pipeline refit on WNBA 2024/2025
                             (archive reaches 1997); corner-economy finding
python/08_projection.py      empirical-Bayes projection against naive,
                             diet-only, and raw-PPS-shrink baselines
python/11_intervals.py       bootstrap intervals: game-clustered clock steps
                             and G League gaps, player-bootstrap EB gains
R/02_model.R ... R/11_intervals.R
                             independent R/tidyverse implementation of 02,
                             05, 06, 07, 08, and 11, each reading the raw
                             shot files, never a Python output
python/03_reconcile.py       R vs Python, 26 tables: deterministic columns to
                             1e-6 (observed ~1e-12); bootstrap estimates to
                             1e-6 and interval endpoints within 10% of the
                             interval width (different random draws);
                             non-zero exit on any mismatch
python/04_findings.py        regenerates the Findings section below and the
                             gen: regions of docs/story.md and BRIEF.md
python/09_check_sources.py   every shot joined to the play-by-play's own shot
                             event; gates on agreement, lists every
                             disagreement (Python only: a data check)
python/10_diagrams.py        explainer diagrams from committed outputs
```

`01_harvest_shots.py` takes dataset names (`shotdetail_2024`,
`wnba_shotdetail_2025`, ...), so any season or league in the shufinskiy
archive is one argument away.

Validation gates (in `output/validation.csv`): attempt/make/3PM totals match
the independent play-by-play feed to 0.2%; <abbr title="Split shots into ten bins by predicted make probability and compare predicted vs actual rates per bin; the reported number is the worst bin's gap.">decile calibration</abbr> within 0.01;
league mean <abbr title="Expected points: the modeled make probability times the shot's point value, summed over attempts.">xPTS</abbr> ties out against actual points.

**Per-shot source check** (`python/09_check_sources.py`, added October 19,
2026). The reconcile gate compares two implementations reading the same
file, so it cannot see an error in the file itself. This check joins every
shot in five league-seasons to the matching field-goal event in the
`PlayByPlayV3` feed (by game and event number) and requires the two feeds to
cover the same games, to agree on make/miss, shot value, and period for
every matched shot, and to agree on player, court location, and clock for
nearly all of them. Per-season results are in `output/source_check.csv`, and
every disagreeing or unmatched shot is listed in
`output/source_disagreements.csv`. Limits: the two feeds share the NBA's
tracking coordinates, so location agreement rules out transport and join
errors, not measurement error; and for some seasons the play-by-play copy
comes from the same archive producer as these shot files (the table's
`v3_games_from_api` column says how much of each season came straight from
the API).

**What the reconcile gate caught this time:** the first R implementation
computed the <abbr title="Actual minus expected points per 100 shots: conversion above or below what the shot diet itself explains. Positive means making shots the model prices as hard.">shot-making</abbr> SE from `sd(points - xpts)` *after* dplyr's
sequential `summarise()` had already redefined `xpts` as its group sum,
silently turning the SE into `sd(points)`. Sums, means, and rankings all
still matched; only the two-implementation comparison surfaced it. Details
in [analysis-audit](https://github.com/ismayc/basketball-data-science/blob/main/docs/analysis-audit.md).

## Findings

Every number below is generated by `python/04_findings.py` from `output/`,
not typed by hand. Both implementations (R and Python) build every table
quoted here from the raw shot files and reconcile before this is written:
deterministic tables and bootstrap point estimates within 1e-6, and
bootstrap interval endpoints within 10% of the interval's width (the
two languages draw different random resamples).

### The model

A logistic <abbr title="The model's probability that a given shot goes in, estimated from location and shot type; the per-shot building block behind xPPS and xPTS.">xMake</abbr> model over all 218,701 field-goal attempts of 2023-24:
shot zones, distance splines, rim angle, nine action families, family-specific
distance slopes, and on-the-move modifiers; **no game-clock features**, which
is what makes the clock analysis below a finding rather than a tautology.
Calibration holds to 0.010 at the worst prediction <abbr title="Split shots into ten bins by predicted make probability and compare predicted vs actual rates per bin; the reported number is the worst bin's gap.">decile</abbr> in-sample
and 0.009 under one five-fold game-grouped cross-validation split
(other splits vary), and the
attempt counts agree with the independent play-by-play feed to
0.0018%.

### Selection vs execution: separating two skills the box score mixes

<abbr title="Expected points per shot - the model's fair price of a shot diet: what an average shooter would score on the same attempts, judged from location and shot type alone, before knowing what went in.">xPPS</abbr> (expected points per shot) prices a player's **shot selection**;
actual-minus-expected points per 100 shots measures **<abbr title="Actual minus expected points per 100 shots: conversion above or below what the shot diet itself explains. Positive means making shots the model prices as hard.">shot-making</abbr>** above
that baseline. The two have different rosters:

| # | Player | <abbr title="Field-goal attempts.">FGA</abbr> | <abbr title="Expected points per shot - the model's fair price of a shot diet: what an average shooter would score on the same attempts, judged from location and shot type alone, before knowing what went in.">xPPS</abbr> (selection) | <abbr title="Actual minus expected points per 100 shots: conversion above or below what the shot diet itself explains. Positive means making shots the model prices as hard.">Making /100</abbr> | SE |
|---|---|---|---|---|---|
| 1 | Nikola Jokic | 1,411 | 1.032 | **+19.2** | ±2.8 |
| 2 | Grayson Allen | 682 | 1.121 | **+17.7** | ±5.1 |
| 3 | Stephen Curry | 1,445 | 0.991 | **+15.5** | ±3.4 |
| 4 | T.J. McConnell | 593 | 0.990 | **+15.4** | ±4.1 |
| 5 | Luka Doncic | 1,652 | 0.995 | **+15.0** | ±3.0 |
| 6 | Luke Kennard | 315 | 1.085 | **+15.0** | ±7.8 |
| 7 | Jalen Smith | 395 | 1.194 | **+14.6** | ±5.8 |
| 8 | Khris Middleton | 643 | 0.989 | **+14.4** | ±4.7 |

Best shot *selection* is a different list entirely, rim-runners:
Rudy Gobert (1.38), Trayce Jackson-Davis (1.38), Walker Kessler (1.36), Daniel Gafford (1.33), Nick Richards (1.31). That separation (a Jokić scores above the price of his shots;
a Gafford takes shots the model prices high) is the point of the
decomposition, and neither raw FG% nor <abbr title="Effective field-goal percentage: field-goal percentage with made threes counted 1.5x, putting twos and threes on one points scale.">eFG%</abbr> can see it. The price knows only
where and how a shot was taken. With no defender data, "making" also holds
how open a player's shots were, and anything else about them the location
and shot type do not capture.

### The end-of-period penalty, decomposed

End-of-period shots are worse, but the model says **how** they are worse:

| Seconds left | n | actual <abbr title="Points per shot: total points on field-goal attempts divided by attempts. Free throws excluded.">PPS</abbr> | <abbr title="Expected points per shot - the model's fair price of a shot diet: what an average shooter would score on the same attempts, judged from location and shot type alone, before knowing what went in.">xPPS</abbr> | execution /100 |
|---|---|---|---|---|
| 00-04s <abbr title="Shots in the final four seconds of a period - the desperation window where both shot selection and execution collapse.">(rush)</abbr> | 4,684 | 0.712 | 0.928 | -21.6 |
| 05-24s | 4,544 | 1.033 | 1.089 | -5.5 |
| 25-36s (<abbr title="Shooting early with 25-36 seconds left in a period so your team gets two possessions to the opponent's one before the buzzer.">2-for-1</abbr> window) | 4,607 | 1.031 | 1.089 | -5.8 |
| 37s+ | 204,866 | 1.104 | 1.097 | +0.7 |

In the final four seconds of a period, shot **selection** deteriorates by
-16.9 <abbr title="Expected points: the modeled make probability times the shot's point value, summed over attempts.">xPTS</abbr>/100 [-17.9, -15.9]
(worse shots get taken) and **execution** drops
a further -22.3/100 [-25.5, -19.2]
relative to normal play (the same shots get made less often). Brackets are
game-clustered bootstrap 95% intervals (1,230 games, 4,000 draws). The old
<abbr title="Effective field-goal percentage: field-goal percentage with made threes counted 1.5x, putting twos and threes on one points scale.">eFG</abbr>-only view could not separate those two effects.

### The 2-for-1 window, re-tested with a real shot-quality model

`../playbyplay-study` reports that the <abbr title="Shooting early with 25-36 seconds left in a period so your team gets two possessions to the opponent's one before the buzzer.">2-for-1</abbr>'s early shot carries a small
shot-quality cost, measured there with an <abbr title="Effective field-goal percentage: field-goal percentage with made threes counted 1.5x, putting twos and threes on one points scale.">eFG</abbr> proxy on periods 1 to 3 only.
This model splits the drop in its own window (described at the end of
this section) in two. **Selection:** shots launched in the 25-36s window price at
1.089 <abbr title="Expected points per shot - the model's fair price of a shot diet: what an average shooter would score on the same attempts, judged from location and shot type alone, before knowing what went in.">xPPS</abbr> vs 1.097 in normal play, a selection step
of -0.8 [-1.5, -0.1] points per 100 shots. The clock-step intervals resample
games with the model coefficients held fixed, so model uncertainty is not in
them. Six clock steps were examined
(selection and execution in three windows); at the Bonferroni-adjusted
99.2% level this one is -0.8 [-1.7, +0.2], which
includes zero. **Realized points:** the
same shots score 1.031 per shot against 1.104, a total
of -7.3 [-10.6, -4.1] per 100, almost all of it execution (execution
-5.8 per 100 against +0.7 in
normal play, a step of -6.5 [-9.7, -3.2]). The 05-24s window shows a similar
execution step (-6.3 [-9.7, -2.9]), so this looks like a late-period drop
shared with other late-clock shots, not one specific to the <abbr title="Shooting early with 25-36 seconds left in a period so your team gets two possessions to the opponent's one before the buzzer.">2-for-1</abbr>; this
study does not separate the two. The window also holds every shot taken in
it in any period, the fourth quarter and overtime included, not identified
<abbr title="Shooting early with 25-36 seconds left in a period so your team gets two possessions to the opponent's one before the buzzer.">2-for-1</abbr> possessions, so its sample is not the sibling study's. Within that
window, almost none of the drop is shot price and most of it is execution:
the shots chosen cost almost nothing in price, but they score fewer points.

### G League extension: same shots, one league down

Almost nobody touches the public G League feed; the same ShotChartDetail
schema serves 94,128 G League shots for 2023-24
(`python/05_gleague.py`). This extension is exploratory: the NBA 2023-24
coefficients are applied unchanged (not refit), and their worst <abbr title="Split shots into ten bins by predicted make probability and compare predicted vs actual rates per bin; the reported number is the worst bin's gap.">decile</abbr> gap
on G League shots is 0.032, above the 0.02 line the
NBA backtest gates on. The level shifts, and the shape does not fully carry
over. Two results, with game-clustered 95% intervals that hold the NBA
coefficients fixed:

- **Shot selection shows no difference.** Priced by the NBA model, the G
  League's shot mix is worth 1.096 <abbr title="Expected points per shot - the model's fair price of a shot diet: what an average shooter would score on the same attempts, judged from location and shot type alone, before knowing what went in.">xPPS</abbr> against the
  NBA's 1.093, a difference of +0.3 [-0.3, +0.9] per 100
  shots, not distinguishable from zero in this data. The G League takes more threes
  (40% vs 39%) and more rim attempts
  (32% vs 30%). The two feeds also tag
  shots differently: pull-up and step-back jumpers are
  11% of G League attempts against
  18% in the NBA, and the plain "Jump Shot" tag
  36% against 29%. Pull-ups
  price lower than plain jumpers, so scorer tagging alone could move this
  comparison (unverified).
- **Execution is the gap**: actual G League conversion runs
  -2.9 [-3.8, -1.9] points per 100 shots against the NBA pricing of the same
  shots, a league-strength number that raw FG% comparisons cannot isolate
  because the shot mixes differ.

### Season-out backtest: two seasons the model never saw

The limitation the first release stated ("in-sample calibration; a
season-out backtest is the natural extension") is now closed
(`python/06_backtest.py`). The 2023-24 model scores 2024-25 and 2025-26
without refitting:

- **Pricing transfers, within the looser out-of-season gate.** 2024-25: worst <abbr title="Split shots into ten bins by predicted make probability and compare predicted vs actual rates per bin; the reported number is the worst bin's gap.">decile</abbr> 0.014; 2025-26: worst <abbr title="Split shots into ten bins by predicted make probability and compare predicted vs actual rates per bin; the reported number is the worst bin's gap.">decile</abbr> 0.012
  (vs 0.010 in-sample, and 0.009 under one
  five-fold game-grouped cross-validation split on 2023-24; other splits
  vary). Those pass the backtest's
  out-of-season gate of 0.02, not the in-sample gate of
  0.01.
  League make rate is predicted within 0.2 points both
  seasons. Each season's own refit, which the persistence and projection
  tables use, calibrates to 2023-24 0.0098; 2024-25 0.0096; 2025-26 0.0108 (2025-26 above the in-sample gate of 0.01; these refits are reported, not gated). Refit coefficients barely move: the
  largest drifts are `area_back_court` and `zone_backcourt`, terms with only 29-555 shots a
  season; every substantive term is stable.
- **The clock execution step replicates; the selection step does not.** The
  final-4s execution step against normal play is -23.9 to
  -21.1 per 100 across all three seasons fit independently. The final-4s selection
  step is -16.9, -18.3, -6.2 per 100 by season, and the 2025-26 file holds far
  fewer end-of-period heaves (shots of 36+ ft in the final four
  seconds: 568, 689, 59), the likely reason. The source check shows the play-by-play feed agrees, so this
  is a recording change, not a join error; its cause (a stat-keeping change
  for end-of-period heaves) is unverified. The 2025-26 final-4s selection
  step and that season's <abbr title="Points per shot: total points on field-goal attempts divided by attempts. Free throws excluded.">PPS</abbr> are not comparable to the earlier seasons. In
  the <abbr title="Shooting early with 25-36 seconds left in a period so your team gets two possessions to the opponent's one before the buzzer.">2-for-1</abbr> window the selection step stays small (-0.8, -1.4, -1.3) while the
  execution step moves (-6.5, -3.6, -3.1).

**The result worth publishing: shot selection repeats; <abbr title="Actual minus expected points per 100 shots: conversion above or below what the shot diet itself explains. Positive means making shots the model prices as hard.">shot-making</abbr> only
half-repeats.** Among players with 300+ <abbr title="Field-goal attempts.">FGA</abbr> in consecutive seasons (r with
a Fisher 95% interval, unit: player):

| year-over-year r | 2023-24 → 2024-25 | 2024-25 → 2025-26 |
|---|---|---|
| <abbr title="Expected points per shot - the model's fair price of a shot diet: what an average shooter would score on the same attempts, judged from location and shot type alone, before knowing what went in.">xPPS</abbr> (selection) | 0.91 [0.89, 0.93] | 0.87 [0.83, 0.90] |
| making /100 (execution) | 0.60 [0.51, 0.68] | 0.59 [0.49, 0.67] |
| raw <abbr title="Points per shot: total points on field-goal attempts divided by attempts. Free throws excluded.">PPS</abbr> (what the box score sees) | 0.62 [0.53, 0.70] | 0.59 [0.49, 0.67] |

(n = 215 and
207.) A player's shot **diet** is close
to a fixed trait (r ≈ 0.9); their conversion above expectation is roughly
half signal (r ≈ 0.6). The selection and making intervals do not overlap in
either pair. Raw <abbr title="Points per shot: total points on field-goal attempts divided by attempts. Free throws excluded.">PPS</abbr> persists no better than making. The box-score
efficiency number inherits all of making's noise.

Part of the selection r is role: a rim-runner's diet follows from his
position. Two checks: with each season's rim and three-point shares removed,
<abbr title="Expected points per shot - the model's fair price of a shot diet: what an average shooter would score on the same attempts, judged from location and shot type alone, before knowing what went in.">xPPS</abbr> still correlates 0.81 [0.76, 0.85] and 0.78 [0.72, 0.83]; mean <abbr title="The model's probability that a given shot goes in, estimated from location and shot type; the per-shot building block behind xPPS and xPTS.">xMake</abbr> on threes alone
(players with 100+ threes both seasons, n = 215 and 223)
correlates 0.87 [0.83, 0.90] and 0.78 [0.72, 0.82]. So the choice of shot within a class
also repeats, but the r near 0.9 includes role and position, not only a
shooter's judgment. Projection implication: regress the making component
hard, trust the diet.

### From finding to decision rule: an empirical-Bayes projection

The persistence table above says what to do; `python/08_projection.py` does
it and measures it. Project next season's <abbr title="Points per shot: total points on field-goal attempts divided by attempts. Free throws excluded.">PPS</abbr> as **this season's <abbr title="Expected points per shot - the model's fair price of a shot diet: what an average shooter would score on the same attempts, judged from location and shot type alone, before knowing what went in.">xPPS</abbr> (the
diet, r ≈ .9) plus this season's <abbr title="Actual minus expected points per 100 shots: conversion above or below what the shot diet itself explains. Positive means making shots the model prices as hard.">shot-making</abbr> shrunk toward the league mean
by its reliability**: normal-normal <abbr title="Estimate the spread of true skill across the league from the data, then pull each individual's noisy estimate toward the league mean in proportion to its noise.">empirical Bayes</abbr>, with each player's
analytic SE and a method-of-moments estimate of the league's true-making
spread (<abbr title="The estimated spread of true, noise-free skill across players (per 100 shots here); the knob that sets how hard empirical Bayes shrinks.">tau</abbr> ≈ 6.7-7.4 pts/100; mean <abbr title="The fraction of an observed number that survives empirical-Bayes regression: 1 means fully trusted, 0 means replaced by the league mean.">shrinkage weight</abbr>
0.71: qualifying players keep on average about 71% of
their observed distance from the league mean, with a range of 42% to
90%, and players with more shots tend to keep more). Three
baselines: weight 1 for everyone is naive carry-forward of raw <abbr title="Points per shot: total points on field-goal attempts divided by attempts. Free throws excluded.">PPS</abbr>, weight
0 is diet-only, and the third shrinks raw <abbr title="Points per shot: total points on field-goal attempts divided by attempts. Free throws excluded.">PPS</abbr> itself toward the league mean
by its own noise, with no selection and making split (plain regression to
the mean, same source-season information).

| projecting | <abbr title="Estimate the spread of true skill across the league from the data, then pull each individual's noisy estimate toward the league mean in proportion to its noise.">EB</abbr> <abbr title="Mean absolute error.">MAE</abbr> | naive carry-forward | diet-only | raw-<abbr title="Points per shot: total points on field-goal attempts divided by attempts. Free throws excluded.">PPS</abbr> shrink | <abbr title="Estimate the spread of true skill across the league from the data, then pull each individual's noisy estimate toward the league mean in proportion to its noise.">EB</abbr> gain vs naive | <abbr title="Estimate the spread of true skill across the league from the data, then pull each individual's noisy estimate toward the league mean in proportion to its noise.">EB</abbr> gain vs raw-<abbr title="Points per shot: total points on field-goal attempts divided by attempts. Free throws excluded.">PPS</abbr> shrink |
|---|---|---|---|---|---|---|
| 2023-24 to 2024-25 | 0.0549 | 0.0620 | 0.0651 | 0.0550 | **11.4% [6.5%, 16.0%]** | +0.2% [-4.8%, +4.7%] |
| 2024-25 to 2025-26 | 0.0579 | 0.0644 | 0.0683 | 0.0563 | **10.0% [5.5%, 14.0%]** | -2.9% [-7.3%, +1.3%] |

Gains are 1 minus the <abbr title="Mean absolute error.">MAE</abbr> ratio, with 95% intervals from a paired player
bootstrap (4,000 draws, hyperparameters held at their source-season values).
The <abbr title="Estimate the spread of true skill across the league from the data, then pull each individual's noisy estimate toward the league mean in proportion to its noise.">EB</abbr> rule beats naive carry-forward and diet-only on both held-out season
pairs. It does not beat plain regression to the mean: shrinking raw <abbr title="Points per shot: total points on field-goal attempts divided by attempts. Free throws excluded.">PPS</abbr>
with no decomposition matches it on both pairs, and neither difference is
distinguishable from zero in this data. So the accuracy gain over naive
carry-forward comes from <abbr title="The fraction of an observed number that survives empirical-Bayes regression: 1 means fully trusted, 0 means replaced by the league mean.">shrinkage</abbr>, not from the selection and making
split. The decomposition's value is interpretive: it says which part of a
player's efficiency to trust (the diet) and which to discount (the making).

### WNBA: the identical pipeline on a league almost nobody models

`python/07_wnba.py` refits the unchanged pipeline on WNBA 2024 and 2025
(the archive reaches back to 1997), with the same play-by-play cross-check
gate. Three findings:

- **The <abbr title="A three-pointer from the corner, where the NBA line is about 1.75 ft closer than the arc (22 ft vs 23 ft 9 in) - the geometry discount that makes it the cheapest three.">corner three</abbr> is rarer where the line gives no corner discount.** In the
  NBA the corner line is 1.75 ft closer than the arc (22 ft vs 23 ft 9 in),
  <abbr title="A three-pointer from the corner, where the NBA line is about 1.75 ft closer than the arc (22 ft vs 23 ft 9 in) - the geometry discount that makes it the cheapest three.">corner threes</abbr> are taken a median 3 ft closer than
  arc threes, and corners are 26% of all threes.
  The WNBA's line is nearly uniform (a median gap of
  1 ft in the shot data), and <abbr title="A three-pointer from the corner, where the NBA line is about 1.75 ft closer than the arc (22 ft vs 23 ft 9 in) - the geometry discount that makes it the cheapest three.">corner threes</abbr> are
  only 13% of threes. Where the geometry
  discount disappears, the corner share of threes falls by about half. That is
  consistent with shot selection following the rulebook; it is one
  comparison of two leagues that differ in many ways besides the line, so
  it does not test the cause.
- **The WNBA shot mix moved toward threes from 2024 to 2025.** Mid-range
  share fell from 16.8% to 13.8% in
  one season (NBA 2024-25: 9.7%); three-point share rose
  from 33.5% to 36.0%. That is one
  season-to-season change with no interval, not a measured trend. Also structural:
  44 dunks per 1,000 NBA shots vs
  0 in the WNBA. Rim conversion differs
  (66% vs 63%) for reasons the action
  mix makes visible.
- **The persistence ordering is consistent in the WNBA.** WNBA 2024→2025
  (n=50, 200+ <abbr title="Field-goal attempts.">FGA</abbr>): selection r = 0.80 [0.67, 0.88],
  making r = 0.66 [0.47, 0.80] (Fisher 95%), the same ordering as the NBA, but the two intervals overlap, so with n = 50 this league alone cannot confirm the ordering; it is consistent with the NBA result.

Face validity, 2025 <abbr title="Actual minus expected points per 100 shots: conversion above or below what the shot diet itself explains. Positive means making shots the model prices as hard.">shot-making</abbr>: Napheesa Collier (+17.6), Nneka Ogwumike (+16.6), Jessica Shepard (+15.3), Leonie Fiebich (+14.5). At the other pole, Angel Reese posts elite shot selection (1.14 <abbr title="Expected points per shot - the model's fair price of a shot diet: what an average shooter would score on the same attempts, judged from location and shot type alone, before knowing what went in.">xPPS</abbr>, all rim volume) with -21.0/100 making. The model quantifies exactly the debate her box score causes.

### Honest limitations

- No defender data: the public per-shot feed has no closest-defender
  distance. The price of each shot carries the league-average openness at
  its spot and shot type, so any player-specific difference in openness,
  contest, or shot clock lands in <abbr title="Actual minus expected points per 100 shots: conversion above or below what the shot diet itself explains. Positive means making shots the model prices as hard.">shot-making</abbr>, not in selection. A role
  that brings open looks reads as good <abbr title="Actual minus expected points per 100 shots: conversion above or below what the shot diet itself explains. Positive means making shots the model prices as hard.">shot-making</abbr>, and a stable role would
  also raise making's year-over-year r. Season-level closest-defender
  buckets per player exist in the public stats API and could test this; that
  check is not done here.
- Calibration is reported in-sample for the core model, cross-validated
  within 2023-24, and out-of-season in the backtest section; the backtest is
  score-only (no walk-forward refitting scheme), which is the next rung if
  this became a production metric.
- <abbr title="Actual minus expected points per 100 shots: conversion above or below what the shot diet itself explains. Positive means making shots the model prices as hard.">Shot-making</abbr> per 100 comes with the analytic SE shown: 43% of
  qualifying players sit within ±1 SE of zero, and 72% have a 95%
  interval that includes zero. Claiming more precision than that would be
  exactly the overreach the other studies avoid.
