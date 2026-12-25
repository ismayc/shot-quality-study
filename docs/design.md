# Design notes

This file starts with the second outside review. Earlier decisions live in
the README's Model and Findings sections and in the commit history.

## Second review fixes (December 25, 2026)

An outside reviewer and a verifier confirmed each finding below against
`output/` and the raw shot files. Each was checked again against the
committed tables before any edit.

1. **ERROR: the sibling 2-for-1 finding was misstated.** The story, README,
   and BRIEF said `../playbyplay-study` found no shot-quality cost and that
   its eFG-proxy finding "holds for shot selection only". The sibling's
   current README reports a small cost (eFG 0.520 vs 0.556, periods 1 to 3
   only). Done: `python/04_findings.py` now says the sibling reports a small
   shot-quality cost from an eFG proxy on periods 1 to 3, and that this model
   puts almost none of such a drop in shot price and most of it in
   execution. No sibling number is quoted, so none goes unbound.
2. **OVERCLAIM: "heaves".** The final-four-second bucket holds every shot
   with 4 or fewer seconds on the integer clock (4,684 shots in 2023-24), of
   which only 568 are 36+ ft (`clock_steps.csv`, `n_long`). Done: the story
   heading now reads "Final-four-second shots are doubly bad", the clock
   region says "all of them, not only long heaves", and the BRIEF says
   "final-four-second shots aside".
3. **METHOD: the 2-for-1 window pools all periods.** `clock_decomposition`
   buckets on seconds left only, so the 25-36s window includes the fourth
   quarter and overtime, while the sibling uses periods 1 to 3. Done
   (wording only): the story, README, and BRIEF now say the window holds
   every shot with 25 to 36 seconds left in any period, overtime included,
   not identified 2-for-1 possessions, and that its sample is not the
   sibling's. The heading and BRIEF no longer say the shots are "well
   chosen"; they say "priced near normal". Not done: restricting the window
   to periods 1 to 3, or reporting a period split with game-clustered
   intervals. That is a method change for Chester to choose (see below).
4. **ERROR: the backtest bullet mixed levels and steps.** The final-4s
   execution range quoted execution levels (actual minus price, from
   `clock_backtest.csv`) beside selection steps. Done: the generator now
   reads `execution_step_100` from `clock_steps.csv`, so the bullet says
   -23.9 to -21.1 per 100 against normal play. The "replicates" conclusion
   is unchanged.
5. **OVERCLAIM: "tracing the NBA's 2015-2020 curve".** No script computes
   an NBA trajectory before 2023-24. Done: the sentence is removed, the
   bullet heading now says the WNBA shot mix moved toward threes from 2024
   to 2025, and the text says it is one season-to-season change with no
   interval.
6. **METHOD: no sources file.** Done: added `DATA_SOURCES.md` with the
   shufinskiy archive (Apache 2.0 repository license as recorded in the
   sibling studies, NBA.com terms unverified), the G League file (origin
   not recorded: unverified), the sibling feeds, and the outside facts. The
   NBA and WNBA line distances and the Sloan 2014 citation are marked
   unverified, with the shot-data medians that agree in direction.
7. **NIT: shrinkage weight read as a ceiling.** Done: the README now says
   qualifying players keep on average about 71%, with a range of 42% to
   90%, and players with more shots keep more (`projection.csv`).
8. **NIT: corner-share seasons not named.** Done: the tile and the corner
   sentence name NBA 2024-25 and WNBA 2025. The story binding was rebuilt.
9. **NIT: "slightly" in the dg1 caption.** Done: dropped "slightly" for
   both Jokić (6.1 per 100 cheaper than the league) and Gobert (5.9 per 100
   below price).

Open for Chester: whether to restrict the 2-for-1 window to periods 1 to 3
(matching the sibling), add a period split with game-clustered intervals,
or keep the all-periods window as now labeled. The reviewer's own refit
gives selection -1.42 and execution -5.01 per 100 in periods 1 to 3, and
+1.43 and -11.93 in the fourth quarter and overtime; those numbers are not
in any committed table, so the page does not quote them.

### Second review fixes, round 2

An independent checker read the first round of fixes. Each problem was
checked again against `output/` and the data files before any edit.

1. **The story applied the window split to the sibling's sample.** The
   clock region said this model splits "a drop of that kind" right after
   the sibling's periods 1 to 3 result, but the split comes from the
   all-period window. Done: the story now says the sibling's sample is not
   this one and gives the split "in this study's all-period window". The
   README says the model splits the drop in its own window.
2. **Projection weight read as a rule.** The weight follows each player's
   standard error, which tracks shot count closely but not exactly
   (`projection.csv`). Done: "players with more shots tend to keep more".
3. **Wrong play-by-play schema in DATA_SOURCES.md.** `nbastats_2024` and
   `wnba_nbastats_2024` carry `PlayByPlayV2` columns. Done: the row says
   bulk `PlayByPlayV2`, as `../lineup-valuation-study/DATA_SOURCES.md`
   names the series.
4. **Stale note on the sibling sources file.** `../playbyplay-study` now
   has a committed DATA_SOURCES.md (f3be8cc). Done: the row cites it and
   copies its license cell.
