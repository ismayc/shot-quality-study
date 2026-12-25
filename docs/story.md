# Pricing every shot, and finding out which shooting skills are real

A box score tells you what went in. It cannot tell you whether the shooter
was good or the shots were easy. That distinction is worth real money. It
is the difference between a cold shooter and a broken shot diet, between
a breakout and a hot streak. This study prices all 218,701 field-goal
attempts of 2023-24 with a logistic xMake model built from location,
distance, angle, and nine action families, with the game clock
deliberately left out. Then it follows the consequences across three NBA
seasons, the G League, and the WNBA.

<div class="tiles">
<div class="tile"><div class="label">Shots priced</div>
<div class="value">218,701</div>
<div class="sub">Every 2023-24 field-goal attempt, scored by a calibrated xMake model.</div></div>
<div class="tile"><div class="label">What repeats</div>
<div class="value">.91 <small>vs</small> .60</div>
<div class="sub">Year-over-year correlation of shot selection versus shot-making.</div></div>
<!-- gen:tile-projection -->
<div class="tile"><div class="label">Projection gain</div>
<div class="value">11.4<small>%</small></div>
<div class="sub">EB rule's edge over naive carry-forward in mean absolute error, 95% interval 6.5% to 16.0%. Plain shrinkage of raw points per shot does as well.</div></div>
<!-- /gen:tile-projection -->
<div class="tile"><div class="label">Corner threes</div>
<div class="value">25.5% &rarr; 12.9%</div>
<div class="sub">Share of all threes, NBA 2024-25 versus WNBA 2025, consistent with shot selection following the rulebook.</div></div>
</div>

<div class="eyebrow beat">The price check</div>

## First, prove the prices are right

Nothing downstream matters if the pricing is wrong, so the first figure is
the least glamorous and most important one.

<!-- gen:fig-calibration -->
{{fig:fig1_calibration_py|Predicted versus actual make rate by prediction decile. The license for everything else on this page: the model's prices match reality within a point at the worst decile in-sample (0.010), and within 1.4 points on two later seasons the model never saw (worst out-of-season gap 0.014). An uncalibrated pricer would make every following chart meaningless.}}
<!-- /gen:fig-calibration -->

<div class="eyebrow beat">Two skills</div>

## Selection and making have different rosters

With every shot priced, player skill splits cleanly in two. **Selection**
(xPPS) is the value of the shots a player chooses; **making** is
conversion above what those shots should yield. The two skills have
different rosters, and that is the decomposition's whole point. The
make-above-expected list is Jokić, Curry, Dončić: players who score above
the location-and-type price of their shots. With no defender data, that
edge also holds how open their shots were. The best-diet list is
rim-runners like Gafford, whose value is standing in the right place.
Box-score efficiency mixes the two; this separates them.

{{svg:dg1_two_skills|How the decomposition works. The model prices every shot from where and how it was taken; a player's points per shot then split into selection (the price of the shots he takes, against the league average) and making (what he scores above that price). Jokić takes cheaper shots than average and makes far more of them than their price says. Gobert takes the most valuable diet of any qualifying player and scores below its price.}}

{{fig:fig2_selection_vs_making_py|Every qualifying player placed by shot selection (x) and shot-making (y). The figure that makes the decomposition concrete: the upper region is shot-makers, the right region is diet merchants, and the near-empty upper-right is the superstar corner. Two different skills, two different leaderboards, one chart.}}

<div class="eyebrow beat">The clock</div>

## Final-four-second shots are doubly bad. Shots in the 2-for-1 window are priced near normal but score less.

<!-- gen:clock-text -->
The model's most quotable tactical result comes from what was left out of
it. Because the clock is not a feature, end-of-period effects appear in
the residuals, where they decompose: shots in the final four seconds of a
period (all of them, not only long heaves) are worse
shots (-16.9 expected points per 100 by selection, 95% interval -17.9 to -15.9) *and* worse-executed shots (a further -22.3 per 100, -25.5 to -19.2). The 2-for-1
launch window here holds every shot taken with 25 to 36 seconds left in
any period, overtime included, not identified 2-for-1 possessions. Those
shots are priced almost as
well as normal play (-0.8 per 100, -1.5 to -0.1), but they still
score 1.031 points per shot against 1.104, a drop of -7.3 per 100 (-10.6 to -4.1), almost all of it
execution, about as much as other late-clock shots lose. The sibling
play-by-play study, which keeps periods 1 to 3 only, reports a small
shot-quality cost for the 2-for-1 from its eFG proxy. Its sample is not
this one. In this study's all-period window, almost none of the drop is
shot price, and most of it is execution. Intervals resample whole games.
<!-- /gen:clock-text -->

{{svg:dg3_clock_split|End-of-period shots measured against normal play in two steps: selection (are the shots cheaper?) and execution (do they go in less often than their price?). In the final four seconds both steps drop. In the 2-for-1 window the selection step is close to zero, but its shots still convert below their price, by about as much as other late-clock shots, so the window costs points even though it costs almost no shot quality.}}

<div class="eyebrow beat">What repeats</div>

## Trust the diet, regress the making

<!-- gen:persistence-text -->
Then comes the question that turns a descriptive model into a projection
tool: **which of these skills repeats?** Each season is scored with its
own refit model, so level drift cannot masquerade as skill. Shot
selection correlates at r ≈ 0.91 and 0.87 year over year
(95% intervals 0.89 to 0.93 and 0.83 to 0.90). Shot-making correlates at only r ≈ 0.60 and
0.59 (0.51 to 0.68 and 0.49 to 0.67). And raw points per shot persists
no better than making, because box-score efficiency inherits all of
making's noise. Part of the selection number is role, since a
rim-runner's diet follows from his position: with each season's rim
and three-point shares removed, selection still correlates at 0.81 and 0.78.
<!-- /gen:persistence-text -->

{{fig:fig3_persistence_py|Shot-making in 2023-24 versus 2024-25, player by player. The study's most consequential scatter: the cloud is wide because making only half-repeats (r ≈ .60), while the equivalent selection plot is a tight diagonal (r ≈ .91). This single contrast dictates the projection rule: trust the diet, regress the making.}}

<!-- gen:projection-text -->
The persistence finding then becomes a rule.
An empirical-Bayes projection carries each player's diet forward and
shrinks his making toward the league mean in proportion to its sampling
noise. On both held-out season pairs it beats naive carry-forward in mean
absolute error by 11.4% (6.5% to 16.0%) and 10.0%
(5.5% to 14.0%), resampling players. But a plain regression to the
mean does as well: shrinking raw points per shot toward the league
average by its own noise, with no selection and making split, differs
from the rule by +0.2% (-4.8% to +4.7%) and -2.9%
(-7.3% to +1.3%), neither distinguishable from zero. The accuracy
comes from shrinking; the decomposition's value is in reading which
part of a player's efficiency to trust.
<!-- /gen:projection-text -->

{{svg:dg2_trust_diet|From what repeats to the projection rule. Because selection repeats almost fully and making only about half, the rule carries a player's diet forward whole and pulls his making toward the league mean in proportion to its noise. Jokić and Kennard both posted high making numbers; with far more shots behind his, Jokić keeps most of it, while Kennard keeps less than half.}}

{{fig:fig5_eb_projection_py|Observed shot-making versus its empirical-Bayes posterior, sized by shot volume. The shrinkage rule made visible: high-volume shooters keep their number, small samples are pulled toward the league mean. Shrinking toward the mean is why the projection beats carrying raw numbers forward, and a plain shrinkage of raw points per shot does as well.}}

<div class="eyebrow beat">The rulebook test</div>

## Corner threes and the rulebook

Finally, the same pipeline refit on the WNBA (with its own play-by-play
gate) shows a structural pattern consistent with shot selection following
the rulebook. It is one comparison of two leagues that differ in many ways,
so it does not test the cause. The WNBA's three-point line is nearly uniform (the corner
discount that defines NBA geometry barely exists), and corner threes are
12.9% of WNBA threes in 2025 versus 25.5% in the NBA in 2024-25.

{{svg:dg4_corner_courts|Why the corner economy looks like a rulebook effect. In the NBA the three-point line runs straight along each sideline, closer to the basket than the arc, and corner threes are taken from there. The WNBA line sits at nearly the same distance all the way round, and its corner share of threes is about half the NBA's.}}

<!-- gen:fig-wnba -->
{{fig:fig4_wnba_shot_diet_py|NBA and WNBA shot diets side by side. Where the rulebook removes the corner-three geometry discount, the corner share of threes falls by about half, which is consistent with shot selection following the rules; the two leagues differ in many ways besides the line, so this does not test the cause. The persistence ordering (selection r ≈ 0.80, making ≈ 0.66) matches the NBA in the WNBA too, but with n = 50 the two intervals overlap (0.67 to 0.88 and 0.47 to 0.80), so this league alone cannot confirm it.}}
<!-- /gen:fig-wnba -->

What this study cannot claim, it says out loud: the public per-shot feed
has no defender positions. Each shot's price carries the league-average
openness at its spot, so a player whose role brings him open looks shows up
as a good shot-maker, and a stable role would also make his making look
more repeatable than shooting skill alone. The team-tracking versions of
this model separate those. Season-level closest-defender splits per player
are public and could test it; this study does not.
