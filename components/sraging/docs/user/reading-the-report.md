# Reading the report

`sraging report` writes one HTML file you can open in a browser, share or print. This page says how to read it, and
which readings are wrong. Read it once before you quote anything from a report.

## The model in one paragraph

In the SR model each individual carries damage X that is produced at a rate growing with age (**η**, per time²),
removed at a rate that saturates when damage is high (**β**, the maximal removal rate, and **κ**, the damage level at
which removal is half its maximum), and that fluctuates randomly (**ε**, the noise). An individual dies when X reaches
a threshold, set to 1. The fit finds the parameter values under which your survival data are most likely, and then
asks, for each parameter, which values the data still allow.

## One time unit

**Every rate in the report is in the unit named in its header** (for example days): η per day², β and ε per day; κ has
no unit. To quote a parameter in another unit, convert it (η by the square of the factor, β and ε by the factor), and
always say the unit. A report whose unit reads "input units" was fitted without `--time-unit`: give the unit when you
fit.

## Claims and their shapes

The claims table has one row per parameter, and one per **combination** (such as η/ε and r̄/η). Each row has a
*shape*, which says what the data determine. The shape column of the report and of the table the fit prints in the
terminal reads:

| Shape column | Interval column (report) | What it means |
|---|---|---|
| `closed` | LO to HI | the data put both ends: values outside are unlikely (95 % profile likelihood) |
| lower end only (upper end set by the box) | ≥ LO (upper end set by the box, EDGE) | **only the lower end is from the data**; the upper end is where the search range stopped |
| upper end only (lower end set by the box) | ≤ HI (lower end set by the box, EDGE) | **only the upper end is from the data** |
| `lower_bound` | ≥ LO | the data rule out small values only |
| `upper_bound` | ≤ HI | the data rule out large values only |
| not determined (its only end is the box's) | not determined by the data inside the prior box (open above: upper end set by the box, EDGE) | the data put no end: its one end is where the search range stopped |
| both ends set by the box | not determined by the data inside the prior box (lower end set by the box, EDGE; upper end set by the box, EDGE) | the data put no end |
| `none` | not determined by the data inside the prior box | the data say nothing about it within the searched range |

A 95 % interval is read from the **profile likelihood**: for each value of the quantity, the other parameters are
fitted again, and the interval holds the values whose best fit is within 1.92 nats of the overall best (nats are the
natural-log units of a log-likelihood; [words used on these pages](#words-used-on-these-pages) explains these terms).

**"Set by the box" is never a measurement.** The box is the range the fit searches (η, β and ε from 1e-12 to 1000, κ
from 0.001 to 300). An end set by the box tells you the data did not close that side. Do not quote it as an upper
limit, and do not give such a quantity a single value: it is open on that side.

In the report's claims table, the *interval or bound* column prints the forms above and the *shape* column names
them; a shape with an end set by the box is never printed `closed`. θ̂ (theta-hat) is the parameter point the fit
found, its best fit. The *value at θ̂* column shows that point only for a quantity the data bound on both sides; for
one open on a side it says "not a value to quote", and for κ and raw β "representative point on a ridge".

## κ and raw β are not estimates

For κ and the raw removal rate β the report shows **"representative point on a ridge, not an estimate"** instead of a
value. Many combinations of β and κ fit the data equally well (a ridge), so the point the fit stopped at depends on
where it started. **Never quote κ or raw β as an estimate**, and never use them in a regression or comparison.
β's interval ends are another matter: an end set by the data is a bound you may quote ("β is at least LO per day"
when only its lower end is from the data). Only β's point value is never quoted.

If a colleague asks for the cohort's κ: give κ's shape (usually "not determined by the data inside the prior box"),
and say which removal quantity the data do determine (next section).

## Is removal measured?

Removal is measured when **any removal quantity is bounded by the data**: β with a data-set end, or a removal
combination that is closed or bounded, such as **r̄/η**: the mean removal rate r̄ = β(1 − κ ln(1 + 1/κ)) divided by the
production slope η, a time in the report's unit. r̄ is the removal rate averaged over damage levels from none to
the death threshold, and η × age is the production rate at that age, so **r̄/η is the age at which production catches
up with average removal**: a larger r̄/η means removal keeps pace with production until a later age. In many cohorts κ
and raw β are not determined while r̄/η is: then removal *is* measured, through r̄/η.

- **Do not read "κ not determined" as "no removal".** It means the data do not separate β from κ.
- **Do not read a β upper bound as "removal not measured".** An upper bound on β set by the data is a measurement: it
  limits how much removal there can be.
- **A lower end set by the data means removal is present**: do not read it as absent or negligible. With only an upper
  end from the data, removal may be negligible: that reading is correct.
- If `combinations not run` is shown, r̄/η was not computed (the fit used `--no-combinations`). β's ends set by the
  data still count: a lower end means removal is present, an upper end caps it. Fit with combinations for r̄/η.

## η and ε

η and ε are often each open on one side while their ratio **η/ε** is closed: the data determine how production
compares with noise better than either alone. Quote η/ε when it is closed. It is not always: on the example cohort
η/ε's upper end is set by the box, like η's, and the quantities closed on both sides are ε and r̄/η.

## The figures and the κ ends

**Figure 1** draws your Kaplan–Meier survival curve, with its 95 % band, and the model's survival curve at two values
of κ, which its legend names. They are the smallest and the largest κ among the points the fit evaluated whose
log-likelihood is within 1.92 nats of the best, as the caption says (the fit's JSON records the rule as "archive
points within 1.92 nats of ll_best": the archive is every point the fit evaluated, and ll_best the best log-likelihood
among them). The two curves are two
fits the data allow about equally, at the two ends of the κ ridge the fit explored. **They are not the κ claim's
ends.** The claim's interval comes from the profile likelihood, and the default calibrator widens it to contain
every such point, so the legend's κ values lie inside the claim's range, and the claim's ends can lie beyond them.
Quote κ's claim (its shape), never the legend's values. A legend value marked "(box-limited)" sits at the κ box.
**Figure 2** draws the hazard binned from your data, with the model's hazard at the same two κ values. Each bin holds
about the same number of deaths, so a cohort whose deaths fall in a narrow range of ages still shows its shape there.

## Warnings, checks and leverage

- **Warnings** name known ways a fit goes wrong (for example a fit that ran into the edge of the box). A warning that
  fired is a reason to doubt that fit: name it whenever you report the fit. What each one does to the claims, and
  what to do:
  - `BOX_EDGE`: θ̂ is on the prior box's upper edge. The η, β and ε intervals end where the box does, not where the
    data do: they are not usable, even when the shape reads `closed`. A combination's end set by the box is not a
    measurement either; read each combination by its shape column. If `AGE0_DEATHS` or `FLOORED_DEATHS` fired as
    well, do their refit first: in the authors' usability test one early death had pushed the fit to the box's edge.
  - `AGE0_DEATHS`: a few deaths are recorded in the first interval, before age δ. The model gives them essentially
    no probability, so they can move every claim. Check those rows; if they are real, refit with a cut-off at δ and
    compare ([prepare your data](prepare-data.md), rule 22). If the claims change, report both fits and the cut-off.
  - `FLOORED_DEATHS`: deaths the fit scored by its arithmetic or its time grid rather than by the model, each listed
    with its age and its share of the log-likelihood. One of them can decide the fit. Check those rows; refit without
    them, with a cut-off you state, and compare (rule 22). If the claims change, report both fits and the cut-off.
  - `DELTA_GRID`: some ages are not multiples of δ. Check that `--delta` is your checking interval: if it is not,
    every death is scored over the wrong interval; refit with the right one. It is expected when animals born on
    different days were checked on the same calendar days ([prepare your data](prepare-data.md), rule 8).
  - `CENSOR_TIE`: many deaths are recorded at the age at which the study censored the survivors, and are scored as
    dying in the interval after it, which biases η upward. If follow-up ended inside that interval, refit with those
    deaths relabelled as censored at that age (the warning names it). The default calibrator relabels them itself
    where its rule applies, and the warning is then quiet.
  - `BASIN_GAIN` or `BASIN_OUTSIDE`: the fit found a better point than the one it reports, or a point lies outside
    its own interval. θ̂ is not the best fit and the intervals may be centred wrongly: do not use this fit's numbers,
    and open an issue with the output ([troubleshooting](troubleshooting.md), "Still stuck").
  - `LEVERAGE`: the leverage check flagged the fit, or could not assess it (below).
  - For a windowed fit (`profile_jax2_w`): `W_LARGE_N` (25,000 rows or more) means read each upper end labelled
    box-limited or "edge not found" as "at least this"; `WINDOW_S_LO_CLIPPED` means the fitted model gives almost no
    survival to the window's start, so the fit does not describe survival to there: name it.
- **Checks** list what was checked. "NOT RUN" means not checked, never "passed".
- **Leverage** asks whether a single animal changes the fit. The check ranks the animals by a one-step estimate of
  how far dropping each one moves the fit, drops the top one and refits the cohort. The report names that animal by
  its row in your file. The label is one of:
  - `no_flag`: no claim moved by more than the rule's factor (1.5).
  - `flat_valley_slide`: a point value moved by more than that factor, but the refit is barely better (by less than
    1.92 nats, the margin a 95 % interval allows): the fit slid along a flat valley of almost equally good fits. The
    move is within the uncertainty the intervals show. It is a reason to quote intervals and never point values alone,
    not a reason to doubt the fit.
  - `flag`: a claim moved and the refit is clearly better: one animal changes the fit. Name it whenever you report
    the fit.
  - `failed` or `not_assessed`: no refit could be compared. Name it.

  **A death the fit gives essentially zero probability is out of the leverage check's reach**, such as the deaths
  `FLOORED_DEATHS` and `AGE0_DEATHS` name: `no_flag` says nothing about them. Those two warnings and the refit of
  [prepare your data](prepare-data.md), rule 22, cover them.
- **The verdict** in the report's header: `clean` means every check ran, none fired and no warning fired. The leverage
  label follows it and is read on its own.

## What the report does not say

- A clean report (no warning fired) does not mean every parameter is determined: read each claim's shape.
- A clean report does not show that the SR model describes your cohort: no check detects a cohort the model does not
  describe, for example a mixture of two populations such as both sexes pooled ([prepare your data](prepare-data.md),
  rule 6).
- Agreement with another fit (for example the authors') shows that the two fits agree, not that either is correct.
- For a comparison of a treated group with its control, every statistic is **experimental**: its error rate and
  coverage were measured at one design only.

## Words used on these pages

- **θ̂ (theta-hat)**: the parameter point the fit found, its best fit: one value each of η, β, ε and κ.
- **Profile likelihood**: how the intervals are made. For each value of one quantity the other parameters are fitted
  again; the 95 % interval holds the values whose best fit is within 1.92 nats of the overall best.
- **nats**: the natural-log units of a log-likelihood. 1.92 nats is the margin of a 95 % interval.
- **dex**: a difference in log10 units. Two numbers 0.03 dex apart differ by a factor of 10^0.03, about 7 %; 1 dex is
  a factor of 10.
- **The prior box**: the range the fit searches ([prepare your data](prepare-data.md), rule 21).
- **Calibrator**: the method that fits the model. `profile_jax2` (version 1.0.1, printed `profile_jax2@1.0.1`) is the
  default; `profile_jax2_w` fits a window and `profile_jax2_h` adds a constant external death rate.
- **Data fingerprint**: a checksum (sha256) of your rows as sraging read them, one `age,event` line per row, sorted.
  Column names and row order do not change it; a changed, added or dropped row does. A fit records it; `report`
  compares it with the file you give, and `check --protocol` compares two results' fingerprints.
- **Archive points, ll_best** (in the fit's JSON and some messages): the archive is every point the fit evaluated;
  ll_best is the best log-likelihood among them.
- **CV_c and `DT_RULE`**: the printout of a sharp cohort (one whose lifespans are very alike) has a `DT_RULE:` line.
  CV_c is the spread of the lifespans (standard deviation over mean, from the Kaplan–Meier curve), corrected for the
  rounding of ages to the δ grid; below 0.05 the fit uses a finer time step, and a `limits in this regime:` line under
  it gives what the authors measured on such cohorts. It is information about the fit, not a warning.
- **Ids such as D-018 or PREREG_C in a message**: see [troubleshooting](troubleshooting.md), "A message cites an id
  such as D-018, PREREG_C or spec 003".
