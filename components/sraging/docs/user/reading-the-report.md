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
*shape*, which says what the data determine:

| Shape | Printed as | What it means |
|---|---|---|
| closed | LO to HI | the data put both ends: values outside are unlikely (95 % profile likelihood) |
| lower end only (upper end set by the box) | ≥ LO (upper end set by the box, EDGE) | **only the lower end is from the data**; the upper end is where the search range stopped |
| lower bound | ≥ LO | the data rule out small values only |
| upper bound | ≤ HI | the data rule out large values only |
| none | not determined by the data inside the prior box | the data say nothing about it within the searched range |

**"Set by the box" is never a measurement.** The box is the range the fit searches (η, β and ε from 1e-12 to 1000, κ
from 0.001 to 300). An end set by the box tells you the data did not close that side. Do not quote it as an upper
limit, and do not give such a quantity a single value: it is open on that side.

In the report's claims table, the *interval or bound* column prints the forms above and the *shape* column names
them. The *value at θ̂* column shows where the fit stopped only for a quantity the data bound on both sides; for one
open on a side it says "not a value to quote", and for κ and raw β "representative point on a ridge".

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

## Warnings, checks and leverage

- **Warnings** name known ways a fit goes wrong (for example a fit that ran into the edge of the box). A warning that
  fired is a reason to doubt that fit: name it whenever you report the fit.
- **Checks** list what was checked. "NOT RUN" means not checked, never "passed".
- **Leverage** asks whether a single animal changes the fit: the most influential animal is dropped and the cohort
  refitted. The report names that animal by its row in your file. The label is one of:
  - `no_flag`: no claim moved by more than the rule's factor (1.5).
  - `flat_valley_slide`: a point value moved by more than that factor, but the refit is barely better (by less than
    1.92 nats, the margin a 95 % interval allows): the fit slid along a flat valley of almost equally good fits. The
    move is within the uncertainty the intervals show. It is a reason to quote intervals and never point values alone,
    not a reason to doubt the fit.
  - `flag`: a claim moved and the refit is clearly better: one animal changes the fit. Name it whenever you report
    the fit.
  - `failed` or `not_assessed`: no refit could be compared. Name it.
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
