# Prepare your data

sraging reads one CSV file per cohort: one row per individual, with the age at which it died or was last known
alive, and whether it died. This page says how to turn your records into that file. Each rule below is one numbered
sentence you can point to.

## The file

```text
age,event
105,1
112,0
```

1. **Two columns, with a header line.** The first column whose name contains "age", "death" or "time" is the age; the
   first other column whose name contains "event", "status" or "censor" is the event. If no name matches, the first
   column is read as the age and the second as the event, so name them `age` and `event` to be sure. Give ages, not
   dates: a cell that is not a number is refused (rule 4).
2. **`event` is 1 if the individual died and 0 if it was still alive at that age (censored).** Nothing else is
   accepted.
3. **Every age is in one unit**, the same for every row, and you name it with `--time-unit` (`days`, `weeks`,
   `years`, `hours` or `generations`; months are refused because their length varies).
4. **sraging never skips a row.** A row it cannot read (a non-numeric cell, a negative age, an event other than 0 or
   1) is refused with its row number, and nothing is fitted until you fix it.

## What one file holds

5. **Ages are counted from birth** (or hatching, or whatever starts the life you study), not from the day the animal
   entered your study. If every animal entered the study at the same age, the deaths before that age were never seen:
   such a cohort is fitted on a window (`--window` with `--calibrator profile_jax2_w`; the
   [component README](../../README.md), section "Fit a time range"). Animals that entered at different ages are not
   covered by this version.
6. **One file is one group**: one sex, one strain or genotype, one treatment. No check detects a file that mixes
   groups that age differently (for example both sexes pooled): the fit runs, and describes neither group.

## The checking interval δ

7. **δ is how often you checked**, in the same unit as the ages: 1 for daily checks in days, 7 for weekly checks in
   days. You give it with `--delta`. It is required, because it changes how every death is scored. The command takes
   one δ for the whole file; if your interval changed during the study (daily for some animals, weekly for others),
   this page does not cover it: ask first ([troubleshooting](troubleshooting.md), "Still stuck").
8. **With δ, a death at age t is scored as happening somewhere between t and t + δ**, so t must be the last age at
   which the individual was known to be alive. If your animals were born on different days but checked on the same
   calendar days, keep each animal's exact age: the ages are then not multiples of δ, and the `DELTA_GRID` warning
   fires on every fit. That warning is expected then.
9. **If you know exact death times** (not a check every δ), use `--continuous` instead of `--delta`.

## Animals found dead at a check

10. **An animal found dead at a check died after the previous check: subtract δ from its age.** A mouse found dead
    at the check on day 112, with weekly checks, gets age 105 (and δ = 7). If your records already give the last day
    each animal was seen alive, that day is its age: do not subtract δ again. The example cohort's file is already
    shifted (`examples/data/SOURCE.md`).
11. **An animal found dead at the first check gets age 0**, if it was not seen alive between birth and that check
    (checks began at birth). That is allowed for deaths with δ: it is scored as dying between the start and the first
    check. Do not drop it and do not give it a small invented age. If the animal was seen alive at the study's start
    (as when animals enter the study after birth), that day is the check before, and rule 10 applies: an animal born
    12 days before the first check and seen alive at the start, 7 days before it, gets age 12 − 7 = 5, not 0. One
    such early death can decide the whole fit: the fit then warns `AGE0_DEATHS`, and rule 22 says what to do.
12. **If you forget to subtract δ, the fit runs without any warning and every death is scored one interval late.** No
    check can catch this, so check the file before fitting.

## Animals still alive (censored)

13. **A censored animal keeps the last age at which it was seen alive; do not subtract δ.** An animal alive at the
    final check on day 112 has age 112 and event 0.
14. **An animal that went missing between checks is censored at the last check at which it was seen alive.**
15. **An animal removed from the study alive** (moved, used for another experiment) is censored at its age then.

## Deaths that are not from ageing

16. **An animal killed for sampling, by an accident or in a fight is censored at its age then**, if the cause is
    recorded: it was alive and would have aged further. An animal euthanised because it was moribund (your lab's
    humane endpoint) is not one of these: it is a death, event 1, at the check at which it was euthanised, as in the
    example cohort (`examples/data/SOURCE.md`).
17. **If the deaths include a constant background risk from outside causes that you cannot separate**, the
    calibrator `profile_jax2_h` fits a constant external death rate as well (`--calibrator profile_jax2_h`). Use it
    only if such deaths are expected at the same rate at every age; its accuracy on very sharp cohorts is limited
    (the [component README](../../README.md), section "Choosing a calibrator", on `profile_jax2_h`).

## What sraging refuses

18. **An age of 0 is refused except for a death with δ** (rule 11): a censored row at age 0, or any age 0 with
    `--continuous`, is refused by name.
19. **Life tables and census tables** (numbers at risk and deaths per age interval) **are not read**: sraging needs one
    row per individual.
20. **A cohort with fewer deaths than the calibrator's free parameters** (4) is refused.

## The prior box

21. **The fit searches η, β and ε between 1e-12 and 1000, and κ between 0.001 and 300, in the unit of your ages.**
    An interval end that sits at one of these edges was set by this range, not by your data; the report says so as
    "set by the box". [Reading the report](reading-the-report.md) explains what that means.

## Check before you fit

Before you start a fit, count the rows with event 1 (deaths) and with event 0 (censored) in your spreadsheet, and
check them against your records. A file that breaks rule 4 is refused at once. Otherwise the fit prints only its
`cost:` line until it ends; its result then begins with n, the deaths and the censored animals, which should match your
counts.

```bash
uv run sraging fit-cohort --csv my_cohort.csv --delta 7 --time-unit days --json my_cohort.fit.json
```

How long the fit takes depends on the cohort's data and your machine, not mainly on its size (the number of animals).
The example cohort took about 45 minutes without the combination claims and about 2.2 hours with them
([tutorial](tutorial.md)). A cohort recorded at a δ that is small next to its lifespan, or whose deaths fall in a
narrow range of ages, can take many hours (the [component README](../../README.md), section "Fit a cohort", its
paragraph on cost).

## After the fit: a death that decides it

22. **When `AGE0_DEATHS` or `FLOORED_DEATHS` fires, refit without those deaths, with a cut-off age you state, and
    compare the two fits.** The model gives a death before age δ essentially no probability (`AGE0_DEATHS`),
    and `FLOORED_DEATHS` lists, with their ages, deaths the fit cannot describe (scored by its arithmetic or its time
    grid rather than by the model). One such death can decide the whole fit: in the authors' usability test one
    early death changed every claim. Keep the deaths in your file (rule 11): the refit is a second fit beside the
    first, by either of two routes, both supported:
    - **A window, on the same file:** `--window <cut-off> inf --calibrator profile_jax2_w`. For `AGE0_DEATHS` the
      cut-off is δ; for early deaths that `FLOORED_DEATHS` lists, an age just above them. With δ the cut-off must be
      a multiple of δ, and `inf` needs δ.
    - **The default command on a copy of your file without those rows** (for any listed death, at any age; state
      which rows you left out).

For weekly checks (δ = 7), the window route of rule 22 reads:

```bash
uv run sraging fit-cohort --csv my_cohort.csv --delta 7 --time-unit days --window 7 inf --calibrator profile_jax2_w --json my_cohort.w7.fit.json
```

`sraging report` makes the windowed fit's report from the same file (`--csv my_cohort.csv`). If the claims change,
report both fits and the cut-off. [Reading the report](reading-the-report.md) says what each warning does to the
claims.
