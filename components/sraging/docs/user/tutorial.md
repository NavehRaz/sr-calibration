# Tutorial: fit the example cohort, check your install, read the report

This page fits the example cohort that ships with sraging, checks that your install computes what the authors' install
computes, and makes a report. Run every command from the `components/sraging` folder of your install
([install](install.md)).

The example: 304 genetically heterogeneous control female mice from the NIA Interventions Testing Program (cohort
C2016), checked daily, ages in days (`examples/data/SOURCE.md` says where it comes from).

## 1. Fit the example, the quick way

This fit leaves out the combination claims, so it is faster. On the authors' Mac it took
<!-- verify:src/sraging/data/costs_008.json:entries.[0].cpu_s:,.0f -->1,820<!-- /verify -->
CPU-seconds, **about 30 minutes**; the fit runs on one processor core, so the time on the clock is about the same.
Your computer may take longer. Start it and leave it running, and do not let the computer sleep: a fit that stops
writes nothing and starts again from the beginning.

```bash
uv run sraging fit-cohort --csv examples/data/itp_c2016_het3_control_female.csv --delta 1 --time-unit days --no-combinations --json mine.json
```

- `--delta 1`: the mice were checked every day, in the ages' unit (days). See [prepare your data](prepare-data.md).
- `--time-unit days`: the ages are in days, so the results are per day.
- `--no-combinations`: skip the combination claims. That drops r̄/η, the removal quantity the data determine, so use
  this only for the install check (step 5 runs the full fit).

The first line printed, `cost: ...`, says how long this took the authors. When the fit ends it prints a table of claims
and writes `mine.json`.

## 2. Check your install

Compare your result with the authors' reference, which ships with sraging:

```bash
uv run sraging check mine.json examples/results/itp_c2016_het3_control_female_ref_nocomb.json
```

The first line is the verdict. **PASS** means your install computes what the authors' install computes, within a
tolerance measured on several computers. The line lists what was compared: every categorical field (the shapes, which
ends are set by the box, the checks and warnings, the library versions), the ends the data determine, and the
log-likelihood. It also lists what was **not** compared, and why: ends set by the box, and κ and raw β, which are
never compared because they are not estimates. A PASS checks your install, not a cohort: it says nothing about whether
the model describes your own data.

**FAIL** names each field that differs. A different library version means your install is not the pinned one: run
`uv sync --frozen --extra plots` again. If every difference is a small numeric one on an interval end, your install
may still be usable: see [troubleshooting](troubleshooting.md), "`check` says FAIL on the example cohort". For anything
else, see the same page.

## 3. Make the report

```bash
uv run sraging report mine.json --csv examples/data/itp_c2016_het3_control_female.csv --out my_report
```

This writes `my_report/mine.report.html` and checks every number in it against your result (the last line printed
reads `verify: PASS ...`). Open the HTML file in your browser. It is one file: you can send it or print it.

## 4. Read it

Read [reading the report](reading-the-report.md) before you quote anything. For this cohort, note in particular:

- η is "≥ ... (upper end set by the box ...)": only its lower end is from the data.
- κ and raw β are "representative point on a ridge, not an estimate".
- With `--no-combinations` the report has no r̄/η ("combinations not run"), but β's own ends still answer part of the
  question. On this cohort β's lower end is set by the data (β ≥
  <!-- verify:examples/results/itp_c2016_het3_control_female_ref_nocomb.json:claims.beta.lower:.3g -->0.0106<!-- /verify -->
  per day), so the data rule out "no removal". Step 5 adds r̄/η.

## 5. The full fit, with combinations

The default fit adds the combination claims (η/ε and r̄/η); the report's header calls this mode `lead`. On the
authors' Mac it took <!-- verify:src/sraging/data/costs_008.json:entries.[1].cpu_s:,.0f -->5,866<!-- /verify -->
CPU-seconds, **about 1.6 hours** (one core, so about the same on the clock). Run it when you can leave the computer
working:

```bash
uv run sraging fit-cohort --csv examples/data/itp_c2016_het3_control_female.csv --delta 1 --time-unit days --json full.json
uv run sraging report full.json --csv examples/data/itp_c2016_het3_control_female.csv --out full_report
```

The report now shows the combinations. On this cohort r̄/η is closed, both ends from the data, while κ and raw β are
not determined: removal is measured, through r̄/η ([reading the report](reading-the-report.md), "Is removal measured?").
η/ε's upper end, like η's, is set by the box.

## 6. Your own cohort

Prepare your file by [prepare your data](prepare-data.md), then run step 5's fit on it (the default, with the
combination claims) with your own `--delta` and `--time-unit`, and steps 3 and 4 on its result. Do not use
`--no-combinations` for your own cohort: it leaves out r̄/η, the removal quantity most cohorts determine.
There is no reference to check your own cohort against: the install check in step 2 is what tells you
your install is sound.
