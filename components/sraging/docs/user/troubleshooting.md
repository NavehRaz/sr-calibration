# Troubleshooting

Problems people have met, with what to do. Each entry starts from what you see.

## Installing

**"command not found: uv"**
: Open a new Terminal window after installing uv, so your shell finds it.

**The install stops while installing `jaxlib`**
: Your computer is probably an Intel Mac, for which JAX publishes no package. See [install](install.md).

## Preparing your file

**"age '0' is not > 0" for an animal found dead at the first check**
: With `--delta`, a death at age 0 is allowed; this message means the row is censored (event 0) or you used
  `--continuous`. A death found at the first check gets age 0 with event 1 ([prepare your data](prepare-data.md),
  rules 10 and 11).

**Should I subtract δ from censored animals too?**
: No. Subtract δ from deaths only; a censored animal keeps the last age at which it was seen alive
  ([prepare your data](prepare-data.md), rule 13).

**I fitted the found-dead ages without subtracting δ, and nothing warned me**
: That is expected: no check can see it, and every death is scored one interval late. Fix the file and fit again
  ([prepare your data](prepare-data.md), rule 12).

**"CSV refused" with a list of rows**
: sraging refuses rather than skipping rows. Fix each listed row (a non-numeric cell, a negative age, an event other
  than 0 or 1) and run again.

## Fitting

**Nothing is printed for a long time**
: A fit prints its result only when it finishes. The line starting `cost:` printed first gives the measured time on
  the example cohort; your cohort's cost depends on its data and your machine, not mainly on its size. A stopped fit
  writes nothing and starts again from the beginning. On a Mac, `caffeinate -i` in front of the command keeps the Mac
  awake until it ends ([tutorial](tutorial.md), step 1).

**My small cohort (20 animals) took as long as a large one**
: The cost is in solving the model, not in the number of animals. With few animals most parameters come out "not
  determined"; the report says which.

**"set by the box" in my results**
: That end of the interval was set by the range the fit searches, not by your data. See
  [reading the report](reading-the-report.md) and the box's bounds in [prepare your data](prepare-data.md), rule 21.

**`AGE0_DEATHS` or `FLOORED_DEATHS` fired**
: One such death can decide the whole fit. Refit without those deaths, with a cut-off you state, and compare; if the
  claims change, report both fits and the cut-off ([prepare your data](prepare-data.md), rule 22). The leverage check
  does not test those deaths ([reading the report](reading-the-report.md), "Warnings, checks and leverage").

**`DELTA_GRID` fires on every fit**
: Some ages are not multiples of δ. Check that `--delta` is your checking interval. If your animals were born on
  different days and checked on the same calendar days, their exact ages are right and the warning is expected
  ([prepare your data](prepare-data.md), rule 8).

**A warning says "fit-cohort cannot fit a window until spec 006"**
: That sentence is out of date: this version fits a window. To refit without early deaths, use
  `--window <cut-off> inf --calibrator profile_jax2_w` ([prepare your data](prepare-data.md), rule 22).

**A message cites an id such as D-018, PREREG_C or spec 003**
: Some messages cite the authors' internal notes by id (such as D-018, D-201, PREREG_C or "spec 003"). You can ignore
  the ids: the sentence around them is what matters.

## Checking

**`check` says FAIL on the example cohort**
: The line names each field that differs. A difference in `numpy`, `scipy`, `jax` or `jaxlib` means your install is
  not the pinned one: run `uv sync --frozen --extra plots` again. If every difference line is `numeric` and names an
  interval end (not `loglik`), each with dex at most 0.03 (dex: a difference in log10 units; 0.03 dex is about 7 %,
  see [the words used on these pages](reading-the-report.md#words-used-on-these-pages)), your computer type is not
  one the authors measured. They measured these, as the reference's tolerance file
  `itp_c2016_het3_control_female_ref_nocomb.tau.json` lists them:
  <!-- verify:examples/results/itp_c2016_het3_control_female_ref_nocomb.tau.json:hosts.[0]: -->mac: Apple M5 Pro<!-- /verify -->;
  <!-- verify:examples/results/itp_c2016_het3_control_female_ref_nocomb.tau.json:hosts.[1]: -->epyc9634: AMD EPYC 9634 84-Core Processor (cn117)<!-- /verify -->;
  <!-- verify:examples/results/itp_c2016_het3_control_female_ref_nocomb.tau.json:hosts.[2]: -->epyc7702: AMD EPYC 7702 64-Core Processor (cn652)<!-- /verify -->.
  Your result differs from the reference by less than the tolerance used to compare two people's fits of the same data. Your
  install is usable: continue with the tutorial, and open an issue with the full output.
  Any other FAIL (a library version, a shape, a box flag, a check or warning, the log-likelihood): stop and open an
  issue.

**`check --protocol` says "preparation difference"**
: Your file and the reference's differ in the data themselves (the data fingerprint, a checksum of the sorted
  `age,event` rows: [the words used on these pages](reading-the-report.md#words-used-on-these-pages)), the counts, δ,
  the window, the time unit, the calibrator or the combinations mode. Compare your preparation with the rules in
  [prepare your data](prepare-data.md).

## Making the report

**"report needs the plots extra"**
: Install it: `uv sync --frozen --extra plots`.

**`report` refuses my CSV**
: The CSV must be the one the result was fitted on: the same number of animals, deaths and censored animals, the same
  δ, and, for results fitted by this version, the same data fingerprint. For a windowed fit, give the whole file the
  window was fitted on, not a copy without the rows below the window.

## Still stuck

Open an issue at <https://github.com/NavehRaz/sr-calibration/issues> with the command you ran and its full output.
