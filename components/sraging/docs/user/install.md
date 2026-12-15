# Install sraging

sraging fits the SR (saturating-removal) model of ageing to a survival cohort. This page installs it and checks that
it runs. It takes about five minutes, most of it downloading.

## What you need

- **A Mac with Apple Silicon (M1 or later) or a Linux computer (x86_64).** Other computers are **not supported**:
  - **Intel Macs:** sraging needs JAX, and JAX publishes no package for Intel Macs at the version sraging pins
    (jaxlib 0.11.1), so the install fails.
  - **Windows and Linux on ARM:** JAX has packages for them, but sraging has never been run or tested there. It may
    install; its results there are unchecked.
- **git**, to download the code. On a Mac, typing `git` in the Terminal offers to install it.
- **uv**, which installs the right Python and every library for you. If you do not have it:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

  Then open a new Terminal window, so the `uv` command is found.

You do not need to install Python yourself: uv downloads Python 3.14 for sraging.

## Install

```bash
git clone --branch rc https://github.com/NavehRaz/sr-calibration
cd sr-calibration/components/sraging
uv sync --frozen --extra plots
```

This version is a release candidate, and a candidate is on the branch `rc`: without `--branch rc` you get an older
version, without these pages or the tutorial's reference files. `--frozen` installs exactly the library versions the
authors tested. `--extra plots` adds the plotting library the report needs.

## Check that it runs

```bash
uv run sraging --version
uv run sraging --help
```

The first prints the installed version, for example `sraging 0.2.0` (a release candidate adds `rc` and a number, such as `0.2.0rc2`). The second lists six commands:
`fit-cohort`, `fit-set`, `clean`, `compare`, `check` and `report`. These pages cover four of them: `fit-cohort` fits
one cohort, `check` compares your result with a reference, `report` writes a report you can open in a browser, and
`compare` compares a treated group with its control (experimental). The other two are described in the
[component README](../../README.md): `fit-set` fits many cohorts at once (its section "Fit many cohorts at once") and
`clean` flags cages whose survival stands apart from the other cages of their cohort (the section "Cleaning cages").

Every command on these pages starts with `uv run`, run from the `components/sraging` folder.

## Next

Fit the example cohort and check your install against the authors' result: [the tutorial](tutorial.md).

## Problems

- **"command not found: uv"**: open a new Terminal window after installing uv.
- **The install stops on `jaxlib`**: your computer is an Intel Mac (see above).
- Anything else: [troubleshooting](troubleshooting.md), or open an issue at
  <https://github.com/NavehRaz/sr-calibration/issues>.
