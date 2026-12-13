# Source of the test data in this directory

## `itp_plus_age0.csv`

The public example cohort, [`examples/data/itp_c2016_het3_control_female.csv`](../../examples/data/itp_c2016_het3_control_female.csv)
(304 ITP C2016 UM-HET3 control female mice), with **one planted row added**: a death at age 0 (`0.0,1`), written
first. It tests how sraging treats deaths at age 0 (the FLOORED_DEATHS and AGE0_DEATHS checks, spec 002), so the
file has 305 rows. Every other row equals the example file's.

- **Origin:** the Mouse Phenome Database (MPD), project ITP1, file `ITP_C2016_Lifespan.xlsx`, as described in
  [`examples/data/SOURCE.md`](../../examples/data/SOURCE.md).
- **Terms:** MPD's terms of use, quoted in [`examples/data/LICENSE`](../../examples/data/LICENSE): a waiver of copyright
  with a citation requirement, not a named licence. Cite as in [`examples/data/CITATION`](../../examples/data/CITATION).
- The planted row is not data from MPD.

## `jax2_101_SWITCHES.tsv`

The frozen calibrator `mle_profile_jax2` 1.0.1's switch table (`SWITCHES.tsv`, marked FINAL), from the jax2 tree at
commit `6884fc8` (the handoff the port was built from, spec 003b). The port's tests read it. It holds no cohort data;
its origin and terms are in the repository's `NOTICE` with the calibrator snapshots.
