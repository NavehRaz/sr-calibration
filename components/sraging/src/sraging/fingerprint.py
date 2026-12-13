"""The data fingerprint `cohort.data_sha256` (spec 008 FR-010; research R2; data-model "FitResult: the new cohort keys").

    sha, unit = data_sha256(cohort.ages, cohort.events, "weeks")     # ages in days when the unit converts

The sha256 of the parsed rows, one ``"<age>,<event>\\n"`` line per row, sorted. ``<age>`` is ``format(age, ".6f")`` in
days when the unit is one `sraging.units` converts (six decimals of a day absorb the float noise of a weeks-to-days
conversion), otherwise in the named unit; ``<event>`` is 1 or 0. Header names and row order do not change it, so a
tester and an author who hold the same animals get equal hashes, and a preparation difference (a Q2 shift, a dropped
row) gives a different one. The window, delta and the calibrator are separate preparation fields.

Written by `sraging fit-cohort` only (the CLI), never by `fit_cohort`: `__init__.py` is a claims-closure file whose
one allowed edit in spec 008 is the version. Outside the claims closure (no closure file imports this module).
"""
from __future__ import annotations

import hashlib

import numpy as np

from sraging.errors import CohortDataError
from sraging.units import UNITS


def data_sha256(ages, events, unit) -> tuple[str, str]:
    """(sha256 hex, data_unit) of the rows (`ages`, `events`) read in `unit`; data_unit is "days" when `unit` converts
    to days, else `unit` as given. Refuses an event other than 0 or 1 by name."""
    a = np.asarray(ages, dtype=float).ravel()
    e = np.asarray(events).ravel()
    if a.shape != e.shape:
        raise CohortDataError(f"data_sha256: {a.size} ages but {e.size} events")
    bad = sorted({str(x) for x in e.tolist() if x not in (0, 1)})
    if bad:
        raise CohortDataError(f"data_sha256: every event must be 1 (death) or 0 (censored); got {', '.join(bad)}")
    days_per = UNITS.get(unit) if isinstance(unit, str) else None
    if days_per is not None:
        a, data_unit = a * days_per, "days"
    else:
        data_unit = unit
    lines = sorted(f"{format(float(x), '.6f')},{int(y)}\n" for x, y in zip(a, e))
    return hashlib.sha256("".join(lines).encode()).hexdigest(), data_unit
