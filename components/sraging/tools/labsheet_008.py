"""Spec 008's lab sheet and the docs' preparation rules as code (tasks T034; FR-023; research R16).

    sheet = make_sheet(generator.materialize(spec), seed=5)     # a cohort -> the sheet a lab keeps
    sheet.to_csv("sheet.csv")                                    # animal, birth_date, end_date, reason
    ages, events = prepare_by_docs("sheet.csv")                  # what the docs tell a tester to do

The generator's time unit is read as days. Checks are weekly, on dates from a fixed study start; every animal is born
0-6 days before the start (drawn from `seed`), and a death age maps to the next weekly check (the animal is found dead
there), a censored animal to its last-seen check. Two rows are forced when the draw lacks them, so the sheet exercises
the preparation questions: a death at the first check (Q1) and an animal censored at the last check (Q2).

`prepare_by_docs` is the docs' rules as code (prepare-data.md rules 10 to 13): delta = 7 days; a found-dead animal died
after the check before, so its age is its check date minus delta minus its birth date (rule 10), and its event 1; every
animal is seen alive at the study start, a week before the first check, so a death at the first check also takes rule
10, not rule 11's age 0 (which is for an animal not seen alive since birth); a censored animal's age is its last-seen
check minus its birth and its event 0 (rule 13). `Sheet.fingerprint` is `sraging.fingerprint.data_sha256` of that
(ages, events), so a tester's preparation is compared with it. `Sheet.schedule_text()` states the study start and the
checks, as a lab's own records do (T069 R22: the T068 sheet did not, so rule 10 against rule 11 could not be settled
from it).
"""
from __future__ import annotations

import csv
import datetime as dt
import json
import os
import sys
from dataclasses import dataclass, field

import numpy as np

sys.path[:0] = [p for p in (os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"),) if p not in sys.path]

from sraging.fingerprint import data_sha256  # noqa: E402

START_DATE = dt.date(2027, 1, 4)        # a Monday; the fixed study start
DELTA_DAYS = 7                           # the docs' delta: weekly checks
FOUND_DEAD = "found dead at check"
CENSORED = "censored: alive at last check"
COLUMNS = ("animal", "birth_date", "end_date", "reason")


@dataclass(frozen=True)
class Sheet:
    rows: list
    check_dates: list
    fingerprint: str
    start: str = field(default=START_DATE.isoformat())

    def schedule_text(self) -> str:
        """The study's schedule, given to a tester beside the sheet (T069 R22)."""
        return (f"Study start: {self.start}. Every animal was alive and seen on that day.\n"
                f"Checks: every {DELTA_DAYS} days, from {self.check_dates[1]} to {self.check_dates[-1]} "
                f"({len(self.check_dates) - 1} checks). An animal found dead at a check died after the check before "
                f"(after the study start for the first check).\n")

    def to_csv(self, path):
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=COLUMNS)
            w.writeheader()
            w.writerows(self.rows)


def _rows_of(sheet):
    if isinstance(sheet, Sheet):
        return sheet.rows
    if isinstance(sheet, (str, os.PathLike)):
        with open(sheet, newline="") as f:
            return list(csv.DictReader(f))
    return list(sheet)


def prepare_by_docs(sheet):
    """(ages in days, events) by the docs' rules from a Sheet, a sheet CSV path or a list of row dicts."""
    ages, events = [], []
    for i, r in enumerate(_rows_of(sheet)):
        missing = [c for c in COLUMNS if c not in r]
        if missing:
            raise ValueError(f"lab sheet row {i} has no column {', '.join(missing)}")
        if r["reason"] not in (FOUND_DEAD, CENSORED):
            raise ValueError(f"lab sheet row {i}: reason {r['reason']!r} is neither {FOUND_DEAD!r} nor {CENSORED!r}")
        age = (dt.date.fromisoformat(r["end_date"]) - dt.date.fromisoformat(r["birth_date"])).days
        if age <= 0:
            raise ValueError(f"lab sheet row {i}: end_date {r['end_date']} is not after birth_date {r['birth_date']}")
        if r["reason"] == FOUND_DEAD:                 # rule 10 (T069 R21): died after the check before
            age -= DELTA_DAYS
        ages.append(float(age))
        events.append(1 if r["reason"] == FOUND_DEAD else 0)
    return np.asarray(ages), np.asarray(events, dtype=int)


def make_sheet(cohort, seed) -> Sheet:
    """The sheet of a `generator.GeneratedCohort`; deterministic given (cohort, seed)."""
    if not (hasattr(cohort, "death_times") and hasattr(cohort, "events")):
        raise TypeError("make_sheet takes a sraging.generator.GeneratedCohort")
    a = np.asarray(cohort.death_times, float)
    dead = np.asarray(cohort.events) == 1
    n = a.size
    k = np.where(dead, np.maximum(1, np.ceil(a / DELTA_DAYS)), np.maximum(1, np.floor(a / DELTA_DAYS))).astype(int)
    # Q1: a death at the first check
    if not (dead & (k == 1)).any():
        idx = np.flatnonzero(dead)
        if not idx.size:
            raise ValueError("make_sheet: the cohort has no death to place at the first check")
        i = idx[np.argmin(a[idx])]
        k[i] = 1
    # Q2: an animal censored at the last check
    last = int(k.max())
    if last < 2:
        raise ValueError("make_sheet: the cohort ends at the first check; draw a longer-lived cohort")
    if not ((~dead) & (k == last)).any():
        cen = np.flatnonzero(~dead)
        if cen.size:
            k[cen[np.argmax(k[cen])]] = last
        else:
            cand = np.flatnonzero(dead & (k > 1))
            j = cand[np.argmax(k[cand])]
            dead[j] = False
            k[j] = last
    rng = np.random.default_rng(seed)
    offset = rng.integers(0, DELTA_DAYS, size=n)
    order = rng.permutation(n)
    rows = []
    for rank, i in enumerate(order, 1):
        birth = START_DATE - dt.timedelta(days=int(offset[i]))
        end = START_DATE + dt.timedelta(days=DELTA_DAYS * int(k[i]))
        rows.append({"animal": f"A{rank:03d}", "birth_date": birth.isoformat(), "end_date": end.isoformat(),
                     "reason": FOUND_DEAD if dead[i] else CENSORED})
    checks = [(START_DATE + dt.timedelta(days=DELTA_DAYS * j)).isoformat() for j in range(last + 1)]
    ages, events = prepare_by_docs(rows)
    return Sheet(rows=rows, check_dates=checks, fingerprint=data_sha256(ages, events, "days")[0])


# ---------------------------------------------------------------------------------------------- the rehearsal (T066)
#: The rehearsal's cohort (R16; T066). A configuration of sraging-gen-1's point table (the library's K01_P00 point,
#: delta/L = 0.01, censor_frac 0.2), so its grid error is the frozen sweep's; recorded weekly (delta 7 days, L 700
#: days), n = 150, about a fifth censored administratively at the last check. The agent gets only sheet.csv; this spec
#: and the seeds stay in generator_spec.json beside it.
REHEARSAL_SPEC = dict(name="rehearsal_008", rho_eta=2.2434680350647502, rho_beta=0.22189823414589713,
                      rho_eps=0.001995262314968879, kappa=0.1, n=150, L_phys=700.0, seed=20261210, delta=7.0,
                      censor_frac=0.2)
REHEARSAL_SHEET_SEED = 8
REHEARSAL_DIR = os.path.join("specs", "008-interface-release", "review", "rehearsal")


def rehearsal_record(cohort, sheet: Sheet, sheet_seed: int, sheet_sha256: str) -> dict:
    """generator_spec.json: what made the sheet, for the observer and Naveh (never the agent)."""
    import sraging.generator as G
    ev = [1 if r["reason"] == FOUND_DEAD else 0 for r in sheet.rows]
    return {"schema": "sraging.labsheet/1", "task": "specs/008-interface-release/tasks.md T066",
            "generator_version": G.GENERATOR_VERSION, "spec": dict(cohort.spec.__dict__),
            "in_point_table": G.configuration_key(cohort.spec) in [r["key"] for r in json.load(open(G.TABLE_PATH))["rows"]],
            "grid_error": cohort.grid_error, "realised_censored_fraction": cohort.realised_censored_fraction,
            "sheet_seed": sheet_seed, "start": sheet.start, "delta_days": DELTA_DAYS,
            "checks": {"first": sheet.check_dates[1], "last": sheet.check_dates[-1], "n": len(sheet.check_dates) - 1},
            "n": len(sheet.rows), "n_found_dead": sum(ev), "n_censored": len(ev) - sum(ev),
            "fingerprint_by_the_docs": sheet.fingerprint, "sheet_sha256": sheet_sha256,
            "shown_to_the_agent": ["sheet.csv", "schedule.txt"], "not_shown": ["generator_spec.json"],
            "t068": "the T068 rehearsal's agent was given sheet.csv only; schedule.txt and the fingerprint by rules 10 "
                    "and 13 (deaths at the check before) came at T069 (R21, R22); the agent's and the author's CSVs "
                    "equal this fingerprint"}


def write_rehearsal(out_dir: str, spec: dict = REHEARSAL_SPEC, sheet_seed: int = REHEARSAL_SHEET_SEED) -> dict:
    """T066: draw the rehearsal's cohort at the frozen grid, write out_dir/sheet.csv and out_dir/generator_spec.json."""
    import hashlib
    import sraging.generator as G
    cohort = G.materialize(G.CohortSpec(**spec))
    sheet = make_sheet(cohort, seed=sheet_seed)
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "sheet.csv")
    sheet.to_csv(path)
    with open(os.path.join(out_dir, "schedule.txt"), "w") as f:
        f.write(sheet.schedule_text())
    rec = rehearsal_record(cohort, sheet, sheet_seed, hashlib.sha256(open(path, "rb").read()).hexdigest())
    with open(os.path.join(out_dir, "generator_spec.json"), "w") as f:
        json.dump(rec, f, indent=1, sort_keys=True, default=float)
        f.write("\n")
    return rec


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Spec 008's lab sheet (T066): the rehearsal's sheet.csv and its spec")
    ap.add_argument("what", choices=["rehearsal"])
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", REHEARSAL_DIR))
    a = ap.parse_args()
    r = write_rehearsal(os.path.abspath(a.out))
    print(f"[labsheet] {r['n']} animals ({r['n_found_dead']} found dead, {r['n_censored']} censored), checks "
          f"{r['checks']['first']}..{r['checks']['last']} ({r['checks']['n']}); in the point table: {r['in_point_table']}; "
          f"fingerprint {r['fingerprint_by_the_docs'][:12]}; sheet {r['sheet_sha256'][:12]}")
