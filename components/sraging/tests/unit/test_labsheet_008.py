"""Spec 008's lab sheet and the docs' preparation rules as code (tasks T031, T034; FR-023; research R16).

Fit-free: a cohort is drawn with `generator.materialize` on a coarse grid (as test_generator.py does) and turned into a
sheet of dates and reasons."""
import csv
import datetime as dt
import os
import sys

import pytest

import sraging.generator as G
from sraging.fingerprint import data_sha256

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tools"))
import labsheet_008 as LS  # noqa: E402

COARSE = {"N": 300, "dt": 1e-3, "tau_max": 30.0, "Gtol": 1e-12, "nstart": 20, "K": 9}
K01_P00 = dict(rho_eta=2.2434680350647502, rho_beta=0.22189823414589713, rho_eps=0.001995262314968879, kappa=0.1)
BASE = dict(name="t", **K01_P00, n=60, L_phys=800.0, seed=11, delta=1.0, censor_frac=0.2)


@pytest.fixture(scope="module")
def cohort():
    mp = pytest.MonkeyPatch()
    mp.setattr(G, "GRID", dict(COARSE))
    try:
        yield G.materialize(G.CohortSpec(**BASE))
    finally:
        mp.undo()


@pytest.fixture(scope="module")
def sheet(cohort):
    return LS.make_sheet(cohort, seed=5)


def test_one_row_per_animal_with_birth_end_and_reason(sheet, cohort):
    assert len(sheet.rows) == cohort.death_times.size
    for r in sheet.rows:
        assert set(r) == {"animal", "birth_date", "end_date", "reason"}
        assert r["reason"] in (LS.FOUND_DEAD, LS.CENSORED)
        assert dt.date.fromisoformat(r["end_date"]) > dt.date.fromisoformat(r["birth_date"])


def test_checks_are_weekly_from_a_fixed_start(sheet):
    assert sheet.check_dates[0] == LS.START_DATE.isoformat()
    d = [dt.date.fromisoformat(x) for x in sheet.check_dates]
    assert all((b - a).days == 7 for a, b in zip(d, d[1:]))
    assert all(r["end_date"] in sheet.check_dates for r in sheet.rows)   # every end is a check date


def test_a_death_at_the_first_check_and_a_censoring_at_the_last_check(sheet):
    """Q1 and Q2 (FR-023): the lab sheet must exercise the two preparation questions."""
    first, last = sheet.check_dates[0], sheet.check_dates[-1]
    # the first check is the first one after the start: found dead at check 1
    assert any(r["reason"] == LS.FOUND_DEAD and r["end_date"] == sheet.check_dates[1] for r in sheet.rows)
    assert any(r["reason"] == LS.CENSORED and r["end_date"] == last for r in sheet.rows)
    assert first == LS.START_DATE.isoformat()


def test_forced_rows_are_forced_when_the_draw_lacks_them(cohort):
    """Plant: a cohort with no censoring at all still gets one animal censored at the last check."""
    import dataclasses
    import numpy as np
    pure = dataclasses.replace(cohort, events=np.ones_like(cohort.events))
    s = LS.make_sheet(pure, seed=5)
    assert any(r["reason"] == LS.CENSORED and r["end_date"] == s.check_dates[-1] for r in s.rows)
    assert any(r["reason"] == LS.FOUND_DEAD and r["end_date"] == s.check_dates[1] for r in s.rows)


def test_prepare_by_docs_reproduces_the_recorded_fingerprint(sheet):
    ages, events = LS.prepare_by_docs(sheet)
    assert data_sha256(ages, events, "days")[0] == sheet.fingerprint
    assert len(ages) == len(sheet.rows) and set(events) <= {0, 1}


def test_prepare_by_docs_follows_the_docs_rules(sheet):
    """prepare-data.md rules 10 and 13 (T069 R21): found dead -> the check date minus delta minus the birth date, 1;
    censored -> the last-seen check minus the birth date, 0; delta = 7 days. A death at the first check takes rule 10
    too: every animal was seen alive at the study start, a week before."""
    assert LS.DELTA_DAYS == 7
    ages, events = LS.prepare_by_docs(sheet)
    for r, a, e in zip(sheet.rows, ages, events):
        days = (dt.date.fromisoformat(r["end_date"]) - dt.date.fromisoformat(r["birth_date"])).days
        dead = r["reason"] == LS.FOUND_DEAD
        assert a == (days - 7 if dead else days) and e == (1 if dead else 0)
    first = [a for r, a in zip(sheet.rows, ages) if r["end_date"] == sheet.check_dates[1]]
    assert first and all(0 <= a < 7 for a in first)          # the first-check deaths: seen alive at the start


def test_the_schedule_states_the_start_and_the_checks(sheet):
    text = sheet.schedule_text()
    assert sheet.start in text and sheet.check_dates[1] in text and sheet.check_dates[-1] in text
    assert "alive and seen" in text and "every 7 days" in text


def test_prepare_by_docs_reads_the_csv_a_tester_receives(sheet, tmp_path):
    p = tmp_path / "sheet.csv"
    sheet.to_csv(p)
    rows = list(csv.DictReader(open(p)))
    assert set(rows[0]) == {"animal", "birth_date", "end_date", "reason"}   # no fingerprint, no ages in the sheet
    ages, events = LS.prepare_by_docs(p)
    assert data_sha256(ages, events, "days")[0] == sheet.fingerprint


def test_plant_a_dropped_censored_row_changes_the_fingerprint(sheet):
    """Plant (Q2): dropping the censored animals' rows is a preparation difference the fingerprint sees."""
    kept = [r for r in sheet.rows if r["reason"] == LS.FOUND_DEAD]
    ages, events = LS.prepare_by_docs(kept)
    assert data_sha256(ages, events, "days")[0] != sheet.fingerprint


def test_plant_treating_a_censoring_as_a_death_changes_the_fingerprint(sheet):
    flipped = [dict(r, reason=LS.FOUND_DEAD) for r in sheet.rows]
    ages, events = LS.prepare_by_docs(flipped)
    assert data_sha256(ages, events, "days")[0] != sheet.fingerprint


def test_same_seed_same_sheet_and_a_different_seed_differs(cohort):
    a, b, c = LS.make_sheet(cohort, seed=5), LS.make_sheet(cohort, seed=5), LS.make_sheet(cohort, seed=6)
    assert a.rows == b.rows and a.fingerprint == b.fingerprint
    assert a.rows != c.rows


def test_refusals_name_the_thing(sheet):
    with pytest.raises(ValueError, match="reason"):
        LS.prepare_by_docs([dict(sheet.rows[0], reason="vanished")])
    with pytest.raises(ValueError, match="end_date"):
        LS.prepare_by_docs([dict(sheet.rows[0], end_date=sheet.rows[0]["birth_date"])])
    with pytest.raises(TypeError):
        LS.make_sheet(object(), seed=1)


def test_the_rehearsal_sheet_is_redrawn_byte_for_byte_with_its_spec_beside_it(tmp_path, monkeypatch):
    """T066: the committed review/rehearsal/sheet.csv is what the pinned spec and seeds draw at the frozen grid; its
    configuration is in the point table; generator_spec.json records it and is not shown to the agent."""
    import hashlib
    import json
    monkeypatch.setattr(G, "GRID", dict(json.load(open(G.TABLE_PATH))["grid"]))
    rec = LS.write_rehearsal(str(tmp_path))
    repo = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
    committed = os.path.join(repo, LS.REHEARSAL_DIR)
    sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()  # noqa: E731
    assert sha(tmp_path / "sheet.csv") == sha(os.path.join(committed, "sheet.csv")) == rec["sheet_sha256"]
    assert json.load(open(os.path.join(committed, "generator_spec.json")))["sheet_sha256"] == rec["sheet_sha256"]
    assert rec["in_point_table"] and rec["grid_error"]["source"] == "the version's point table"
    assert rec["shown_to_the_agent"] == ["sheet.csv", "schedule.txt"] and rec["n"] == LS.REHEARSAL_SPEC["n"]
    assert open(tmp_path / "schedule.txt").read() == open(os.path.join(committed, "schedule.txt")).read()
    assert json.load(open(os.path.join(committed, "generator_spec.json")))["fingerprint_by_the_docs"] == \
        rec["fingerprint_by_the_docs"]
    rows = list(csv.DictReader(open(tmp_path / "sheet.csv")))
    first, last = rec["checks"]["first"], rec["checks"]["last"]
    assert any(r["end_date"] == first and r["reason"] == LS.FOUND_DEAD for r in rows)       # Q1
    assert any(r["end_date"] == last and r["reason"] == LS.CENSORED for r in rows)          # Q2
