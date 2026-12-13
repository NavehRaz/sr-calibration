"""The data fingerprint `cohort.data_sha256` (spec 008 FR-010, research R2, data-model "FitResult: the new cohort
keys"; tasks T007, T013).

The sha256 of the parsed rows, one "<age>,<event>\\n" line per row, sorted; ages in days to six decimals when the unit
converts, else in the named unit. Header names and row order do not move it; a Q2 shift (deaths only, by delta) does,
while every count stays equal (sr-naveh B1).
"""
import hashlib
import os

import numpy as np
import pytest

from sraging.cohort import Cohort
from sraging.errors import CohortDataError
from sraging.fingerprint import data_sha256

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
PUBLIC = os.path.join(REPO, "examples", "data", "itp_c2016_het3_control_female.csv")
#: the public example (--delta 1 --time-unit days), computed from the raw CSV with the stdlib alone (T007)
PUBLIC_SHA256 = "52f4570d70993b771f04b911755805ffe078e782b20d36e94cea07e6d2af105e"

AGES = np.array([3.0, 5.0, 8.0, 8.0, 12.5])
EVENTS = np.array([1, 0, 1, 1, 0])


def reference(ages_days, events) -> str:
    lines = sorted(f"{format(float(a), '.6f')},{int(e)}\n" for a, e in zip(ages_days, events))
    return hashlib.sha256("".join(lines).encode()).hexdigest()


def test_the_canonical_form():
    sha, unit = data_sha256(AGES, EVENTS, "days")
    assert unit == "days" and sha == reference(AGES, EVENTS)


def test_weeks_and_days_of_the_same_animals_hash_equal():
    sha_d, u_d = data_sha256(AGES * 7.0, EVENTS, "days")
    sha_w, u_w = data_sha256(AGES, EVENTS, "weeks")
    assert (sha_d, u_d) == (sha_w, u_w) and u_w == "days"


def test_a_unit_that_does_not_convert_is_hashed_in_its_own_name():
    sha, unit = data_sha256(AGES, EVENTS, "input units")
    assert unit == "input units" and sha == reference(AGES, EVENTS)
    assert data_sha256(AGES, EVENTS, "days")[1] != unit


def test_row_order_does_not_move_it():
    perm = np.array([4, 2, 0, 3, 1])
    assert data_sha256(AGES[perm], EVENTS[perm], "days") == data_sha256(AGES, EVENTS, "days")


def test_header_names_do_not_move_it(tmp_path):
    a, b = tmp_path / "a.csv", tmp_path / "b.csv"
    a.write_text("death times,events\n3,1\n5,0\n8,1\n")
    b.write_text("age,status\n8,1\n3,1\n5,0\n")
    ca, cb = (Cohort.from_csv(str(p), delta=1.0) for p in (a, b))
    assert data_sha256(ca.ages, ca.events, "days") == data_sha256(cb.ages, cb.events, "days")


def test_the_q2_plant_shifts_the_hash_and_not_the_counts():
    """Every death shifted by delta and censored rows not (Q2 done wrong): counts equal, fingerprint different."""
    delta = 1.0
    shifted = np.where(EVENTS == 1, AGES - delta, AGES)
    assert (shifted.size, int(EVENTS.sum())) == (AGES.size, int(EVENTS.sum()))
    assert data_sha256(shifted, EVENTS, "days")[0] != data_sha256(AGES, EVENTS, "days")[0]


def test_one_censored_row_dropped_moves_it():
    keep = np.arange(AGES.size) != 1
    assert data_sha256(AGES[keep], EVENTS[keep], "days")[0] != data_sha256(AGES, EVENTS, "days")[0]


def test_an_event_other_than_zero_or_one_is_refused():
    with pytest.raises(CohortDataError, match="event"):
        data_sha256(AGES, np.array([1, 0, 2, 1, 0]), "days")


def test_the_public_example_is_pinned():
    c = Cohort.from_csv(PUBLIC, delta=1.0)
    assert data_sha256(c.ages, c.events, "days") == (PUBLIC_SHA256, "days")
