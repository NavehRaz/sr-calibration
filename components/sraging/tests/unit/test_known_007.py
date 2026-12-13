"""K1's checks (tools/known_007.py; tasks T028, T029; spec User Story 3 as corrected at T029): the chronic exact answers,
the windowed brute-force argmax, the interval comparison and its plant. Synthetic numbers only; no fit runs here."""
import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "tools"))
import known_007 as K  # noqa: E402


def test_the_chronic_exact_answers_on_the_actual_meshes():
    """T031 (Naveh 2026-11-27): delta-hat and Lambda exact; the joint maximum at least the reference point's value on
    the actual meshes and within 1e-3 per cohort-equivalent of it (J's grid moves the doubled cohort's optimum)."""
    assert K.check_chronic(delta_hat=3e-5, ll_null=-3000.0, ll_ref=-3000.002, lam=1e-7)["pass"]
    assert not K.check_chronic(delta_hat=2e-4, ll_null=-3000.0, ll_ref=-3000.0, lam=0.0)["pass"]
    assert not K.check_chronic(delta_hat=0.0, ll_null=-3000.00001, ll_ref=-3000.0, lam=0.0)["pass"]   # below the ref
    assert not K.check_chronic(delta_hat=0.0, ll_null=-2999.99, ll_ref=-3000.0, lam=0.0)["pass"]      # 0.01 > 3e-3
    assert not K.check_chronic(delta_hat=0.0, ll_null=-3000.0, ll_ref=-3000.0, lam=1e-4)["pass"]


def test_the_windowed_fit_must_be_the_grids_argmax():
    """The joint delta-hat sits at the grid's argmax (within the 0.01 resolution) and its ll is not beaten by more than
    1e-3 nats; a joint fit that stopped 0.03 short of the optimum (planted) fails."""
    vs = 0.12 + 0.01 * np.arange(-4, 5)
    ll = -2000.0 - 40.0 * (vs - 0.12) ** 2
    rows = list(zip(vs.tolist(), ll.tolist()))
    assert K.check_grid(0.12, -2000.0, rows)["pass"]
    short = K.check_grid(0.09, -2000.0 - 40 * 0.03 ** 2, [(v + 0.0, l) for v, l in rows])
    assert not short["pass"]
    beaten = K.check_grid(0.12, -2000.01, rows)
    assert not beaten["pass"] and beaten["max_gain_nats"] > 1e-3


def test_the_interval_comparison_and_its_plant():
    walk, brute = (0.05, 0.31), (0.052, 0.309)
    assert K.compare_intervals(walk, brute)["pass"]
    assert not K.compare_intervals(walk, (0.10, 0.27))["pass"]
    assert K.compare_intervals((math.nan, 0.3), (math.nan, 0.3005))["pass"]
    assert not K.compare_intervals((math.nan, 0.3), (0.0, 0.3))["pass"]          # a NaN end must match


def test_the_brute_force_grid_concentrates_at_the_finite_ends():
    """T031: 21 points at the walked ends (+-0.2 each) plus delta-hat; K1's first run spread them over 3.5 in delta."""
    vs = K.brute_grid((0.1, 0.5), delta_hat=0.3)
    assert vs[0] == pytest.approx(-0.1) and vs[-1] == pytest.approx(0.7) and 0.3 in vs and np.all(np.diff(vs) > 0)
    one = K.brute_grid((math.nan, 0.01), delta_hat=-2.99)
    assert np.max(np.diff(one[1:])) <= 0.022 and one[-1] == pytest.approx(0.21)       # spacing 0.02 at the end
    flat = K.brute_grid((math.nan, math.nan), delta_hat=0.0)
    assert len(flat) == 21


def test_a_tied_argmax_passes_on_a_flat_profile():
    """K1's first run: a flat windowed profile (beta negligible) had every grid point tied within 1e-10 nats; np.argmax
    took the first and the check read an offset. The joint delta-hat is a tied argmax."""
    vs = 0.0 + 0.01 * np.arange(-4, 5)
    rows = [(float(v), -1000.0 + 1e-11 * k) for k, v in enumerate(vs)]
    assert K.check_grid(0.0, -1000.0, rows)["pass"] and K.check_grid(0.0, -1000.0, rows)["tied_argmax"]


def test_the_verdict_needs_every_case_both_intervals_and_the_plant():
    case_ok = {"check": {"pass": True}}
    iv = {"walk": [0.1, 0.4], "walk_verdict": "identified", "brute": [0.1, 0.4], "brute_verdict": "identified",
          "compare": {"pass": True}, "plant": {"pass": False}, "cpu_s": 1.0, "has_finite_end": True}
    rows = {"chronic": {"cases": {"eta@chronic": case_ok}, "grid_offset_nats": 5.7e-3},
            "open": {"cases": {"eta@open": case_ok}}, "finite": {"cases": {"eta@finite": case_ok}},
            "iv_epsilon_chronic": dict(iv), "iv_A_open": dict(iv)}
    assert K.known_verdict(rows)["status"] == "pass"
    bad = {**rows, "iv_A_open": {**iv, "plant": {"pass": True}}}
    assert K.known_verdict(bad)["status"] == "fail" and not K.known_verdict(bad)["plant_failed_first"]
    assert K.known_verdict({k: v for k, v in rows.items() if k != "open"})["status"] == "incomplete"


def test_the_windowed_grid_stays_inside_the_effects_box():
    """The mini dev run's failure: delta_kappa at its low box edge put grid points outside the box. At the edge the grid
    is one-sided (5 points, all inside); in the interior it has 9."""
    edge = K.grid_in_box(math.log(0.05))
    assert len(edge) == 5 and np.all(edge >= math.log(0.05))
    assert len(K.grid_in_box(0.1)) == 9
    rows = [(float(v), -1000.0 + float(v)) for v in edge]                      # rising toward the edge... from above
    assert K.check_grid(float(edge[-1]), -1000.0 + float(edge[-1]), rows)["pass"]
