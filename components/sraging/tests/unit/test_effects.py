"""Spec 007 T005 (FR-005, FR-006; data-model "Coordinate" and "ParameterMap.comparison"; research R2, R3; VIII).

The effect role, lifted from 006b's reservation, and the comparison map:

- **The role.** `Coordinate(role="effect")` is a log fold-change on m = exp(delta): transform "log" only, named
  `delta_<p>` for p in (eta, beta, epsilon, kappa, A), default box ln[0.05, 20] = +-2.995732273553991 in z. An identity
  transform is refused, xc and h_ext directions are refused naming their tasks, and a fixed effect (role "fixed", named
  `delta_<p>`) must lie in its box.
- **`ParameterMap.comparison(control, arm, directions=..., window=..., mode=...)`.** Columns: theta_C's four log
  coordinates, then one `delta_<p>` per listed direction (canonical order). The control's rows read theta_C. The arm's
  SR rows read theta_C too, and the arm carries all five segment slots `seg:<p>` on the one window; a listed direction's
  slot reads its delta, an unlisted one reads nothing and sits at delta = 0 (m = 1): never left out (R3, one mesh).
  `mode="fixed"` fixes theta_C at given values. Dependent free columns raise (VIII).

Fit-free: maps only, no Evaluator is built.
"""
import math

import numpy as np
import pytest

from sraging import Cohort
from sraging.compat.v033.estimator import box_for
from sraging.errors import UnsupportedOptionError
from sraging.inference.coords import (DIRECTIONS, EFFECT_BOX, SLOTS, SR_NAMES, Coordinate, ParameterMap)

RNG = np.random.default_rng(7)
TC = np.sort(np.floor(RNG.gamma(9.0, 14.0, 200)) + 1.0)
EC = (RNG.random(200) < 0.9).astype(int)
TT = np.sort(np.floor(RNG.gamma(9.0, 16.0, 120)) + 1.0)
ET = (RNG.random(120) < 0.9).astype(int)
CONTROL = Cohort.from_arrays(TC, EC, delta=1.0, name="control")
ARM = Cohort.from_arrays(TT, ET, delta=1.0, name="arm")
THETA = {"eta": 6e-4, "beta": 0.08, "epsilon": 8e-3, "kappa": 0.1}
LN20 = 2.995732273553991


# ---- the role ---------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("p", DIRECTIONS)
def test_an_effect_is_accepted_log_with_the_default_box(p):
    c = Coordinate(f"delta_{p}", role="effect")
    assert c.transform == "log" and c.role == "effect" and c.value is None
    assert c.box == EFFECT_BOX == (0.05, 20.0)
    assert math.log(EFFECT_BOX[1]) == LN20 and math.log(EFFECT_BOX[0]) == -LN20     # +-2.995732273553991 in z


def test_the_effect_box_in_z_is_plus_minus_ln20():
    pm = ParameterMap.comparison(CONTROL, ARM, directions=("beta",), window=(60.0, None))
    assert pm.z_bounds()["delta_beta"] == (-LN20, LN20)


def test_an_effect_takes_a_stated_box():
    assert Coordinate("delta_eta", "log", (0.5, 2.0), "effect").box == (0.5, 2.0)


def test_an_identity_transform_on_an_effect_is_refused():
    with pytest.raises(UnsupportedOptionError, match="log") as ex:
        Coordinate("delta_beta", "identity", (-3.0, 3.0), "effect")
    assert ex.value.option == "effect"


@pytest.mark.parametrize("p,tasks", [("xc", ("[T-ENGINE-XC-PROGRAM-CACHE]", "[T-ENGINE-XC-WINDOWS-DT]", "007b")),
                                     ("h_ext", ("[T-ENGINE-XC-PROGRAM-CACHE]", "[T-ENGINE-XC-WINDOWS-DT]", "007b"))])
def test_xc_and_h_ext_directions_are_refused_by_name(p, tasks):
    for kw in (dict(role="effect"), dict(role="fixed", value=1.0)):
        with pytest.raises(UnsupportedOptionError) as ex:
            Coordinate(f"delta_{p}", **kw)
        assert ex.value.option == p
        for t in tasks:
            assert t in str(ex.value)


@pytest.mark.parametrize("name", ["log_hr", "delta_", "delta_gamma", "beta"])
def test_an_effect_not_named_delta_of_a_direction_is_refused(name):
    with pytest.raises(UnsupportedOptionError, match="delta_") as ex:
        Coordinate(name, role="effect")
    assert ex.value.option == "effect"


def test_an_effect_carries_no_value():
    """An effect is estimated; a pinned one is a fixed coordinate named delta_<p>."""
    with pytest.raises(UnsupportedOptionError, match="fixed") as ex:
        Coordinate("delta_beta", role="effect", value=1.0)
    assert ex.value.option == "value"


def test_a_fixed_effect_lies_in_its_box():
    c = Coordinate("delta_beta", role="fixed", value=2.0)
    assert c.box == EFFECT_BOX and c.transform == "log" and c.value == 2.0
    for edge in EFFECT_BOX:                                            # inclusive, in m's units
        assert Coordinate("delta_kappa", role="fixed", value=edge).value == edge
    with pytest.raises(ValueError, match="outside its box"):
        Coordinate("delta_beta", role="fixed", value=25.0)             # m = 25 > 20
    with pytest.raises(ValueError, match="outside its box"):
        Coordinate("delta_A", role="fixed", value=0.04)
    with pytest.raises(ValueError, match="outside its box"):
        Coordinate("delta_eta", "log", (0.5, 2.0), "fixed", value=3.0)
    with pytest.raises(UnsupportedOptionError, match="log"):
        Coordinate("delta_eta", "identity", (-1.0, 1.0), "fixed", value=0.0)


def test_joint_refuses_an_effect_coordinate():
    """`joint` builds selection rows: an effect alone would be a treated theta = m. The comparison map builds it."""
    coords = [Coordinate(p, role="nuisance") for p in SR_NAMES] + [Coordinate("delta_beta", role="effect")]
    rows = {"C": {p: p for p in SR_NAMES}, "T": {**{p: p for p in SR_NAMES}, "beta": "delta_beta"}}
    with pytest.raises(UnsupportedOptionError, match="comparison") as ex:
        ParameterMap.joint({"C": CONTROL, "T": ARM}, coords=coords, rows=rows)
    assert ex.value.option == "delta_beta"


# ---- the comparison map ----------------------------------------------------------------------------------------
def _z(pm, **deltas):
    return pm.pack({**THETA, **{f"delta_{p}": m for p, m in deltas.items()}})


def test_columns_are_theta_c_then_one_delta_per_listed_direction_in_canonical_order():
    pm = ParameterMap.comparison(CONTROL, ARM, directions=("A", "beta"), window=(60.0, None))
    assert pm.names == ("eta", "beta", "epsilon", "kappa", "delta_beta", "delta_A")
    assert [c.role for c in pm.coords] == ["nuisance"] * 4 + ["effect"] * 2
    assert all(c.transform == "log" for c in pm.coords)
    box = box_for(300.0)
    assert {c.name: c.box for c in pm.coords[:4]} == {p: box[p] for p in SR_NAMES}   # v0.3.3's boxes for theta_C
    assert pm.labels == ("control", "arm") and pm.cohorts == (CONTROL, ARM)
    claimed = ParameterMap.comparison(CONTROL, ARM, directions=("eta",), window=(60.0, None), theta_role="claimed")
    assert [c.role for c in claimed.coords] == ["claimed"] * 4 + ["effect"]
    every = ParameterMap.comparison(CONTROL, ARM, directions=DIRECTIONS, window=(60.0, 110.0))
    assert every.names == SR_NAMES + tuple(f"delta_{p}" for p in DIRECTIONS)


def test_the_null_map_has_no_effect_column_and_still_carries_the_five_slots():
    pm = ParameterMap.comparison(CONTROL, ARM, directions=(), window=(60.0, None))
    assert pm.names == SR_NAMES
    assert pm.slots == ((), SLOTS) and pm.window == (60.0, math.inf)
    assert pm.slot_values(_z(pm)) == {"arm": {s: 1.0 for s in SLOTS}}


def test_the_controls_rows_read_theta_c():
    pm = ParameterMap.comparison(CONTROL, ARM, directions=("beta", "kappa"), window=(60.0, None))
    z = _z(pm, beta=1.5, kappa=0.7)
    assert pm.cohort_inputs(z, 0).tobytes() == z[:4].tobytes()          # control: theta_C's bytes, no slots
    assert pm.cohort_rows(0) == (0, 1, 2, 3)
    assert pm.thetas(z)["control"] == pytest.approx(THETA, rel=1e-15)
    assert pm.thetas(z)["arm"] == pm.thetas(z)["control"]              # the arm's SR rows read theta_C too


def test_the_arm_carries_all_five_slots_on_the_window_with_unlisted_ones_pinned_at_zero():
    pm = ParameterMap.comparison(CONTROL, ARM, directions=("beta", "A"), window=(60.0, 110.0))
    assert pm.slots == ((), SLOTS) and SLOTS == ("seg:eta", "seg:beta", "seg:epsilon", "seg:kappa", "seg:A")
    assert pm.window == (60.0, 110.0)
    z = _z(pm, beta=1.5, A=0.6)
    x = pm.cohort_inputs(z, 1)                                          # SR four, then the slots (log m)
    assert x.shape == (9,)
    assert x[:4].tobytes() == z[:4].tobytes()
    assert x[4:].tolist() == [0.0, z[4], 0.0, 0.0, z[5]]                # delta's own bytes; unlisted at 0
    assert len(pm.cohort_rows(1)) == 9
    sv = pm.slot_values(z)["arm"]
    assert sv["seg:eta"] == sv["seg:epsilon"] == sv["seg:kappa"] == 1.0
    assert sv["seg:beta"] == pytest.approx(1.5, rel=1e-15) and sv["seg:A"] == pytest.approx(0.6, rel=1e-15)
    assert pm.log_theta(z).shape == (4 + 4 + 5,)                        # every row: SR rows, then slot rows


def test_a_window_without_an_end_is_open_and_chronic_is_t0_zero():
    assert ParameterMap.comparison(CONTROL, ARM, directions=("eta",), window=(60, math.inf)).window == (60.0, math.inf)
    pm = ParameterMap.comparison(CONTROL, ARM, directions=("eta", "beta"), window=(0, None))
    assert pm.window == (0.0, math.inf) and pm.slots == ((), SLOTS)     # chronic: A's slot carried, pinned


def test_mode_fixed_fixes_theta_c():
    pm = ParameterMap.comparison(CONTROL, ARM, directions=("beta",), window=(60.0, None), mode="fixed",
                                 theta_C=THETA)
    assert [c.role for c in pm.coords] == ["fixed"] * 4 + ["effect"]
    assert {c.name: c.value for c in pm.coords[:4]} == THETA
    z = pm.pack({"delta_beta": 1.25})                                   # the fixed values fill in
    assert pm.thetas(z)["control"] == pytest.approx(THETA, rel=1e-15)
    with pytest.raises(UnsupportedOptionError, match="theta_C"):
        ParameterMap.comparison(CONTROL, ARM, directions=("beta",), window=(60.0, None), mode="fixed")
    with pytest.raises(UnsupportedOptionError, match="theta_C"):
        ParameterMap.comparison(CONTROL, ARM, directions=("beta",), window=(60.0, None), theta_C=THETA)
    with pytest.raises(UnsupportedOptionError, match="theta_role"):
        ParameterMap.comparison(CONTROL, ARM, directions=("beta",), window=(60.0, None), mode="fixed",
                                theta_C=THETA, theta_role="claimed")
    with pytest.raises(UnsupportedOptionError) as ex:
        ParameterMap.comparison(CONTROL, ARM, directions=("beta",), window=(60.0, None), mode="pooled")
    assert ex.value.option == "mode"
    with pytest.raises(UnsupportedOptionError) as ex:
        ParameterMap.comparison(CONTROL, ARM, directions=("beta",), window=(60.0, None), mode="fixed",
                                theta_C={"eta": 6e-4, "beta": 0.08, "epsilon": 8e-3})
    assert ex.value.option == "kappa"
    with pytest.raises(ValueError, match="outside its box"):                # theta_C inside v0.3.3's box
        ParameterMap.comparison(CONTROL, ARM, directions=("beta",), window=(60.0, None), mode="fixed",
                                theta_C={**THETA, "kappa": 1e6})


def test_dependent_free_columns_raise():
    """VIII: none occur among the comparison's change sets (M11), so a repeated direction is refused and a hand-built
    map whose two free columns feed only one slot row raises."""
    with pytest.raises(UnsupportedOptionError, match="twice"):
        ParameterMap.comparison(CONTROL, ARM, directions=("beta", "beta"), window=(60.0, None))
    pm = ParameterMap.comparison(CONTROL, ARM, directions=("beta",), window=(60.0, None))
    coords = pm.coords + (Coordinate("delta_kappa", role="effect"),)
    A = np.zeros((pm.A.shape[0], len(coords)))
    A[:, :5] = pm.A
    A[4 + 4 + 1, 5] = 1.0                                               # delta_kappa also feeds seg:beta only
    with pytest.raises(UnsupportedOptionError, match="degenerate") as ex:
        ParameterMap(coords=coords, cohorts=pm.cohorts, rows=pm.rows, A=A, b=pm.b, labels=pm.labels,
                     slots=pm.slots, window=pm.window)
    assert ex.value.option == "degenerate"


def test_a_hand_built_map_with_the_comparisons_structure_is_the_comparison_map():
    pm = ParameterMap.comparison(CONTROL, ARM, directions=("epsilon",), window=(60.0, 110.0))
    again = ParameterMap(coords=pm.coords, cohorts=pm.cohorts, rows=pm.rows, A=pm.A, b=pm.b, labels=pm.labels,
                         slots=pm.slots, window=pm.window)
    z = _z(pm, epsilon=1.3)
    assert again.log_theta(z).tobytes() == pm.log_theta(z).tobytes()
    assert not pm.is_identity


@pytest.mark.parametrize("bad,match", [(dict(slots=((), ("seg:xc",))), "seg:xc"),
                                       (dict(slots=((), ("seg:beta", "seg:beta"))), "twice"),
                                       (dict(window=None), "window"),
                                       (dict(slots=((), ())), "window")])
def test_the_slot_structure_is_validated(bad, match):
    pm = ParameterMap.comparison(CONTROL, ARM, directions=(), window=(60.0, None))
    kw = dict(coords=pm.coords, cohorts=pm.cohorts, rows=pm.rows, A=pm.A, b=pm.b, labels=pm.labels,
              slots=pm.slots, window=pm.window)
    kw.update(bad)
    if "slots" in bad and bad["slots"] == ((), ()):
        kw["A"], kw["b"] = pm.A[:8], pm.b[:8]
    elif "slots" in bad:
        n = 8 + len(bad["slots"][1])
        kw["A"], kw["b"] = np.zeros((n, 4)), np.zeros(n)
        kw["A"][:8] = pm.A[:8]
    with pytest.raises(UnsupportedOptionError, match=match):
        ParameterMap(**kw)


@pytest.mark.parametrize("window,match", [((0.0, None), "chronic A"), ((0.0, 200.0), "chronic A")])
def test_a_with_t0_zero_is_refused(window, match):
    with pytest.raises(UnsupportedOptionError, match=match) as ex:
        ParameterMap.comparison(CONTROL, ARM, directions=("A",), window=window)
    assert ex.value.option == "A"


@pytest.mark.parametrize("window,option,match", [((100.0, 100.0), "window", "t1"), ((100.0, 50.0), "window", "t1"),
                                                 ((-1.0, None), "window", "t0"),
                                                 (((60.0, 100.0), (150.0, 200.0)), "windows",
                                                  r"\[T-INTERV-INTERMITTENT\]"),
                                                 ((60.0,), "window", "pair")])
def test_bad_windows_are_refused(window, option, match):
    with pytest.raises(UnsupportedOptionError, match=match) as ex:
        ParameterMap.comparison(CONTROL, ARM, directions=("beta",), window=window)
    assert ex.value.option == option


def test_the_map_refuses_what_the_comparison_cannot_hold():
    """data-model: units must match; per-row delta, entry ages and fit windows are refused by name."""
    months = Cohort.from_arrays(TT, ET, delta=1.0, time_unit="months")
    with pytest.raises(UnsupportedOptionError, match="units") as ex:
        ParameterMap.comparison(CONTROL, months, directions=("beta",), window=(60.0, None))
    assert ex.value.option == "time_unit"
    per_row = Cohort.from_arrays(TT, ET, delta=np.ones(TT.size))
    with pytest.raises(UnsupportedOptionError, match="per-row delta"):
        ParameterMap.comparison(CONTROL, per_row, directions=("beta",), window=(60.0, None))
    entry = Cohort.from_arrays(TT, ET, delta=1.0, entry=np.zeros(TT.size))
    with pytest.raises(UnsupportedOptionError, match=r"\[T-ENGINE-WINDOW\]"):
        ParameterMap.comparison(entry, ARM, directions=("beta",), window=(60.0, None))
    fitwin = Cohort.from_arrays(TT, ET, delta=1.0, window=(20.0, 400.0))
    with pytest.raises(UnsupportedOptionError, match=r"\[T-ENGINE-WINDOW\]"):
        ParameterMap.comparison(CONTROL, fitwin, directions=("beta",), window=(60.0, None))
    with pytest.raises(UnsupportedOptionError) as ex:
        ParameterMap.comparison(CONTROL, ARM, directions="beta", window=(60.0, None))
    assert ex.value.option == "positional"
    with pytest.raises(UnsupportedOptionError) as ex:
        ParameterMap.comparison(CONTROL, ARM, directions=("gamma",), window=(60.0, None))
    assert ex.value.option == "gamma"


def test_each_cohort_keeps_its_own_delta():
    weekly = Cohort.from_arrays(np.ceil(TT / 7.0) * 7.0, ET, delta=7.0, name="weekly")
    pm = ParameterMap.comparison(CONTROL, weekly, directions=("beta",), window=(63.0, None))
    assert pm.cohorts[0].delta == 1.0 and pm.cohorts[1].delta == 7.0
