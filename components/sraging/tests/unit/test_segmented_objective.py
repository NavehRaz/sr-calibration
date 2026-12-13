"""Spec 007 T006 (FR-007, FR-010's one mesh; research R3; K4's bytes; data-model "SegmentedCohortObjective").

`SegmentedCohortObjective` runs a cohort on the engine's free segment slots `seg:<p>` (each enters as exp(z) through
`Evaluator._seg_value`), with CohortObjective's two memos keyed on exact z bytes. The JointObjective takes it next to
CohortObjective (the arm carries the comparison's five slots; the control none). Here:

- its value and gradient are the engine Evaluator's with the same segments, byte for byte;
- the JointObjective's value is the sum of the per-cohort values, byte for byte;
- the gradient matches central differences on [t0, inf) and on [t0, t1), within 1e-6 of the gradient's largest entry
  (measured about 1e-8 at h = 1e-5, n 200/120);
- a chronic segment at m = 1 is byte-equal to no segment (the chronic comparison's null is the plain joint value);
- a windowed segment at m = 1 is NOT the no-segment value on GridPolicy("jax2-1.0.1"): the edge becomes a node and BDF2
  restarts there (R3, register D-113). Hence one mesh per comparison: every model carries the five slots;
- the plant: an arm objective built without the window's segments gives a different l at the same theta, so a family
  whose models used their own meshes would see Lambda != 0 at delta = 0; on the one mesh a single at delta = 0 is the
  null's value byte for byte;
- CohortObjective itself (and `_box`) is unchanged since 006b's merge c6f9ed9: G1's bytes
  (tests/unit/test_objective_006b.py runs beside this file in f0).

Tiny cohorts (n 200 and 120), numerics "v1", J's grid; about a dozen compiles, no fit.
"""
import inspect
import math
import os
import subprocess

import numpy as np
import pytest

from sraging import Cohort, SRParams
from sraging.engine.evaluator import Evaluator
from sraging.engine.grid import GridPolicy
from sraging.errors import UnsupportedOptionError
from sraging.inference import objective as O
from sraging.inference.coords import SLOTS, SR_NAMES, Coordinate, ParameterMap
from sraging.inference.objective import (INERT_BOX, CohortObjective, JointObjective, SegmentedCohortObjective,
                                         window_segments)

pytestmark = pytest.mark.engine

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RNG = np.random.default_rng(1)
TC = np.sort(np.floor(RNG.gamma(9.0, 14.0, 200)) + 1.0)
EC = (RNG.random(200) < 0.9).astype(int)
TT = np.sort(np.floor(RNG.gamma(9.0, 16.0, 120)) + 1.0)
ET = (RNG.random(120) < 0.9).astype(int)
CONTROL = Cohort.from_arrays(TC, EC, delta=1.0, name="control")
ARM = Cohort.from_arrays(TT, ET, delta=1.0, name="arm")
NUM = "v1"
GRID = GridPolicy("jax2-1.0.1")
OPEN, FINITE, CHRONIC = (60.0, math.inf), (60.0, 110.0), (0.0, math.inf)
THETA = {"eta": 6e-4, "beta": 0.08, "epsilon": 8e-3, "kappa": 0.1}
M = {"seg:eta": 1.35, "seg:beta": 0.8, "seg:epsilon": 1.25, "seg:kappa": 1.5, "seg:A": 0.75}
#: the FD check's step and its stated tolerance, relative to the gradient's largest entry
FD_STEP = 1e-5
FD_RTOL = 1e-6
INERT = {p: INERT_BOX for p in SR_NAMES}


def seg(cohort, window, slots=SLOTS):
    return SegmentedCohortObjective(cohort, numerics=NUM, grid=GRID, window=window, slots=slots,
                                    box={p: INERT_BOX for p in SR_NAMES + tuple(slots)}, exceptions="raise")


def plain(cohort):
    return CohortObjective(cohort, numerics=NUM, grid=GRID, box=INERT, exceptions="raise")


@pytest.fixture(scope="module")
def objs():
    """One compile per cohort and mesh, shared by every test (as a comparison's 17 models share them)."""
    return {"control": plain(CONTROL), "arm": plain(ARM), "open": seg(ARM, OPEN), "finite": seg(ARM, FINITE),
            "chronic": seg(ARM, CHRONIC)}


def zvec(theta=THETA, m=None, slots=SLOTS):
    """z exactly as the Evaluator's layout packs it (math.log of each value), SR four then the slots."""
    vals = [theta[p] for p in SR_NAMES] + ([] if m is None else [m[s] for s in slots])
    return np.array([math.log(float(v)) for v in vals])


# ---- the objective is the engine's value -------------------------------------------------------------------------
@pytest.mark.parametrize("window", [OPEN, FINITE], ids=["open", "finite"])
def test_value_and_gradient_are_the_evaluators_with_the_same_segments_bytes(objs, window):
    obj = objs["open" if window == OPEN else "finite"]
    ev = Evaluator(ARM, free=SR_NAMES + SLOTS, numerics=NUM, grid=GRID, scheme="bdf2",
                   segments=window_segments(window, SLOTS))
    sv = {s[4:]: M[s] for s in SLOTS}
    v = ev.value(SRParams(**THETA), segment_values=sv)
    z = zvec(m=M)
    assert (-obj.nll(z)).hex() == v.hex()
    vg, gd = ev.value_and_grad(SRParams(**THETA), segment_values=sv)
    nv, ng = obj.nll_grad(z)
    assert (-nv).hex() == vg.hex()
    assert [(-x).hex() for x in ng] == [gd[n].hex() for n in obj.names]
    assert obj.names == SR_NAMES + SLOTS and obj.window == window and obj.slots == SLOTS


def test_the_two_memos_and_the_box_are_cohort_objectives(objs):
    obj = seg(ARM, OPEN)
    z = zvec(m=M)
    a = obj.nll(z)
    b = obj.nll(z)
    assert a == b and (obj.n_f, obj.n_f_calls, obj.n_g, obj.n_g_calls) == (1, 2, 0, 0)
    obj.nll_grad(z)
    obj.nll_grad(z)
    assert (obj.n_f, obj.n_f_calls, obj.n_g, obj.n_g_calls) == (1, 2, 1, 2)     # never answered from the value memo
    assert [r.program for r in obj.archive()] == ["vg", "f"]
    boxed = SegmentedCohortObjective(ARM, numerics=NUM, grid=GRID, window=OPEN, slots=SLOTS,
                                     box={**{p: INERT_BOX for p in SR_NAMES}, **{s: (0.05, 20.0) for s in SLOTS}})
    out = zvec(m={**M, "seg:beta": 25.0})
    assert boxed.nll(out) == np.inf and boxed.n_f_calls == 0                  # +inf before any counter moves
    with pytest.raises(ValueError, match="9"):
        obj.nll(z[:4])


def test_its_refusals():
    with pytest.raises(UnsupportedOptionError, match="seg:xc"):
        seg(ARM, OPEN, slots=("seg:xc",))
    with pytest.raises(UnsupportedOptionError, match="twice"):
        seg(ARM, OPEN, slots=("seg:beta", "seg:beta"))
    with pytest.raises(UnsupportedOptionError, match="slot"):
        seg(ARM, OPEN, slots=())
    with pytest.raises(UnsupportedOptionError, match="t1"):
        seg(ARM, (60.0, 60.0))
    assert [s.window for s in window_segments((0.0, None), SLOTS)] == [(0.0, math.inf)] * 5   # a pinned slot
    with pytest.raises(UnsupportedOptionError, match="box"):
        SegmentedCohortObjective(ARM, numerics=NUM, grid=GRID, window=OPEN, slots=SLOTS, box=INERT)


# ---- the joint value -------------------------------------------------------------------------------------------
def test_the_joint_value_is_the_sum_of_the_per_cohort_values_bytes(objs):
    pm = ParameterMap.comparison(CONTROL, ARM, directions=("beta", "A"), window=OPEN)
    J = JointObjective(pm, numerics=NUM, grid=GRID, exceptions="raise")          # builds its own two objectives
    assert isinstance(J.objectives[0], CohortObjective)
    assert isinstance(J.objectives[1], SegmentedCohortObjective) and J.objectives[1].window == OPEN
    z = pm.pack({**THETA, "delta_beta": 1.4, "delta_A": 0.7})
    ll_c = -objs["control"].nll(pm.cohort_inputs(z, 0))
    ll_a = -objs["open"].nll(pm.cohort_inputs(z, 1))
    assert J.nll(z).hex() == (-(ll_c + ll_a)).hex()
    v, g = J.nll_grad(z)
    vc, gc = objs["control"].nll_grad(pm.cohort_inputs(z, 0))
    va, ga = objs["open"].nll_grad(pm.cohort_inputs(z, 1))
    assert v.hex() == (-((-vc) + (-va))).hex()
    want = np.zeros(len(pm.names))
    for gcoh, rows in ((gc, pm.cohort_rows(0)), (ga, pm.cohort_rows(1))):
        for i, r in enumerate(rows):
            for k, a in pm.terms[r]:
                want[k] += a * gcoh[i]
    assert np.allclose(g, want, rtol=1e-13, atol=0.0)
    assert g.shape == (6,)


@pytest.mark.parametrize("window", [OPEN, FINITE], ids=["open", "finite"])
def test_the_gradient_matches_central_differences(objs, window):
    pm = ParameterMap.comparison(CONTROL, ARM, directions=("eta", "beta", "epsilon", "kappa", "A"), window=window)
    J = JointObjective(pm, numerics=NUM, grid=GRID, exceptions="raise",
                       objectives={"control": objs["control"], "arm": objs["open" if window == OPEN else "finite"]})
    z = pm.pack({**THETA, **{f"delta_{s[4:]}": M[s] for s in SLOTS}})
    v, g = J.nll_grad(z)
    assert v == pytest.approx(J.nll(z), rel=1e-12)        # two programs: they may differ in the last ulp
    scale = float(np.max(np.abs(g)))
    for k, name in enumerate(pm.names):
        dz = np.zeros(z.size)
        dz[k] = FD_STEP
        fd = (J.nll(z + dz) - J.nll(z - dz)) / (2 * FD_STEP)
        assert abs(fd - g[k]) <= FD_RTOL * scale, (name, fd, g[k])


# ---- one mesh (R3) ---------------------------------------------------------------------------------------------
def test_a_chronic_segment_at_m1_is_byte_equal_to_no_segment(objs):
    z4 = zvec()
    assert objs["chronic"].nll(np.concatenate([z4, np.zeros(5)])).hex() == objs["arm"].nll(z4).hex()
    null = ParameterMap.comparison(CONTROL, ARM, directions=(), window=CHRONIC)
    shared = ParameterMap.joint({"control": CONTROL, "arm": ARM}, coords=[Coordinate(p, role="nuisance")
                                                                         for p in SR_NAMES],
                                rows={"control": {p: p for p in SR_NAMES}, "arm": {p: p for p in SR_NAMES}})
    Jn = JointObjective(null, numerics=NUM, grid=GRID, objectives={"control": objs["control"], "arm": objs["chronic"]})
    Js = JointObjective(shared, numerics=NUM, grid=GRID, objectives={"control": objs["control"], "arm": objs["arm"]})
    z = null.pack(THETA)
    assert Jn.nll(z).hex() == Js.nll(shared.pack(THETA)).hex()


@pytest.mark.parametrize("window", [OPEN, FINITE], ids=["open", "finite"])
def test_a_windowed_segment_at_m1_is_not_the_no_segment_value_on_js_grid(objs, window):
    """R3, documented: on J's grid the window's edge becomes a node and BDF2 restarts there (D-113)."""
    z4 = zvec()
    with_seg = objs["open" if window == OPEN else "finite"].nll(np.concatenate([z4, np.zeros(5)]))
    without = objs["arm"].nll(z4)
    assert 1e-5 < abs(with_seg - without) < 1e-2


def test_the_plant_an_arm_without_the_windows_segments_biases_lambda(objs):
    """K4's plant: a null model evaluated without the window's segments, against a single on the one mesh at
    delta = 0, gives Lambda != 0 although nothing changed; on the one mesh it is exactly 0."""
    null = ParameterMap.comparison(CONTROL, ARM, directions=(), window=OPEN)
    single = ParameterMap.comparison(CONTROL, ARM, directions=("kappa",), window=OPEN)
    planted = ParameterMap.joint({"control": CONTROL, "arm": ARM},
                                 coords=[Coordinate(p, role="nuisance") for p in SR_NAMES],
                                 rows={"control": {p: p for p in SR_NAMES}, "arm": {p: p for p in SR_NAMES}})
    one = {"control": objs["control"], "arm": objs["open"]}
    Jnull = JointObjective(null, numerics=NUM, grid=GRID, objectives=one)
    Jsingle = JointObjective(single, numerics=NUM, grid=GRID, objectives=one)
    Jplant = JointObjective(planted, numerics=NUM, grid=GRID, objectives={"control": objs["control"],
                                                                          "arm": objs["arm"]})
    ll_single = -Jsingle.nll(single.pack({**THETA, "delta_kappa": 1.0}))
    assert (2 * (ll_single - (-Jnull.nll(null.pack(THETA))))) == 0.0          # one mesh: Lambda = 0 exactly
    lam_planted = 2 * (ll_single - (-Jplant.nll(planted.pack(THETA))))
    assert abs(lam_planted) > 1e-5                                             # per-model meshes: Lambda != 0


# ---- sharing the compiled objectives -------------------------------------------------------------------------------
def test_the_joint_objective_accepts_shared_objectives_by_label_and_refuses_mismatches(objs):
    pm = ParameterMap.comparison(CONTROL, ARM, directions=("eta",), window=OPEN)
    J = JointObjective(pm, numerics=NUM, grid=GRID, objectives={"control": objs["control"], "arm": objs["open"]})
    assert J.objectives[0] is objs["control"] and J.objectives[1] is objs["open"]
    with pytest.raises(UnsupportedOptionError, match="positional"):
        JointObjective(pm, numerics=NUM, grid=GRID, objectives=(objs["control"], objs["open"]))
    with pytest.raises(UnsupportedOptionError, match="arm"):
        JointObjective(pm, numerics=NUM, grid=GRID, objectives={"control": objs["control"]})
    with pytest.raises(UnsupportedOptionError, match="SegmentedCohortObjective"):
        JointObjective(pm, numerics=NUM, grid=GRID, objectives={"control": objs["control"], "arm": objs["arm"]})
    with pytest.raises(UnsupportedOptionError, match="window"):
        JointObjective(pm, numerics=NUM, grid=GRID, objectives={"control": objs["control"], "arm": objs["finite"]})
    with pytest.raises(UnsupportedOptionError, match="cohort"):
        JointObjective(pm, numerics=NUM, grid=GRID, objectives={"control": objs["arm"], "arm": objs["open"]})
    with pytest.raises(UnsupportedOptionError, match="numerics"):
        JointObjective(pm, numerics="v033", grid=GRID, objectives={"control": objs["control"], "arm": objs["open"]})
    boxed = CohortObjective(CONTROL, numerics=NUM, grid=GRID, box={p: (1e-12, 1e3) for p in SR_NAMES})
    with pytest.raises(UnsupportedOptionError, match="inert"):
        JointObjective(pm, numerics=NUM, grid=GRID, objectives={"control": boxed, "arm": objs["open"]})
    with pytest.raises(UnsupportedOptionError, match="identity"):
        JointObjective(ParameterMap.identity(CONTROL), numerics=NUM, grid=GRID,
                       objectives={"cohort0": objs["control"]})


# ---- G1's bytes ------------------------------------------------------------------------------------------------
def _block(src, header):
    """The text of a top-level `def`/`class` block starting at `header`, up to the next top-level statement."""
    lines = src.splitlines()
    i = next(k for k, ln in enumerate(lines) if ln.startswith(header))
    j = next((k for k in range(i + 1, len(lines)) if lines[k] and not lines[k][0].isspace()
              and not lines[k].startswith(")")), len(lines))
    return "\n".join(lines[i:j]).rstrip()


def test_cohort_objective_is_unchanged_since_006bs_merge():
    """CohortObjective (and `_box`, its box rule) are byte-for-byte the text at c6f9ed9: the identity path keeps G1's
    bytes by construction; SegmentedCohortObjective is a new class beside it."""
    try:
        old = subprocess.run(["git", "show", "c6f9ed9:src/sraging/inference/objective.py"], cwd=REPO,
                             capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError) as ex:
        pytest.skip(f"git cannot show c6f9ed9 here: {ex}")
    new = inspect.getsource(O)
    for header in ("class CohortObjective", "def _box(", "class ArchiveRow"):
        assert _block(new, header) == _block(old, header), header
    for const in ("SR_NAMES", "SCHEME", "CLIP_LO", "CLIP_HI", "EXCEPTIONS", "EVAL_COUNTERS", "WALK_COUNTERS",
                  "COUNTERS", "INERT_BOX"):
        assert _block(new, f"{const} =") == _block(old, f"{const} ="), const
