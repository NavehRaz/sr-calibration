"""Spec 006b T005 (research R2; data-model "CohortObjective"): `sraging.inference.objective.CohortObjective` at numerics
"v033" on `GridPolicy("v033")` is v0.3.3's `_Objective` (compat/v033/estimator.py:72-141), request for request.

G1 later asks the walker on this objective to equal `profile_v033` byte for byte, so the objective's contract is the
frozen one exactly: two memos keyed on the z bytes and never answering one from the other; the vectorised clip and the
inclusive box check only in the value path, before any counter or memo; the raw z into both programs; the compile calls
at z = 0 outside the memos and the counters; the same counter names.

Fit-free. Two cohorts, one delta-recorded (tests/unit/data/small_cohort.csv, delta = 1, n = 300) and one exact-time (a
seeded gamma sample, n = 200), each at 6 theta points. The frozen `_Objective(fp_jax, t, e, L, kw, box)` is built
exactly as the frozen `fit` builds it (`solver_grid`, `box_for(300)`, the two compile calls), and both objects are
driven by ONE scripted sequence of `nll` / `nll_grad` requests: each point's programs, repeats, z = 0, a point at each
box bound, points outside the box (one where the clip binds at each end, one NaN). Every returned float is compared by
its bytes, and the counters after every request.
"""
import math
import os

import numpy as np
import pytest

from sraging import Cohort
from sraging.compat.v033 import estimator as V
from sraging.compat.v033 import fp_jax
from sraging.engine.grid import GridPolicy
from sraging.errors import UnsupportedOptionError

pytestmark = pytest.mark.engine

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CSV = os.path.join(REPO, "tests", "unit", "data", "small_cohort.csv")
SR = ("eta", "beta", "epsilon", "kappa")
BOX = V.box_for(300.0)
EVAL = ("n_f", "n_g", "n_f_calls", "n_g_calls")
#: the counters the frozen `fit` reports, in its order (V:648-651)
FROZEN_COUNTERS = ("n_f", "n_g", "n_f_calls", "n_g_calls", "n_fallback", "n_fallback_improved", "n_alt_start",
                   "n_restart", "n_restart_won", "n_restart_skipped", "n_restart_deferred", "n_restart_plateau",
                   "n_polish", "n_polish_improved", "n_polish_moved", "n_polish_extend", "p1_rejections")

#: 6 theta points per cohort: near each cohort's v0.3.3 seed, and one coordinate moved at a time
THETA = {
    "delta": [(1.2e-3, 0.021, 3.6e-3, 1.2e-3), (3.7e-3, 0.021, 3.6e-3, 1.2e-3), (1.2e-3, 6.3e-3, 3.6e-3, 1.2e-3),
              (1.2e-3, 0.021, 1.4e-2, 1.2e-3), (1.2e-3, 0.021, 3.6e-3, 10.0), (1.2e-3, 0.021, 3.6e-3, 0.01)],
    "exact": [(3.0e-4, 1.5e-6, 2.7e-3, 5.0), (3.0e-4, 0.02, 2.7e-3, 1.0), (9.0e-4, 0.02, 2.7e-3, 1.0),
              (3.0e-4, 0.05, 1.0e-2, 1.0), (3.0e-4, 0.02, 2.7e-3, 30.0), (3.0e-4, 0.02, 2.7e-3, 0.01)],
}
KINDS = tuple(THETA)


def cohort(kind) -> Cohort:
    if kind == "delta":
        return Cohort.from_csv(CSV, delta=1.0, name="small_cohort-delta1")
    rng = np.random.default_rng(20261117)
    t = rng.gamma(9.0, 7.0, 200)
    e = (rng.random(200) < 0.85).astype(int)
    return Cohort.from_arrays(t, e, continuous=True, name="gamma-exact")


def frozen(kind, box=None):
    """The frozen object, built as `estimator.fit` builds it (V:561-568) from what profile_v033 passes it."""
    c = cohort(kind)
    t = np.asarray(list(c.ages), float)
    e = np.asarray(list(c.events), int)
    delta = c.delta if c.delta else None
    L, kw, _ = V.solver_grid(t, e, delta)
    obj = V._Objective(fp_jax, t, e, L, kw, V.box_for(300.0) if box is None else box)
    obj.f(np.zeros(4)).block_until_ready()
    obj.vg(np.zeros(4))[0].block_until_ready()
    return obj


def ours(kind, box=None, **kw):
    from sraging.inference.objective import CohortObjective
    return CohortObjective(cohort(kind), numerics="v033", grid=GridPolicy("v033"),
                           box=V.box_for(300.0) if box is None else box, **kw)


def script(kind):
    """[(kind "f" | "vg", z, tag)]: tag "out" marks a request outside the box."""
    pts = [np.log(np.asarray(th, float)) for th in THETA[kind]]
    z1 = pts[0]
    calls = []
    for z in pts:                                   # each program once, then each answered from its own memo
        calls += [("f", z, "in"), ("vg", z, "in"), ("f", z, "in"), ("vg", z, "in")]
    zero = np.zeros(4)
    calls += [("vg", zero, "in"), ("f", zero, "in"), ("f", zero, "in")]    # the value program after vg's memo has z
    for i, p in enumerate(SR):     # each box bound: z = ln b, and the next z outward (the edge, to the ulp)
        for b, outward in zip(BOX[p], (-np.inf, np.inf)):
            z = z1.copy()
            z[i] = math.log(b)
            beyond = z.copy()
            beyond[i] = np.nextafter(z[i], outward)
            calls += [("f", z, "bound"), ("vg", z, "bound"), ("f", z, "bound"), ("f", beyond, "bound")]

    def moved(i, v):
        z = z1.copy()
        z[i] = v
        return z
    out = [moved(0, math.log(1e4)),                 # eta above its box
           moved(3, math.log(300.0) + 1e-9),        # kappa just above its box
           moved(1, -50.0),                         # the clip binds at ln 1e-14: beta = 1e-14, below the box
           moved(3, 50.0),                          # the clip binds at ln 1e6: no overflow, above the box
           moved(2, float("nan"))]                  # NaN fails every comparison
    for z in out:
        calls += [("f", z, "out"), ("f", z, "out")]
    calls += [("vg", out[0], "nobox"), ("vg", out[4], "nobox"), ("vg", out[0], "nobox")]   # nll_grad: no box check
    calls += [("f", pts[2], "in"), ("vg", pts[4], "in"), ("f", zero, "in")]                # late repeats
    return calls


def as_bytes(r):
    """A returned value by its bytes and type (a float's hex loses a NaN's payload; tobytes does not)."""
    if isinstance(r, tuple):
        v, g = r
        return (type(v).__name__, np.float64(v).tobytes(), type(g).__name__, g.dtype.str, g.shape, g.tobytes())
    return (type(r).__name__, np.float64(r).tobytes())


def snap(obj):
    return {k: getattr(obj, k) for k in EVAL}, len(obj._f_cache), len(obj._vg_cache)


def drive(obj, calls):
    out, after = [], []
    for k, z, _tag in calls:
        out.append(obj.nll(z) if k == "f" else obj.nll_grad(z))
        after.append(snap(obj))
    return out, after


def memo_bytes(obj):
    f = [(k, np.float64(v).tobytes()) for k, v in obj._f_cache.items()]
    vg = [(k, np.float64(v).tobytes(), g.dtype.str, g.tobytes()) for k, (v, g) in obj._vg_cache.items()]
    return f, vg


@pytest.fixture(scope="module", params=KINDS)
def run(request):
    kind = request.param
    calls = script(kind)
    fz, oo = frozen(kind), ours(kind, trace=True)
    before = (snap(fz), snap(oo))
    out_f, after_f = drive(fz, calls)
    out_o, after_o = drive(oo, calls)
    return dict(kind=kind, calls=calls, frozen=fz, ours=oo, before=before, out_f=out_f, out_o=out_o,
                after_f=after_f, after_o=after_o)


# ------------------------------------------------------------------------------------------------- the contract
def test_returned_bytes_are_the_frozen_objects(run):
    diffs = [(j, run["calls"][j][0], run["calls"][j][2]) for j, (a, b) in enumerate(zip(run["out_f"], run["out_o"]))
             if as_bytes(a) != as_bytes(b)]
    assert diffs == [], f"{run['kind']}: first diverging request {diffs[:1]}"
    assert len(run["out_o"]) == len(run["calls"]) > 50
    finite = [r for r, (k, _z, tag) in zip(run["out_o"], run["calls"]) if k == "f" and tag == "in"]
    assert sum(np.isfinite(r) for r in finite) >= 6          # the 6 theta points carry real values, not floors


def test_counters_match_after_every_request(run):
    assert run["before"][0] == run["before"][1] == ({k: 0 for k in EVAL}, 0, 0)
    diffs = [j for j, (a, b) in enumerate(zip(run["after_f"], run["after_o"])) if a != b]
    assert diffs == [], f"{run['kind']}: counters first differ after request {diffs[:1]}"
    fz, oo = run["frozen"], run["ours"]
    assert {k: getattr(oo, k) for k in FROZEN_COUNTERS} == {k: getattr(fz, k) for k in FROZEN_COUNTERS}
    assert oo.counters() == {k: getattr(fz, k) for k in FROZEN_COUNTERS}
    assert list(oo.counters()) == list(FROZEN_COUNTERS)
    # the frozen object's counter attributes are exactly these names (read from the object, not from a list)
    assert sorted(k for k in vars(fz) if k.startswith("n_") or k.startswith("p1_")) == sorted(FROZEN_COUNTERS)


def test_the_memos_are_the_frozen_memos_and_never_mixed(run):
    fz, oo, calls = run["frozen"], run["ours"], run["calls"]
    assert memo_bytes(oo) == memo_bytes(fz)
    # each memo holds exactly its own program's requests (first occurrence order), never the other's: a value request
    # past the box check (its n_f_calls moved) lands in the value memo, every gradient request in the gradient memo
    want_f, want_vg = [], []
    after = [run["before"][1]] + run["after_o"]
    for j, (k, z, tag) in enumerate(calls):
        key = np.asarray(z, float).tobytes()
        if k == "vg" and key not in want_vg:
            want_vg.append(key)
        elif k == "f" and after[j + 1][0]["n_f_calls"] > after[j][0]["n_f_calls"] and key not in want_f:
            assert tag != "out"
            want_f.append(key)
    assert list(oo._vg_cache) == want_vg
    assert list(oo._f_cache) == want_f
    assert len(want_f) >= 6 + 1 and len(want_vg) == 6 + 1 + 8 + 2      # points, z = 0, bounds, two outside
    assert oo.n_f == len(oo._f_cache) and oo.n_g == len(oo._vg_cache)
    # z = 0: nll_grad first, then nll calls the value program (n_f moves), then nll is answered from its memo
    j = next(j for j, (k, z, _t) in enumerate(calls) if k == "vg" and not np.any(z))
    n_f = [a[0]["n_f"] for a in run["after_o"]]
    assert calls[j + 1][0] == "f" and n_f[j + 1] == n_f[j] + 1 and n_f[j + 2] == n_f[j + 1]


def test_outside_the_box_is_inf_before_any_counter_moves(run):
    calls = run["calls"]
    n = 0
    for side in ("f", "o"):
        after = run[f"after_{side}"]
        for j, (k, _z, tag) in enumerate(calls):
            if tag != "out":
                continue
            assert run[f"out_{side}"][j] == np.inf and type(run[f"out_{side}"][j]) is float
            assert after[j] == after[j - 1], (side, j)            # no counter, no memo entry
            n += 1
    assert n == 2 * 10


def test_the_trace_records_every_request(run):
    want = [(k, np.asarray(z, float).tobytes()) for k, z, _t in run["calls"]]
    assert run["ours"].trace == want
    assert not hasattr(run["frozen"], "trace")


def test_the_archive_is_jax2s_read_of_the_memos(run):
    """Rows (z bytes, ll, program), the vg memo first, insertion order: what jax2's `_sc_archive` (E:2193-2212) reads
    from the same memos (here the frozen object's), with ll the log-likelihood, not its negative."""
    from types import SimpleNamespace
    from sraging.compat.jax2_101 import estimator as E
    fz, oo = run["frozen"], run["ours"]
    rows = oo.archive()
    Z, LL = E._sc_archive(SimpleNamespace(NP=4, _f_cache=fz._f_cache, _vg_cache=fz._vg_cache))
    assert b"".join(r.z for r in rows) == Z.tobytes()
    assert [np.float64(r.ll).tobytes() for r in rows] == [x.tobytes() for x in LL]
    assert [r.program for r in rows] == ["vg"] * len(oo._vg_cache) + ["f"] * len(oo._f_cache)
    k0 = np.zeros(4).tobytes()                       # the same z in both memos: two rows, each its program's value
    assert [(r.program, np.float64(r.ll).tobytes()) for r in rows if r.z == k0] == [
        ("vg", np.float64(oo._vg_cache[k0][0]).tobytes()), ("f", np.float64(oo._f_cache[k0]).tobytes())]
    assert all(type(r.z) is bytes and type(r.ll) is float for r in rows)


def test_the_value_program_gets_the_raw_z_not_the_clipped_one():
    """With v0.3.3's box every point the clip moves is outside the box, so "raw z into f" is not observable there. The
    box is a setting: on a box reaching past the clip (kappa to 1e7, beta down to 1e-20) a clipped point is inside, and
    the value program must get the raw z (V:117-126), whose value differs from the clipped point's."""
    wide = {**BOX, "beta": (1e-20, 1e3), "kappa": (1e-3, 1e7)}
    fz, oo = frozen("delta", box=wide), ours("delta", box=wide)
    z1 = np.log(np.asarray(THETA["delta"][0], float))
    for i, v in ((3, 5e6), (1, 1e-17)):
        z = z1.copy()
        z[i] = math.log(v)
        clipped = np.log(np.exp(np.clip(z, math.log(1e-14), math.log(1e6))))
        assert clipped.tobytes() != z.tobytes()
        got, want = oo.nll(z), fz.nll(z)
        assert np.isfinite(got) and as_bytes(got) == as_bytes(want)
        assert as_bytes(got) != as_bytes(oo.nll(clipped))
    assert oo.box == wide


# ------------------------------------------------------------------------------------- construction and compile
def test_construction_the_sr_four_free_nothing_fixed_and_the_frozen_grid():
    from sraging.inference import objective as O
    fz, oo = frozen("delta"), ours("delta")
    assert O.SR_NAMES == V.PARAMS
    assert oo.evaluator.layout.names == V.PARAMS
    assert oo.evaluator.fixed == {"xc": 1.0, "h_ext": 0.0}            # the engine's own defaults, nothing else
    assert oo.evaluator.numerics == "v033" and oo.evaluator.grid.policy == "v033"
    assert float(oo.L).hex() == float(fz.L).hex()                     # the walker's beta * L trigger reads it
    assert oo.box == fz.box and list(oo.box) == list(V.PARAMS)
    assert oo.exceptions == "swallow" and oo.trace is None
    assert oo.seed_theta is None and oo.pending is None
    assert (oo.f, oo.vg) == oo.evaluator.objective()


def test_the_compile_calls_bypass_the_memos_and_the_counters():
    oo = ours("delta", trace=True)
    assert oo.counters() == {k: 0 for k in FROZEN_COUNTERS}
    assert oo._f_cache == {} and oo._vg_cache == {} and oo.trace == [] and oo.archive() == []
    assert math.isfinite(oo.compile_s) and oo.compile_s > 0
    seen = []
    f0, vg0 = oo.f, oo.vg

    def f(z):
        seen.append(("f", np.asarray(z).tobytes()))
        return f0(z)

    def vg(z):
        seen.append(("vg", np.asarray(z).tobytes()))
        return vg0(z)
    oo.f, oo.vg = f, vg
    oo.compile()
    assert seen == [("f", np.zeros(4).tobytes()), ("vg", np.zeros(4).tobytes())]   # V:566-567's order, at z = 0
    assert oo.counters() == {k: 0 for k in FROZEN_COUNTERS}
    assert oo._f_cache == {} and oo._vg_cache == {} and oo.trace == []


def test_each_request_reaches_its_own_program_and_gradients_are_fresh():
    """After nll_grad(z), nll(z) calls the VALUE program (the memos never answer each other), and the gradient handed
    out is a fresh array each time: mutating it changes neither the memo nor the next answer."""
    oo = ours("delta")
    calls = []
    f0, vg0 = oo.f, oo.vg
    oo.f = lambda z: (calls.append("f"), f0(z))[1]
    oo.vg = lambda z: (calls.append("vg"), vg0(z))[1]
    z = np.log(np.asarray(THETA["delta"][0], float))
    v1, g1 = oo.nll_grad(z)
    oo.nll(z)
    v2, g2 = oo.nll_grad(z)
    oo.nll(z)
    assert calls == ["vg", "f"]
    assert g1 is not g2 and g1 is not oo._vg_cache[z.tobytes()][1]
    g1[:] = 7.0
    v3, g3 = oo.nll_grad(z)
    assert g3.tobytes() == g2.tobytes() and np.float64(v3).tobytes() == np.float64(v1).tobytes()
    assert (oo.n_f, oo.n_g, oo.n_f_calls, oo.n_g_calls) == (1, 1, 2, 3)


# ----------------------------------------------------------------------------------------------- exceptions
class Planted(FloatingPointError):
    pass


def boom(z):
    raise Planted("planted failing program")


def v_start(obj, z):
    """The shape of v0.3.3's `except Exception` sites (V:584-589: a start that raises is dropped, i.e. scores +inf):
    the site asks the objective's exceptions setting whether to re-raise."""
    try:
        return obj.nll(z)
    except Exception as ex:  # noqa: BLE001
        if obj.note_exception(ex):
            raise
        return np.inf


def test_a_failing_program_fails_as_the_frozen_objects_and_the_setting_decides_at_the_site():
    """Inside the objective a failing program propagates exactly as in V's `_Objective` (the counters move as V's do,
    nothing is memoised), in both settings: V swallows at its walker's `except` sites, not in the objective, and an
    objective that answered +inf instead would change the walker's path (L-BFGS-B would see +inf where V abandons
    the run). At a site, "swallow" gives +inf and "raise" re-raises."""
    z = np.log(np.asarray(THETA["delta"][0], float))
    z_out = z.copy()
    z_out[0] = math.log(1e4)
    fz = frozen("delta")
    sw, rs = ours("delta"), ours("delta", exceptions="raise")
    assert rs.exceptions == "raise"
    for obj in (fz, sw, rs):
        obj.f = obj.vg = boom
        with pytest.raises(Planted):
            obj.nll(z)
        with pytest.raises(Planted):
            obj.nll_grad(z)
        assert obj.nll(z_out) == np.inf                       # the box check comes first: the program is not reached
        assert snap(obj) == ({"n_f": 1, "n_g": 1, "n_f_calls": 1, "n_g_calls": 1}, 0, 0)
    assert v_start(sw, z) == np.inf
    assert sw.exc_counts == {"Planted": 1}
    with pytest.raises(Planted):
        v_start(rs, z)
    assert rs.exc_counts == {"Planted": 1}
    ex = Planted("once")
    assert sw.note_exception(ex) is False and sw.note_exception(ex) is False     # an exception is counted once
    assert sw.exc_counts == {"Planted": 2}


# ------------------------------------------------------------------------------------------------- refusals
def test_refusals_by_name():
    from sraging.inference.objective import CohortObjective
    c = cohort("delta")
    with pytest.raises(UnsupportedOptionError, match="exceptions"):
        CohortObjective(c, numerics="v033", grid=GridPolicy("v033"), box=BOX, exceptions="ignore")
    with pytest.raises(UnsupportedOptionError, match="positional"):
        CohortObjective(c, numerics="v033", grid=GridPolicy("v033"), box=[BOX[p] for p in SR])
    with pytest.raises(UnsupportedOptionError, match="kappa"):
        CohortObjective(c, numerics="v033", grid=GridPolicy("v033"), box={p: BOX[p] for p in SR[:3]})
    with pytest.raises(UnsupportedOptionError, match="xc"):
        CohortObjective(c, numerics="v033", grid=GridPolicy("v033"), box={**BOX, "xc": (0.5, 2.0)})
    with pytest.raises(UnsupportedOptionError, match="grid"):
        CohortObjective(c, numerics="v033", grid=None, box=BOX)
    with pytest.raises(UnsupportedOptionError, match="numerics"):
        CohortObjective(c, numerics="v2", grid=GridPolicy("v033"), box=BOX)


def test_a_z_of_another_length_is_refused_before_any_counter():
    """The one addition to V's contract (VIII): V would index a 5-vector's first four entries silently. Only a z
    V's callers never pass is affected."""
    oo = ours("exact", trace=True)
    for bad in (np.zeros(3), np.zeros(5), np.zeros((1, 4))):
        with pytest.raises(ValueError, match="4"):
            oo.nll(bad)
        with pytest.raises(ValueError, match="4"):
            oo.nll_grad(bad)
    assert snap(oo) == ({k: 0 for k in EVAL}, 0, 0) and oo.trace == []
