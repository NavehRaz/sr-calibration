"""Spec 006b T006, part 1 (data-model "Coordinate", "ParameterMap"; research R7; FR-013; constitution VIII): named
coordinates and the one-cohort identity map. Fit-free.

- A Coordinate has a name, a transform in {"log", "identity"}, a box and a role in {"claimed", "nuisance", "fixed"}.
- The role "effect" is reserved and refused by name, naming 007.
- A fixed coordinate needs a value inside its box (inclusive).
- `ParameterMap.identity(cohort)`: eta, beta, epsilon, kappa in that order, A = I, b = 0, v0.3.3's box (`box_for(300)`).
- A positional vector where names are expected is refused (VIII).

The general affine map (`ParameterMap.joint`, its coverage and degeneracy checks) is T026; part 2 of this file is T025.
"""
import math
import os

import numpy as np
import pytest

from sraging import Cohort
from sraging.compat.v033 import estimator as V
from sraging.errors import UnsupportedOptionError
from sraging.inference.coords import Coordinate, ParameterMap

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CSV = os.path.join(REPO, "tests", "unit", "data", "small_cohort.csv")
SR = ("eta", "beta", "epsilon", "kappa")
BOX = V.box_for(300.0)


@pytest.fixture(scope="module")
def cohort():
    return Cohort.from_csv(CSV, delta=1.0)


# ----------------------------------------------------------------------------------------------- Coordinate
@pytest.mark.parametrize("transform", ["log", "identity"])
@pytest.mark.parametrize("role", ["claimed", "nuisance"])
def test_a_coordinate_has_a_name_a_transform_a_box_and_a_role(transform, role):
    c = Coordinate("eta", transform, (1e-12, 1e3), role)
    assert (c.name, c.transform, c.box, c.role, c.value) == ("eta", transform, (1e-12, 1e3), role, None)
    assert all(type(x) is float for x in c.box)
    with pytest.raises(AttributeError):
        c.role = "fixed"                                       # frozen


@pytest.mark.parametrize("transform", ["exp", "logit", "", None, "LOG"])
def test_an_unknown_transform_is_refused_by_name(transform):
    with pytest.raises(UnsupportedOptionError, match="transform") as ex:
        Coordinate("eta", transform, (1e-12, 1e3), "claimed")
    assert ex.value.option == transform


@pytest.mark.parametrize("role", ["shared", "free", "", None, "Claimed"])
def test_an_unknown_role_is_refused_by_name(role):
    with pytest.raises(UnsupportedOptionError, match="role") as ex:
        Coordinate("eta", "log", (1e-12, 1e3), role)
    assert ex.value.option == role


def test_effect_is_reserved_and_refused_naming_007():
    with pytest.raises(UnsupportedOptionError, match="007") as ex:
        Coordinate("log_hr", "identity", (-5.0, 5.0), "effect")
    assert ex.value.option == "effect"
    with pytest.raises(UnsupportedOptionError, match="007"):          # refused whatever else it carries
        Coordinate("log_hr", "identity", (-5.0, 5.0), "effect", value=0.0)


def test_a_fixed_coordinate_needs_a_value_inside_its_box():
    c = Coordinate("kappa", "log", (1e-3, 300.0), "fixed", value=0.5)
    assert c.value == 0.5 and type(c.value) is float
    for edge in (1e-3, 300.0):                                         # inclusive, in the coordinate's own units
        assert Coordinate("kappa", "log", (1e-3, 300.0), "fixed", value=edge).value == edge
    with pytest.raises(UnsupportedOptionError, match="value"):
        Coordinate("kappa", "log", (1e-3, 300.0), "fixed")
    for bad in (300.0 * (1 + 1e-15), 1e-3 * (1 - 1e-15), 0.0, -1.0, math.nan, math.inf):
        with pytest.raises(ValueError, match="box|finite"):
            Coordinate("kappa", "log", (1e-3, 300.0), "fixed", value=bad)
    with pytest.raises(ValueError):
        Coordinate("kappa", "log", (1e-3, 300.0), "fixed", value=True)


def test_only_a_fixed_coordinate_carries_a_value():
    with pytest.raises(UnsupportedOptionError, match="value"):
        Coordinate("eta", "log", (1e-12, 1e3), "claimed", value=1e-3)
    with pytest.raises(UnsupportedOptionError, match="value"):
        Coordinate("eta", "log", (1e-12, 1e3), "nuisance", value=1e-3)


@pytest.mark.parametrize("box", [(1e3, 1e-12), (1.0, 1.0), (0.0, 1.0), (-1.0, 1.0), (1e-12, math.inf),
                                 (math.nan, 1.0), (1e-12,), (1e-12, 1.0, 2.0), "ab", 1.0])
def test_a_bad_box_is_refused(box):
    with pytest.raises((ValueError, UnsupportedOptionError)):
        Coordinate("eta", "log", box, "claimed")


def test_an_identity_coordinate_may_cross_zero_and_a_name_is_a_nonempty_string():
    assert Coordinate("log_ratio", "identity", (-5.0, 5.0), "nuisance").box == (-5.0, 5.0)
    for bad in ("", None, 0, ("eta",)):
        with pytest.raises((ValueError, UnsupportedOptionError)):
            Coordinate(bad, "log", (1e-12, 1e3), "claimed")


def test_a_box_given_by_name_is_refused():
    with pytest.raises(UnsupportedOptionError, match="box"):
        Coordinate("eta", "log", {"lo": 1e-12, "hi": 1e3}, "claimed")


# --------------------------------------------------------------------------------------- ParameterMap.identity
def test_the_identity_map(cohort):
    m = ParameterMap.identity(cohort)
    assert m.names == SR == V.PARAMS
    assert [c.name for c in m.coords] == list(SR)
    assert all(c.transform == "log" and c.role == "claimed" and c.value is None for c in m.coords)
    assert {c.name: c.box for c in m.coords} == BOX                     # v0.3.3's box_for(300), exactly
    assert m.cohorts == (cohort,) and m.cohorts[0] is cohort
    assert m.rows == (SR,)
    assert m.A.dtype == np.float64 and m.A.shape == (4, 4) and np.array_equal(m.A, np.eye(4))
    assert m.b.dtype == np.float64 and m.b.shape == (4,) and np.array_equal(m.b, np.zeros(4))
    assert m.is_identity
    with pytest.raises(ValueError):
        m.A[0, 0] = 2.0                                                # read-only
    with pytest.raises(ValueError):
        m.b[0] = 1.0


def test_the_identity_map_needs_a_cohort():
    with pytest.raises(UnsupportedOptionError, match="cohort"):
        ParameterMap.identity(np.array([50.0, 60.0, 70.0]))


def test_coordinates_are_looked_up_by_name(cohort):
    m = ParameterMap.identity(cohort)
    assert m.coordinate("kappa").box == BOX["kappa"]
    with pytest.raises(UnsupportedOptionError, match="xc"):
        m.coordinate("xc")
    with pytest.raises(UnsupportedOptionError, match="name"):
        m.coordinate(3)                                                # a position where a name is expected


def test_pack_takes_names_and_refuses_a_positional_vector(cohort):
    m = ParameterMap.identity(cohort)
    th = {"eta": 1.2e-3, "beta": 0.021, "epsilon": 3.6e-3, "kappa": 0.5}
    z = m.pack(th)
    assert z.dtype == np.float64 and z.shape == (4,)
    assert z.tobytes() == np.log(np.array([th[p] for p in SR], float)).tobytes()
    assert m.unpack(z) == pytest.approx(th, rel=1e-15)
    assert list(m.unpack(z)) == list(SR)
    for positional in ([1.2e-3, 0.021, 3.6e-3, 0.5], (1.2e-3, 0.021, 3.6e-3, 0.5),
                       np.array([1.2e-3, 0.021, 3.6e-3, 0.5])):
        with pytest.raises(UnsupportedOptionError, match="positional"):
            m.pack(positional)
    with pytest.raises(UnsupportedOptionError, match="kappa"):
        m.pack({k: v for k, v in th.items() if k != "kappa"})          # a missing name
    with pytest.raises(UnsupportedOptionError, match="xc"):
        m.pack({**th, "xc": 1.0})                                      # a name the map does not have
    with pytest.raises(ValueError):
        m.pack({**th, "eta": -1.0})                                    # a log coordinate needs a value > 0
    with pytest.raises(ValueError, match="4"):
        m.unpack(np.zeros(3))


def test_a_hand_built_map_is_validated(cohort):
    """Part 1 had the seam here (a non-identity map refused, naming T026). T026 replaced it: a hand-built affine map is
    validated (part 2 tests `joint`, coverage and degeneracy) and is not the identity unless it is A = I, b = 0."""
    m = ParameterMap.identity(cohort)
    twice = ParameterMap(coords=m.coords, cohorts=(cohort,), rows=(SR,), A=2.0 * np.eye(4), b=np.zeros(4))
    assert not twice.is_identity
    stacked = ParameterMap(coords=m.coords, cohorts=(cohort, cohort), rows=(SR, SR), A=np.vstack([np.eye(4)] * 2),
                           b=np.zeros(8))
    assert not stacked.is_identity and len(stacked.cohorts) == 2
    with pytest.raises(UnsupportedOptionError, match="xc"):           # only the SR four are mappable (FR-011)
        ParameterMap(coords=m.coords, cohorts=(cohort,), rows=(("eta", "beta", "epsilon", "xc"),), A=np.eye(4),
                     b=np.zeros(4))
    with pytest.raises(UnsupportedOptionError, match="positional"):    # coordinates are Coordinates, not values
        ParameterMap(coords=(1e-3, 0.02, 3e-3, 0.5), cohorts=(cohort,), rows=(SR,), A=np.eye(4), b=np.zeros(4))
    dup = (m.coords[0],) + m.coords[:3]
    with pytest.raises(UnsupportedOptionError, match="eta"):
        ParameterMap(coords=dup, cohorts=(cohort,), rows=(SR,), A=np.eye(4), b=np.zeros(4))
    rebuilt = ParameterMap(coords=m.coords, cohorts=(cohort,), rows=(SR,), A=np.eye(4), b=np.zeros(4))
    assert rebuilt.is_identity


# =====================================================================================================================
# Part 2 (spec 006b T025; FR-013-FR-015; research R7; data-model "ParameterMap", "JointObjective"). Fit-free.
#
# The general affine map log theta_{c,s} = A_{c,s} z + b_{c,s} (`ParameterMap.joint`, or a hand-built A and b) and
# the JointObjective, sum_c f_c(A_c z + b_c) with gradient sum_c A_c^T g_c:
# - bytes: a one-cohort identity map IS the single CohortObjective, request for request (FR-015, by construction);
# - on 2 and 3 cohorts with shared columns, and on a hand-built map with coefficients, offsets and an identity
#   coordinate: the sum of the parts (1e-12 relative), A^T g by hand (1e-12 relative to its largest component) and
#   central finite differences (step 1e-6; within 1e-6 of the gradient's largest component), on the real engine
#   (numerics "v033", GridPolicy("v033"); value and gradient calls only, ~2 CPU-s per compile, 11 compiles);
# - refusals by name: a row naming xc, h_ext or het_v; the role `effect` (007);
# - fixed coordinates are never compiled into an Evaluator: one Evaluator per cohort, each with the SR four free;
# - boxes in each coordinate's own units (log or identity);
# - the walker on a joint map (claimed walked, nuisance profiled, fixed masked), on an ANALYTIC likelihood: the seam of
#   tests/unit/test_stages_006b.py per cohort (CohortObjective's memos, box rule, counters and archive with its two
#   programs replaced by a separable Gaussian in z = log theta), where the known answers are exact: duplicate (A, A)
#   all shared gives A's fit and, at twice the threshold, A's interval; disjoint (A, B) gives each block's single fit;
#   a shared column of two Gaussians sits at their mean. The real known-answer fits are the `ids` phase (T027, Mac,
#   cap 1.0), never run here.
# =====================================================================================================================
from types import SimpleNamespace  # noqa: E402

from sraging.compat.v033 import fp_gof as GOF  # noqa: E402
from sraging.engine.grid import GridPolicy  # noqa: E402
from sraging.inference import objective as O  # noqa: E402

NUMERICS = "v033"
POLICY = GridPolicy("v033")
STAGES = ("refit", "inner_polish", "bisect", "widen", "recentre")
#: far from either cohort's optimum, so every gradient component is large against finite-difference noise (~1e-5)
FAR = {"eta": 3.7e-3, "beta": 0.03, "epsilon": 5e-3, "kappa": 0.5}
NEAR = {"eta": 1.2e-3, "beta": 0.021, "epsilon": 3.6e-3, "kappa": 1.2e-3}


def delta_cohort():
    return Cohort.from_csv(CSV, delta=1.0, name="small_cohort-delta1")


def exact_cohort():
    rng = np.random.default_rng(20261117)
    t = rng.gamma(9.0, 7.0, 200)
    e = (rng.random(200) < 0.85).astype(int)
    return Cohort.from_arrays(t, e, continuous=True, name="gamma-exact")


def claimed(*names):
    return [Coordinate(p, role="claimed") for p in names]


def map2(D, X):
    """2 cohorts: eta and epsilon shared, beta per cohort (one claimed, one nuisance), kappa fixed (never compiled)."""
    coords = [Coordinate("eta", role="claimed"), Coordinate("beta_D", role="claimed"),
              Coordinate("beta_X", role="nuisance"), Coordinate("epsilon", role="claimed"),
              Coordinate("kappa", role="fixed", value=0.5)]
    rows = {"D": {"eta": "eta", "beta": "beta_D", "epsilon": "epsilon", "kappa": "kappa"},
            "X": {"eta": "eta", "beta": "beta_X", "epsilon": "epsilon", "kappa": "kappa"}}
    return ParameterMap.joint({"D": D, "X": X}, coords=coords, rows=rows)


def map3(D, X):
    """3 cohorts (D twice): eta shared by all three, epsilon by D and D2, kappa claimed and shared, beta per cohort."""
    coords = claimed("eta", "beta_D", "beta_X", "beta_D2", "epsilon", "epsilon_X", "kappa")
    rows = {"D": {"eta": "eta", "beta": "beta_D", "epsilon": "epsilon", "kappa": "kappa"},
            "X": {"eta": "eta", "beta": "beta_X", "epsilon": "epsilon_X", "kappa": "kappa"},
            "D2": {"eta": "eta", "beta": "beta_D2", "epsilon": "epsilon", "kappa": "kappa"}}
    return ParameterMap.joint({"D": D, "X": X, "D2": D}, coords=coords, rows=rows)


def map_general(D, X):
    """A hand-built affine map: X's beta = beta * exp(dlb) (dlb an identity coordinate, box (-1, 1) in its own units),
    X's log epsilon = 0.5 log epsilon + ln 2, X's log kappa = log kappa - 0.25."""
    coords = (Coordinate("eta", "log", BOX["eta"], "claimed"), Coordinate("beta", "log", BOX["beta"], "claimed"),
              Coordinate("epsilon", "log", BOX["epsilon"], "claimed"),
              Coordinate("kappa", "log", BOX["kappa"], "nuisance"), Coordinate("dlb", "identity", (-1.0, 1.0),
                                                                               "nuisance"))
    A = np.zeros((8, 5))
    A[0:4, 0:4] = np.eye(4)
    A[4, 0] = 1.0
    A[5, 1] = A[5, 4] = 1.0
    A[6, 2] = 0.5
    A[7, 3] = 1.0
    b = np.zeros(8)
    b[6], b[7] = math.log(2.0), -0.25
    return ParameterMap(coords=coords, cohorts=(D, X), rows=(SR, SR), A=A, b=b, labels=("D", "X"))


def point(m, **over):
    """z for map m at FAR, each coordinate named after the SR name it reads (beta_D -> beta), fixed ones omitted."""
    vals = {}
    for c in m.coords:
        if c.role == "fixed":
            continue
        base = c.name.split("_")[0]
        vals[c.name] = over.get(c.name, FAR.get(base, 0.3))
    return m.pack(vals)


@pytest.fixture(scope="module")
def real():
    """The real engine's objectives (fit-free), each built once: two single CohortObjectives at v0.3.3's box (the
    hand side), a fresh identity pair, and the JointObjectives of map2 (its Evaluators counted), map3 and the general
    map."""
    from sraging.inference.objective import CohortObjective, JointObjective
    D, X = delta_cohort(), exact_cohort()
    single = {k: CohortObjective(c, numerics=NUMERICS, grid=POLICY, box=BOX) for k, c in (("D", D), ("X", X))}
    built = []
    real_evaluator = O.Evaluator

    def counting(*a, **k):
        ev = real_evaluator(*a, **k)
        built.append(ev)
        return ev
    m2 = map2(D, X)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(O, "Evaluator", counting)
        jo2 = JointObjective(m2, numerics=NUMERICS, grid=POLICY)
    m3, mg = map3(D, X), map_general(D, X)
    return SimpleNamespace(
        D=D, X=X, single=single, m2=m2, jo2=jo2, built2=list(built), m3=m3,
        jo3=JointObjective(m3, numerics=NUMERICS, grid=POLICY), mg=mg,
        jog=JointObjective(mg, numerics=NUMERICS, grid=POLICY),
        id_single=CohortObjective(D, numerics=NUMERICS, grid=POLICY, box=BOX),
        jo_id=JointObjective(ParameterMap.identity(D), numerics=NUMERICS, grid=POLICY))


# ------------------------------------------------------------------------------------------------ bytes (FR-015)
def _id_script():
    p1 = np.log([NEAR[p] for p in SR])
    p2 = np.log([FAR[p] for p in SR])
    out = []
    for z in (p1, p2):
        out += [("f", z), ("vg", z), ("f", z), ("vg", z)]
    zero = np.zeros(4)
    out += [("vg", zero), ("f", zero), ("f", zero)]
    hi = p1.copy()
    hi[3] = math.log(1e4)                                   # kappa above its box: +inf, nothing moves
    nan = p1.copy()
    nan[0] = math.nan
    out += [("f", hi), ("vg", hi), ("f", nan), ("f", hi)]
    return out


def test_a_one_cohort_identity_map_is_the_single_objective_byte_for_byte(real):
    jo, single = real.jo_id, real.id_single
    assert jo.single is not None and jo.objectives == (jo.single,) and len(jo.objectives) == 1
    assert jo.names == SR and jo.box == single.box == BOX
    for j, (kind, z) in enumerate(_id_script()):
        if kind == "f":
            a, b = jo.nll(z), single.nll(z)
            assert np.float64(a).tobytes() == np.float64(b).tobytes(), j
        else:
            (va, ga), (vb, gb) = jo.nll_grad(z), single.nll_grad(z)
            assert np.float64(va).tobytes() == np.float64(vb).tobytes(), j
            assert np.asarray(ga).tobytes() == np.asarray(gb).tobytes(), j
        assert jo.counters() == single.counters(), j
    assert jo.archive() == single.archive()
    assert jo.L == single.L and jo.evaluator.grid.summary() == single.evaluator.grid.summary()
    jo.n_restart += 1                                        # the walker's counters land on the single objective
    assert jo.single.n_restart == 1 and jo.counters()["n_restart"] == 1


def test_a_one_cohort_joint_map_that_is_the_identity_is_the_identity_map(cohort):
    one = ParameterMap.joint({"A": cohort}, coords=claimed(*SR), rows={"A": {p: p for p in SR}})
    assert one.is_identity and one.names == SR
    assert {c.name: c.box for c in one.coords} == BOX               # a box-less SR coordinate takes v0.3.3's box
    assert np.array_equal(one.A, np.eye(4)) and not np.any(one.b) and one.labels == ("A",)



# ------------------------------------------------------------------------------------ the sum, A^T g, differences
def _by_hand(real, m, z, keys):
    """sum_c f_c(A_c z + b_c) and sum_c A_c^T g_c, by numpy on the single objectives (the cohorts in `keys`)."""
    v, g = 0.0, np.zeros(len(z))
    for j, key in enumerate(keys):
        Ac, bc = m.A[4 * j:4 * j + 4], m.b[4 * j:4 * j + 4]
        vc, gc = real.single[key].nll_grad(Ac @ z + bc)
        v += vc
        g += Ac.T @ gc
    return v, g


def _value_by_hand(real, m, z, keys):
    return sum(real.single[key].nll(m.A[4 * j:4 * j + 4] @ z + m.b[4 * j:4 * j + 4]) for j, key in enumerate(keys))


CASES = [("m2", "jo2", ("D", "X")), ("m3", "jo3", ("D", "X", "D")), ("mg", "jog", ("D", "X"))]


@pytest.mark.parametrize("m_name, jo_name, keys", CASES, ids=["2-cohorts", "3-cohorts", "general"])
def test_the_joint_value_is_the_sum_of_the_parts(real, m_name, jo_name, keys):
    m, jo = getattr(real, m_name), getattr(real, jo_name)
    assert jo.single is None and len(jo.objectives) == len(keys)
    for z in (point(m), point(m, eta=NEAR["eta"], epsilon=NEAR["epsilon"])):
        v, h = jo.nll(z), _value_by_hand(real, m, z, keys)
        assert np.isfinite(v) and abs(v - h) <= 1e-12 * abs(h)
        vg, hv = jo.nll_grad(z)[0], _by_hand(real, m, z, keys)[0]
        assert abs(vg - hv) <= 1e-12 * abs(hv)
    assert jo.L == max(o.L for o in jo.objectives)


@pytest.mark.parametrize("m_name, jo_name, keys", CASES, ids=["2-cohorts", "3-cohorts", "general"])
def test_the_joint_gradient_is_sum_of_a_transpose_g_by_hand(real, m_name, jo_name, keys):
    m, jo = getattr(real, m_name), getattr(real, jo_name)
    for z in (point(m), point(m, eta=NEAR["eta"])):
        _, g = jo.nll_grad(z)
        _, h = _by_hand(real, m, z, keys)
        assert g.shape == (len(m.names),)
        assert np.max(np.abs(g - h)) <= 1e-12 * np.max(np.abs(h))
    shared = m.names.index("eta")                                    # the shared column collects every cohort's part
    assert np.count_nonzero(m.A[:, shared]) == len(keys)


@pytest.mark.parametrize("m_name, jo_name", [(c[0], c[1]) for c in CASES], ids=["2-cohorts", "3-cohorts", "general"])
def test_the_joint_gradient_matches_central_finite_differences(real, m_name, jo_name):
    """Step 1e-6 in z (for the identity coordinate dlb, in its own units); within 1e-6 of the largest component."""
    m, jo = getattr(real, m_name), getattr(real, jo_name)
    z = point(m)
    _, g = jo.nll_grad(z)
    fd = np.empty(len(z))
    for k in range(len(z)):
        e = np.zeros(len(z))
        e[k] = 1e-6
        fd[k] = (jo.nll(z + e) - jo.nll(z - e)) / 2e-6
    assert np.all(np.isfinite(fd))
    assert np.max(np.abs(fd - g)) <= 1e-6 * np.max(np.abs(g)), (fd, g)


def test_a_shared_column_feeds_two_cohorts_rows_and_evaluates(real):
    m = real.m2
    k = m.names.index("eta")
    assert m.A[0, k] == m.A[4, k] == 1.0 and np.count_nonzero(m.A[:, k]) == 2
    assert m.labels == ("D", "X") and m.rows == (SR, SR) and m.A.shape == (8, 5) and not np.any(m.b)
    z = point(m)
    assert np.isfinite(real.jo2.nll(z))
    th = m.thetas(z)
    assert th["D"]["eta"] == th["X"]["eta"] == pytest.approx(FAR["eta"], rel=1e-15)
    assert th["D"]["kappa"] == th["X"]["kappa"] == pytest.approx(0.5, rel=1e-15)


# ------------------------------------------------------------------------------- fixed coordinates, boxes, units
def test_fixed_coordinates_are_never_compiled_one_evaluator_per_cohort(real):
    assert len(real.built2) == len(real.m2.cohorts) == 2                    # one Evaluator per cohort, no more
    for ev in real.built2:
        assert tuple(ev.layout.names) == SR                                 # the SR four free ...
        assert not set(SR) & set(ev.fixed)                                  # ... nothing of the map compiled in
    assert len(real.jo3.objectives) == 3 == len(real.m3.cohorts)
    k = real.m2.names.index("kappa")
    assert real.m2.coordinate("kappa").role == "fixed"
    assert point(real.m2)[k].hex() == math.log(0.5).hex()                  # z carries it at its value (masked)


def test_boxes_are_in_each_coordinates_own_units(real):
    m, jo = real.mg, real.jog
    zb = m.z_bounds()
    assert zb["dlb"] == (-1.0, 1.0)                                         # identity: z is the value
    assert zb["kappa"] == (math.log(BOX["kappa"][0]), math.log(BOX["kappa"][1]))   # log: z is its log
    z = point(m)
    k, kk = m.names.index("dlb"), m.names.index("kappa")
    for v, inside in ((1.0, True), (-1.0, True), (1.0 + 1e-9, False), (-1.0 - 1e-9, False), (math.nan, False)):
        zz = z.copy()
        zz[k] = v
        before = jo.counters()
        out = jo.nll(zz)
        assert bool(np.isfinite(out)) is inside, v
        if not inside:
            assert jo.counters() == before                                  # +inf before anything moves
    for v, inside in ((math.log(BOX["kappa"][1]) - 1e-12, True), (math.log(BOX["kappa"][1]) + 1e-9, False)):
        zz = z.copy()
        zz[kk] = v
        assert bool(np.isfinite(jo.nll(zz))) is inside
    zz = z.copy()
    zz[k] = 1.0 + 1e-9
    assert np.isfinite(jo.nll_grad(zz)[0])                                  # no box check on the gradient path (V)


def test_pack_and_unpack_go_by_name_through_each_transform(real):
    m = real.mg
    vals = {"eta": 1e-3, "beta": 0.02, "epsilon": 4e-3, "kappa": 0.7, "dlb": -0.25}
    z = m.pack(vals)
    assert z[m.names.index("dlb")] == -0.25 and z[m.names.index("eta")] == math.log(1e-3)
    assert m.unpack(z) == pytest.approx(vals, rel=1e-15)
    lt = m.log_theta(z)
    assert np.allclose(lt, m.A @ z + m.b, rtol=0, atol=1e-15)
    assert m.thetas(z)["X"]["beta"] == pytest.approx(0.02 * math.exp(-0.25), rel=1e-14)
    assert m.thetas(z)["X"]["epsilon"] == pytest.approx(2.0 * math.sqrt(4e-3), rel=1e-14)
    with pytest.raises(UnsupportedOptionError, match="positional"):
        m.pack(list(vals.values()))


# ------------------------------------------------------------------------------------------- refusals by name
@pytest.mark.parametrize("name", ["xc", "h_ext", "het_v"])
def test_a_row_naming_xc_h_ext_or_het_v_is_refused_by_name(cohort, name):
    rows = {"A": {**{p: p for p in SR}, name: "eta"}}
    with pytest.raises(UnsupportedOptionError) as ex:
        ParameterMap.joint({"A": cohort}, coords=claimed(*SR), rows=rows)
    assert ex.value.option == name and name in str(ex.value)
    coords = claimed(*SR[1:]) + [Coordinate(name, "log", (1e-12, 1e3), "claimed")]   # nor a coordinate named so
    with pytest.raises(UnsupportedOptionError) as ex:
        ParameterMap.joint({"A": cohort}, coords=coords, rows={"A": {**{p: p for p in SR}, "eta": name}})
    assert ex.value.option == name


def test_effect_is_refused_naming_007_in_the_contracts_keyword_form():
    with pytest.raises(UnsupportedOptionError, match="007") as ex:
        Coordinate("log_hr", role="effect")
    assert ex.value.option == "effect"
    assert Coordinate("eta", role="claimed") == Coordinate("eta", "log", None, "claimed")   # the contract's defaults


def test_the_contracts_example_builds(cohort):
    """contracts/python-api.md: eta and epsilon shared, beta per cohort, kappa fixed at 1e-3; boxes from v0.3.3's."""
    other = Cohort.from_csv(CSV, delta=1.0, name="other")
    m = ParameterMap.joint({"A": cohort, "B": other},
                           coords=[Coordinate("eta", role="claimed"), Coordinate("epsilon", role="claimed"),
                                   Coordinate("beta_A", role="claimed"), Coordinate("beta_B", role="claimed"),
                                   Coordinate("kappa", role="fixed", value=1e-3)],
                           rows={"A": {"eta": "eta", "beta": "beta_A", "epsilon": "epsilon", "kappa": "kappa"},
                                 "B": {"eta": "eta", "beta": "beta_B", "epsilon": "epsilon", "kappa": "kappa"}})
    assert m.names == ("eta", "epsilon", "beta_A", "beta_B", "kappa") and m.labels == ("A", "B")
    assert {c.name: c.box for c in m.coords} == {"eta": BOX["eta"], "epsilon": BOX["epsilon"], "beta_A": BOX["beta"],
                                                  "beta_B": BOX["beta"], "kappa": BOX["kappa"]}
    expect = np.zeros((8, 5))
    for j, bname in enumerate(("beta_A", "beta_B")):
        for r, col in enumerate(("eta", bname, "epsilon", "kappa")):
            expect[4 * j + r, m.names.index(col)] = 1.0
    assert np.array_equal(m.A, expect) and not np.any(m.b)                  # fixed: masked in z, not folded into b
    assert m.cohorts == (cohort, other) and not m.is_identity
    z = m.pack({"eta": 1e-3, "epsilon": 4e-3, "beta_A": 0.02, "beta_B": 0.03})
    assert z[4] == math.log(1e-3)


def test_joint_refuses_what_it_cannot_map_by_name(cohort):
    full = {p: p for p in SR}
    with pytest.raises(UnsupportedOptionError, match="positional"):
        ParameterMap.joint([cohort], coords=claimed(*SR), rows={"0": full})            # cohorts by name
    with pytest.raises(UnsupportedOptionError, match="positional"):
        ParameterMap.joint({"A": cohort}, coords=[1e-3, 0.02, 4e-3, 0.5], rows={"A": full})
    with pytest.raises(UnsupportedOptionError) as ex:                                   # every row covered
        ParameterMap.joint({"A": cohort}, coords=claimed(*SR), rows={"A": {p: p for p in SR[:3]}})
    assert ex.value.option == "kappa" and "covered" in str(ex.value)
    with pytest.raises(UnsupportedOptionError) as ex:
        ParameterMap.joint({"A": cohort}, coords=claimed(*SR), rows={"A": {**full, "eta": "eta_X"}})
    assert ex.value.option == "eta_X"
    with pytest.raises(UnsupportedOptionError) as ex:
        ParameterMap.joint({"A": cohort}, coords=claimed(*SR), rows={"A": {**full, "theta": "eta"}})
    assert ex.value.option == "theta"
    with pytest.raises(UnsupportedOptionError) as ex:                                   # a column feeding nothing
        ParameterMap.joint({"A": cohort}, coords=claimed(*SR, "spare"), rows={"A": full})
    assert ex.value.option == "spare"
    with pytest.raises(UnsupportedOptionError) as ex:
        ParameterMap.joint({"A": cohort}, coords=claimed(*SR), rows={"A": full, "B": full})
    assert ex.value.option == "B"
    with pytest.raises(UnsupportedOptionError) as ex:
        ParameterMap.joint({"A": cohort, "B": cohort}, coords=claimed(*SR), rows={"A": full})
    assert ex.value.option == "B"
    with pytest.raises(UnsupportedOptionError, match="box") as ex:                      # no box, two SR names
        ParameterMap.joint({"A": cohort}, coords=claimed("beta", "kappa") + [Coordinate("x", role="claimed")],
                           rows={"A": {"eta": "x", "beta": "beta", "epsilon": "x", "kappa": "kappa"}})
    assert ex.value.option == "x"


def test_the_exactly_degenerate_free_set_and_an_uncovered_row_are_refused(cohort):
    m = ParameterMap.identity(cohort)
    A = np.eye(4)
    A[3, 3] = 0.0                                          # kappa's row reads nothing
    with pytest.raises(UnsupportedOptionError, match="kappa"):
        ParameterMap(coords=m.coords, cohorts=(cohort,), rows=(SR,), A=A, b=np.zeros(4))
    A = np.eye(4)
    A[3, 3], A[3, 2] = 0.0, 1.0                            # kappa's column feeds nothing: degenerate
    with pytest.raises(UnsupportedOptionError, match="degenerate") as ex:
        ParameterMap(coords=m.coords, cohorts=(cohort,), rows=(SR,), A=A, b=np.zeros(4))
    assert ex.value.option == "kappa"
    coords = m.coords + (Coordinate("eta2", "log", BOX["eta"], "nuisance"),)
    A = np.hstack([np.eye(4), np.eye(4)[:, :1]])            # eta and eta2 feed the same rows: degenerate
    with pytest.raises(UnsupportedOptionError, match="degenerate"):
        ParameterMap(coords=coords, cohorts=(cohort,), rows=(SR,), A=A, b=np.zeros(4))
    fixed = coords[:4] + (Coordinate("eta2", "log", BOX["eta"], "fixed", value=1.0),)
    assert not ParameterMap(coords=fixed, cohorts=(cohort,), rows=(SR,), A=A, b=np.zeros(4)).is_identity  # fixed: ok
    with pytest.raises(ValueError, match="finite"):
        ParameterMap(coords=m.coords, cohorts=(cohort,), rows=(SR,), A=np.eye(4), b=np.array([0, 0, 0, np.nan]))
    with pytest.raises(UnsupportedOptionError, match="label"):
        ParameterMap(coords=m.coords, cohorts=(cohort, cohort), rows=(SR, SR), A=np.vstack([np.eye(4)] * 2),
                     b=np.zeros(8), labels=("A", "A"))
    with pytest.raises(UnsupportedOptionError, match="box"):
        ParameterMap(coords=claimed(*SR), cohorts=(cohort,), rows=(SR,), A=np.eye(4), b=np.zeros(4))


def test_a_joint_objective_takes_a_map_by_name(cohort):
    from sraging.inference.objective import JointObjective
    with pytest.raises(UnsupportedOptionError, match="positional"):
        JointObjective([cohort], numerics=NUMERICS, grid=POLICY)
    with pytest.raises(UnsupportedOptionError, match="exceptions"):
        JointObjective(ParameterMap.identity(cohort), numerics=NUMERICS, grid=POLICY, exceptions="ignore")


# ------------------------------------------------------------------------------- the walker on a joint map (seam)
SEAM_GRID = SimpleNamespace(N=900, dt=0.01, tau_max=10.0, Gtol=1e-11, scheme="bdf2", policy="v033", policy_version=1,
                            dt_ceiling=None, L=1.0)
#: each seam cohort's Gaussian centre in z = log theta (eta, beta, epsilon, kappa) and its scale
CENTRE = {"A": np.log([1e-4, 0.1, 0.01, 1.0]), "B": np.log([3e-4, 0.05, 0.02, 0.3])}
SCALE = 0.3
SEAM_SEED = {"eta": 1.3e-4, "beta": 0.12, "epsilon": 0.0085, "k": 1.4}


def gaussian(m, s=SCALE):
    m = np.asarray(m, float)

    def vg(z):
        d = (np.asarray(z, float) - m) / s
        return float(-0.5 * np.dot(d, d)), -d / s
    return vg


#: a planted cohort's log-likelihood (value, gradient) and grid L by cohort name, set by `seam_fit(vg=..., L=...)`
VG_OF, L_OF = {}, {}


class Seam(O.CohortObjective):
    """The seam of tests/unit/test_stages_006b.py, per cohort: CohortObjective's memos, box rule, counters, trace and
    archive, with its two programs replaced by a separable Gaussian in z centred at CENTRE[cohort.name] (or the planted
    VG_OF[cohort.name]), and L = 1 (or L_OF[cohort.name])."""

    MADE = []

    def __init__(self, cohort, *, numerics, grid, box, exceptions="swallow", trace=False):
        self.box = O._box(box)
        self.exceptions = exceptions
        self.names = O.SR_NAMES
        self.evaluator = SimpleNamespace(grid=SEAM_GRID, cohort=cohort)
        vg = VG_OF.get(cohort.name) or gaussian(CENTRE[cohort.name])
        self.f = lambda z: vg(z)[0]
        self.vg = vg
        self.L = L_OF.get(cohort.name, 1.0)
        self.seed_theta = None
        self.pending = None
        self._f_cache, self._vg_cache = {}, {}
        for k in O.COUNTERS:
            setattr(self, k, 0)
        self.exc_counts = {}
        self.trace = [] if trace else None
        self.compile_s = 0.0
        Seam.MADE.append(self)


def seam_cohort(name):
    return Cohort.from_arrays(np.arange(1.0, 21.0), np.ones(20, int), continuous=True, name=name)


def seam_config(on=(), *, exceptions="raise", ll_source="memo"):
    from sraging.inference import walker as W
    return W.Configuration(name="joint-test", numerics="v1", grid=GridPolicy("v033"),
                           stages={s: s in on for s in STAGES}, exceptions=exceptions, ll_source=ll_source)


def _boom(*a, **k):
    raise AssertionError("built where it must not be")


def seam_fit(pmap, config=None, *, trace=True, no_joint=False, vg=None, L=None, patch=None, **kw):
    """The walker on the seam. `vg`, `L`: planted likelihoods and grid L by cohort name (VG_OF, L_OF, for this fit
    only); `patch(m)`: further monkeypatches (an injection seam, a planted defect) for this fit only."""
    from sraging.inference import walker as W
    Seam.MADE.clear()
    with pytest.MonkeyPatch.context() as m:
        m.setattr(W, "CohortObjective", Seam)
        m.setattr(O, "CohortObjective", Seam)
        m.setattr(W, "fp_curvefit_seed", lambda t, e, xc=1.0: dict(SEAM_SEED))
        for name, f in (vg or {}).items():
            m.setitem(VG_OF, name, f)
        for name, x in (L or {}).items():
            m.setitem(L_OF, name, x)
        if no_joint:
            m.setattr(W, "JointObjective", _boom)
            m.setattr(O, "JointObjective", _boom)
        if patch is not None:
            patch(m)
        return W.fit(pmap, config or seam_config(), trace=trace, **kw)


def _ci(res, key):
    return res["ci"][f"{key}@0.95"]


def test_the_identity_map_keeps_its_own_path():
    """No JointObjective on the identity map, also when `joint` built it: the identity path's request trace."""
    A = seam_cohort("A")
    res = seam_fit(ParameterMap.identity(A), no_joint=True)
    assert len(Seam.MADE) == 1 and "kind" not in res
    one = ParameterMap.joint({"A": A}, coords=claimed(*SR), rows={"A": {p: p for p in SR}})
    again = seam_fit(one, no_joint=True)
    assert len(Seam.MADE) == 1 and again["trace"] == res["trace"]
    assert [x.hex() for x in again["theta"]] == [x.hex() for x in res["theta"]]


@pytest.mark.parametrize("what", ["fixed kappa", "nuisance beta", "another eta box"])
def test_an_identity_shaped_map_keeps_the_identity_path_and_its_roles_and_boxes_are_read(what):
    """Spec 006b T044 (a reviewer's question after G3): is_identity is the shape. A one-cohort map with A = I, b = 0 and
    another role or box still takes the identity path (no JointObjective), and that path reads the map: a fixed
    coordinate is masked at its value in every request, a nuisance one is not walked, a box is the coordinate's own."""
    A = seam_cohort("A")
    m = ParameterMap.identity(A)
    k, c = {"fixed kappa": (3, Coordinate("kappa", "log", BOX["kappa"], "fixed", value=0.5)),
            "nuisance beta": (1, Coordinate("beta", "log", BOX["beta"], "nuisance")),
            "another eta box": (0, Coordinate("eta", "log", (1e-6, 1e-2), "claimed"))}[what]
    pm = ParameterMap(coords=tuple(c if i == k else x for i, x in enumerate(m.coords)), cohorts=(A,), rows=(SR,),
                      A=np.eye(4), b=np.zeros(4))
    assert pm.is_identity
    res = seam_fit(pm, no_joint=True)
    assert len(Seam.MADE) == 1 and "kind" not in res and res["trace"]
    zs = [np.frombuffer(zb, dtype=np.float64) for _, zb in res["trace"]]
    if what == "fixed kappa":
        assert all(z[3].hex() == math.log(0.5).hex() for z in zs) and res["theta"][3] == 0.5
        assert set(res["profiles"]) == {"eta", "beta", "epsilon"}
    elif what == "nuisance beta":
        assert set(res["profiles"]) == {"eta", "epsilon", "kappa"} and "beta@0.95" not in res["ci"]
    else:
        assert all(math.log(1e-6) <= z[0] <= math.log(1e-2) for z in zs) and set(res["profiles"]) == set(SR)


def test_duplicate_a_a_all_shared_is_as_fit_and_its_interval_at_twice_the_threshold():
    A = seam_cohort("A")
    single = seam_fit(ParameterMap.identity(A))
    jm = ParameterMap.joint({"A1": A, "A2": A}, coords=claimed(*SR), rows={k: {p: p for p in SR} for k in ("A1", "A2")})
    assert not jm.is_identity
    joint = seam_fit(jm)
    assert joint["kind"] == "joint" and joint["status"] == "ok" and joint["names"] == SR
    assert sum(1 for s in Seam.MADE if s.box == {p: O.INERT_BOX for p in SR}) == 2    # one per cohort, A twice
    zs = np.log(np.asarray(single["theta"], float))
    assert np.max(np.abs(np.asarray(joint["z_hat"]) - zs)) <= 1e-5
    assert np.max(np.abs(zs - CENTRE["A"])) <= 1e-5
    assert joint["loglik"] == pytest.approx(2.0 * single["loglik"], abs=1e-9)
    assert joint["start"]["z0"] == dict(zip(SR, single["z_hat"]))        # the mean of two equal single fits: A's
    for p in SR:
        lo_s, hi_s = _ci(single, p)
        doubled = GOF.profile_ci([dict(value=r["value"], loglik=r["loglik"] / 2.0) for r in joint["profiles"][p]])
        assert (doubled["ci_lo"], doubled["ci_hi"]) == pytest.approx((lo_s, hi_s), rel=1e-6), p
        lo_j, hi_j = _ci(joint, p)                     # the control: the plain threshold is 1/sqrt(2) as wide in z
        m = CENTRE["A"][SR.index(p)]
        assert (math.log(hi_j) - m) / (math.log(hi_s) - m) == pytest.approx(1 / math.sqrt(2), rel=1e-4)
        assert (math.log(lo_j) - m) / (math.log(lo_s) - m) == pytest.approx(1 / math.sqrt(2), rel=1e-4)


def test_disjoint_a_b_each_block_is_its_single_fit():
    A, B = seam_cohort("A"), seam_cohort("B")
    singles = {"A": seam_fit(ParameterMap.identity(A)), "B": seam_fit(ParameterMap.identity(B))}
    coords = [Coordinate(f"{p}_{k}", role="claimed") for k in "AB" for p in SR]
    jm = ParameterMap.joint({"A": A, "B": B}, coords=coords, rows={k: {p: f"{p}_{k}" for p in SR} for k in "AB"})
    joint = seam_fit(jm)
    assert joint["status"] == "ok" and set(joint["profiles"]) == {c.name for c in coords}
    assert joint["loglik"] == pytest.approx(singles["A"]["loglik"] + singles["B"]["loglik"], abs=1e-9)
    for k, single in singles.items():
        for i, p in enumerate(SR):
            q = f"{p}_{k}"
            assert joint["theta"][q] == pytest.approx(single["theta"][i], rel=1e-5)
            assert _ci(joint, q) == pytest.approx(_ci(single, p), rel=1e-6), q
            assert joint["verdicts"][q] == single["diagnostics"]["verdicts"][p]


def test_fixed_is_masked_nuisance_profiled_claimed_walked_and_a_shared_column_sits_at_the_mean():
    A, B = seam_cohort("A"), seam_cohort("B")
    coords = [Coordinate("eta", role="claimed"), Coordinate("beta_A", role="claimed"),
              Coordinate("beta_B", role="nuisance"), Coordinate("epsilon", role="claimed"),
              Coordinate("kappa", role="fixed", value=0.5)]
    rows = {k: {"eta": "eta", "beta": f"beta_{k}", "epsilon": "epsilon", "kappa": "kappa"} for k in "AB"}
    jm = ParameterMap.joint({"A": A, "B": B}, coords=coords, rows=rows)
    res = seam_fit(jm)
    k = jm.names.index("kappa")
    assert res["trace"] and all(np.frombuffer(zb, dtype=np.float64)[k].hex() == math.log(0.5).hex()
                                for _, zb in res["trace"])          # every request: kappa at its value
    assert set(res["profiles"]) == {"eta", "beta_A", "epsilon"}       # claimed walked; nuisance and fixed not
    for q, w in res["walked"].items():
        assert "kappa" not in w["nuisance"] and q not in w["nuisance"]
        assert set(w["nuisance"]) == {"eta", "beta_A", "beta_B", "epsilon"} - {q}
    assert res["theta"]["kappa"] == 0.5
    mean = 0.5 * (CENTRE["A"] + CENTRE["B"])
    assert math.log(res["theta"]["eta"]) == pytest.approx(mean[0], abs=1e-5)
    assert math.log(res["theta"]["epsilon"]) == pytest.approx(mean[2], abs=1e-5)
    assert math.log(res["theta"]["beta_B"]) == pytest.approx(CENTRE["B"][1], abs=1e-5)
    st = res["start"]
    assert st["z0"]["eta"] == pytest.approx(mean[0], abs=1e-5)       # the start rule: the mean of the single fits
    for lab in "AB":                                                  # each single fit pinned kappa at 0.5
        assert st["singles"][lab]["theta"]["kappa"] == 0.5 and st["singles"][lab]["fixed"] == ["kappa"]
    assert "least squares" in st["rule"] and "mean" in st["rule"]
    assert sum(1 for s in Seam.MADE if s.box == {p: O.INERT_BOX for p in SR}) == 2


def test_the_accepted_stages_run_on_a_joint_map():
    A, B = seam_cohort("A"), seam_cohort("B")
    coords = claimed("eta", "beta_A", "beta_B", "epsilon", "kappa")
    rows = {k: {"eta": "eta", "beta": f"beta_{k}", "epsilon": "epsilon", "kappa": "kappa"} for k in "AB"}
    jm = ParameterMap.joint({"A": A, "B": B}, coords=coords, rows=rows)
    res = seam_fit(jm, seam_config(("refit", "inner_polish", "bisect", "recentre")))
    assert res["status"] == "ok"
    st = res["stages"]
    assert st["refit"]["enabled"] and not st["refit"]["fired"]
    assert st["inner_polish"]["enabled"] and st["bracket_bisect"]["enabled"] and st["recentre"]["enabled"]
    assert st["widening"] == {"enabled": False}
    assert res["self_consistency"]["gap_nats"] <= 0.01


def test_the_walker_refuses_on_a_joint_map_what_reads_one_cohorts_sr_four(monkeypatch):
    from sraging.inference import walker as W
    for mod, name in ((W, "CohortObjective"), (O, "CohortObjective"), (W, "JointObjective"), (W, "_joint_start")):
        monkeypatch.setattr(mod, name, _boom)
    A, B = seam_cohort("A"), seam_cohort("B")
    rows = {k: {p: p for p in SR} for k in "AB"}
    jm = ParameterMap.joint({"A": A, "B": B}, coords=claimed(*SR), rows=rows)
    with pytest.raises(UnsupportedOptionError) as ex:
        W.fit(jm, seam_config(("widen",)))
    assert ex.value.option == "widen"
    with pytest.raises(UnsupportedOptionError) as ex:
        W.fit(jm, W.v033_configuration())
    assert ex.value.option == "order"
    with pytest.raises(UnsupportedOptionError) as ex:
        W.fit(jm, seam_config(), kappa_max=100.0)
    assert ex.value.option == "kappa_max"
    with pytest.raises(UnsupportedOptionError) as ex:
        W.mle_stage(jm, seam_config())
    assert "fit" in str(ex.value)
    gm = ParameterMap(coords=tuple(Coordinate(p, "log", BOX[p], "claimed") for p in SR[:3]) + (
                          Coordinate("kappa", "log", BOX["kappa"], "claimed"),
                                                         Coordinate("dlk", "identity", (-1.0, 1.0), "nuisance")),
                      cohorts=(A, B), rows=(SR, SR), A=np.hstack([np.vstack([np.eye(4)] * 2),
                                                                  np.r_[np.zeros(7), 1.0][:, None]]),
                      b=np.zeros(8), labels=("A", "B"))
    with pytest.raises(UnsupportedOptionError) as ex:
        W.fit(gm, seam_config())
    assert ex.value.option == "dlk"
    allfixed = ParameterMap.joint({"A": A, "B": B}, coords=[Coordinate(p, role="fixed", value=float(np.exp(c)))
                                                            for p, c in zip(SR, CENTRE["A"])], rows=rows)
    with pytest.raises(UnsupportedOptionError, match="fixed"):
        W.fit(allfixed, seam_config())
    win = Cohort.from_csv(CSV, delta=1.0, window=(5.0, float("inf")), name="A")
    with pytest.raises(UnsupportedOptionError, match="window"):
        W.fit(ParameterMap.joint({"A": win, "B": B}, coords=claimed(*SR), rows=rows), seam_config())


# ======================================================================================================================
# The joint walk's rules (spec 006b T027's fix; walker.JOINT_ROLE_RULE, WALK_SCALE_RULE). The ids phase at d929700
# failed with the joint optimum right but beta and kappa walks stopped short (tests/acceptance/results/ids_006b.json):
# v0.3.3's SR defences were keyed by coordinate NAME, inert on "beta_A"; and the walk's step, jump, stop and budget
# rules were in one cohort's deviance units, so a coordinate two cohorts read (the duplicate's kappa) walked in smaller
# steps and ran out of nodes. Fit-free where the rule is fit-free; else the seam above, ~0.05 CPU-s a fit.
#
# Planted, on the seam:
# - the kappa corners by role (KAPPA_CEILING): cohort A has a second basin at kappa's box top, 1 dex lower in beta; the
#   beta walk's edge polish reaches it only from the kappa-ceiling corner start (the warm chain, theta-hat's and the
#   seed's nuisance stay in the first basin), so A's single beta interval reaches into it. A renamed disjoint pair must
#   give the same interval; its twin without the role-keyed corners gives the first basin's.
# - the scale-aware walk: NODE VALUE INJECTION (as test_stages_006b.py's seams) of the ids record's signature, a walk
#   node whose step from the previous node exceeds 0.12 dex falls 2.5 nats short of its maximum per cohort the solve
#   re-solves (every walk rejects it: 2 x 2.5 > 4), so the walks advance in small steps, as the real kappa walks did
#   (each 0.45-dex try rejected). On a kappa profile of 3.1 per dex (STEADY_KAPPA) one cohort's walk crosses at twice
#   the step a duplicate pair's v0.3.3 rules take, and the pair's 24 nodes end short of twice the threshold: its
#   increments sit just above the x2 rule's 0.3 (the window is narrow by that rule's arithmetic: a frozen step whose
#   increments are >= 0.3 reaches 7.68 within 26 nodes). Scale-aware, the pair takes the single's steps.
# ======================================================================================================================
LN10 = math.log(10.0)
M1 = np.log([1e-4, 0.1, 0.01, 1.0])
GOF_THR = 3.8415


def lse(parts):
    """log-sum-exp of [(height, vg)]: the value and gradient of a mixture of basins."""
    def vg(z):
        evals = [(h + v, g) for h, (v, g) in ((h, f(z)) for h, f in parts)]
        vals = np.array([v for v, _g in evals])
        mx = float(vals.max())
        w = np.exp(vals - mx)
        tot = float(w.sum())
        return mx + math.log(tot), sum(wi * g for wi, (_v, g) in zip(w, evals)) / tot
    return vg


def gaussian_s(m, s):
    """A separable Gaussian in z with per-coordinate scales `s`."""
    m, s = np.asarray(m, float), np.asarray(s, float)

    def vg(z):
        d = (np.asarray(z, float) - m) / s
        return float(-0.5 * np.dot(d, d)), -d / s
    return vg


def kappa_ceiling():
    """Cohort A: basin 1 at M1 (scales 0.3), and basin 2, 1 nat lower, at kappa's box top with beta e^-1 lower (beta
    scale 0.5)."""
    m2 = M1.copy()
    m2[1] -= 1.0
    m2[3] = math.log(BOX["kappa"][1])
    return lse([(0.0, gaussian_s(M1, [0.3] * 4)), (-1.0, gaussian_s(m2, [0.3, 0.5, 0.3, 0.3]))])


def steady_kappa(slope=3.1, kappa_hat=30.0, w=0.02):
    """Cohort A: eta, beta, epsilon Gaussian (scale 0.3) about M1's; kappa's deviance `slope` per dex beyond a w-dex
    core about kappa_hat (a pseudo-Huber), so its profile is a long steady climb (the real kappa profiles' shape)."""
    m = M1.copy()
    m[3] = math.log(kappa_hat)

    def vg(z):
        d = np.asarray(z, float) - m
        g = -d / 0.09
        v = -0.5 * float(np.dot(d[:3], d[:3])) / 0.09
        x = d[3] / LN10
        r = math.sqrt(x * x + w * w)
        v -= 0.5 * slope * (r - w)
        g[3] = -0.5 * slope * (x / r) / LN10
        return float(v), g
    return vg


def _resolved(obj, fr, i, fidx):
    """The cohorts a node solve re-solves: those whose rows read the walked coordinate or a solved nuisance one."""
    if getattr(obj, "objectives", None) is None or getattr(obj, "single", None) is not None:
        return 1
    nuis = set(fidx)
    outside = getattr(getattr(fr, "roles", None), "outside", None)
    if outside is not None:
        nuis -= {fidx[q] for q in (outside(i, fidx) or ())}
    cols = sorted(nuis | {i})
    return sum(1 for j in range(len(obj.pmap.cohorts)) if np.any(obj.pmap.A[4 * j:4 * j + 4][:, cols]))


def stalling(nats=2.5, step_dex=0.12):
    """NODE VALUE INJECTION: a walk's node solve (called with `side`) whose step from the previous node exceeds
    `step_dex` returns `nats` per re-solved cohort below its maximum (the ids record's rejected 0.45-dex tries)."""
    def patch(m):
        from sraging.inference import walker as W
        real = W._profile_ll_at

        def f(obj, fr, theta, i, value, fidx, z0=None, maxiter=400, side=None, **kw):
            llv, zz = real(obj, fr, theta, i, value, fidx, z0=z0, maxiter=maxiter, side=side, **kw)
            if side is not None and np.isfinite(llv) and abs(math.log10(value / theta[fr.names[i]])) > step_dex:
                llv -= nats * _resolved(obj, fr, i, fidx)
            return llv, zz
        m.setattr(W, "_profile_ll_at", f)
    return patch


def _both(*patches):
    def patch(m):
        for p in patches:
            p(m)
    return patch


def _v033_multiplicity(m):
    """Planted defect: every coordinate's multiplicity 1 (v0.3.3's walk rules on the joint deviance)."""
    from sraging.inference import walker as W
    init = W._Roles.__init__

    def one(self, pmap):
        init(self, pmap)
        self.m = {k: 1 for k in self.m}
    m.setattr(W._Roles, "__init__", one)


def renamed(A, B):
    coords = [Coordinate(f"{p}_{k}", role="claimed") for k in "AB" for p in SR]
    return ParameterMap.joint({"A": A, "B": B}, coords=coords, rows={k: {p: f"{p}_{k}" for p in SR} for k in "AB"})


def duplicate(A):
    return ParameterMap.joint({"A1": A, "A2": A}, coords=claimed(*SR),
                              rows={k: {p: p for p in SR} for k in ("A1", "A2")})


def _frame(pmap):
    from sraging.inference import walker as W
    return W._Frame(pmap)


def test_a_coordinates_multiplicity_is_the_number_of_cohorts_reading_it():
    A, B = seam_cohort("A"), seam_cohort("B")
    assert _frame(ParameterMap.identity(A)).roles is None                       # the identity map keeps V's rules
    assert set(_frame(duplicate(A)).roles.m.values()) == {2}
    assert set(_frame(renamed(A, B)).roles.m.values()) == {1}
    coords = claimed("eta", "beta_A", "beta_B", "epsilon", "kappa")
    rows = {k: {"eta": "eta", "beta": f"beta_{k}", "epsilon": "epsilon", "kappa": "kappa"} for k in "AB"}
    fr = _frame(ParameterMap.joint({"A": A, "B": B}, coords=coords, rows=rows))
    assert {fr.names[k]: v for k, v in fr.roles.m.items()} == {"eta": 2, "beta_A": 1, "beta_B": 1, "epsilon": 2,
                                                               "kappa": 2}
    assert [fr.names[k] for k in fr.roles.feeding("beta")] == ["beta_A", "beta_B"]


def test_the_removal_trigger_goes_by_the_beta_row_with_its_cohorts_own_L():
    """beta * L < 1e-3 on a nuisance coordinate feeding a cohort's "beta" row, with THAT cohort's L (A: 1, B: 100)."""
    from sraging.inference import walker as W
    A, B = seam_cohort("A"), seam_cohort("B")
    pm = renamed(A, B)
    fr = _frame(pm)
    obj = SimpleNamespace(objectives=(SimpleNamespace(L=1.0), SimpleNamespace(L=100.0)), L=100.0)
    th = dict(zip(SR, (1e-4, 1e-4, 1e-2, 1.0)))
    z = pm.pack({f"{p}_{k}": v for k in "AB" for p, v in th.items()})

    def every_but(q):
        return [i for i in range(8) if i != pm.names.index(q)]
    box = [(-50.0, 50.0)] * 7
    assert W._triggers(obj, fr, z, every_but("eta_A"), box) == ("rho_beta<1e-3",)   # beta_A * 1 = 1e-4
    assert W._triggers(obj, fr, z, every_but("beta_A"), box) == ()                   # A's walked; beta_B * 100 = 1e-2
    obj2 = SimpleNamespace(objectives=(SimpleNamespace(L=100.0), SimpleNamespace(L=1.0)), L=100.0)
    assert W._triggers(obj2, fr, z, every_but("beta_A"), box) == ("rho_beta<1e-3",)  # beta_B * 1 = 1e-4
    one = _frame(ParameterMap.identity(A))                                          # the identity map: by name, obj.L
    assert W._triggers(SimpleNamespace(L=1.0), one, np.log([1e-4, 1e-4, 1e-2, 1.0]), [0, 1, 2],
                       [(-50.0, 50.0)] * 3) == ("rho_beta<1e-3",)


def test_the_kappa_corners_go_by_the_kappa_row_holding_beta_over_one_plus_kappa():
    """epsilon_A walked: the renamed pair's corners on kappa_A rescale beta_A (beta/(1+kappa) kept), byte for byte the
    single's corners on A's coordinates, B's untouched, and kappa_B (another block) gets none. A kappa both cohorts
    read rescales each cohort's beta."""
    from sraging.inference import walker as W
    A, B = seam_cohort("A"), seam_cohort("B")
    pm = renamed(A, B)
    zA, zB = np.log([2e-4, 0.3, 4e-3, 7.0]), np.log([5e-4, 0.02, 3e-2, 0.2])
    single = W._kappa_corner_starts(_frame(ParameterMap.identity(A)), [0, 1, 3], zA[[0, 1, 3]])
    fidx = [k for k in range(8) if k != pm.names.index("epsilon_A")]
    zf = np.concatenate([zA, zB])[fidx]
    joint = W._kappa_corner_starts(_frame(pm), fidx, zf)
    a_pos = [fidx.index(pm.names.index(f"{p}_A")) for p in ("eta", "beta", "kappa")]
    b_pos = [q for q in range(len(fidx)) if q not in a_pos]
    assert len(single) == 3 and len(joint) == 3                           # kappa_B is another block's: no corner
    assert [z[a_pos].tobytes() for z in joint] == [z.tobytes() for z in single]
    assert all(z[b_pos].tobytes() == zf[b_pos].tobytes() for z in joint)
    # one kappa two cohorts read: its corners rescale each cohort's own beta, each keeping its beta/(1+kappa)
    coords = claimed("eta_A", "beta_A", "epsilon_A", "eta_B", "beta_B", "epsilon_B", "kappa")
    rows = {k: {"eta": f"eta_{k}", "beta": f"beta_{k}", "epsilon": f"epsilon_{k}", "kappa": "kappa"} for k in "AB"}
    sk = ParameterMap.joint({"A": A, "B": B}, coords=coords, rows=rows)
    fidx = [k for k in range(7) if k != sk.names.index("epsilon_A")]
    zs = sk.pack(dict(eta_A=2e-4, beta_A=0.3, epsilon_A=4e-3, eta_B=5e-4, beta_B=0.02, epsilon_B=3e-2, kappa=7.0))
    corners = W._kappa_corner_starts(_frame(sk), fidx, zs[fidx])
    kq = fidx.index(sk.names.index("kappa"))
    assert sorted(round(math.exp(z[kq]), 9) for z in corners) == [BOX["kappa"][0], 1.0, BOX["kappa"][1]]
    for z in corners:
        for b in ("beta_A", "beta_B"):
            q = fidx.index(sk.names.index(b))
            assert math.exp(z[q]) / (1 + math.exp(z[kq])) == pytest.approx(math.exp(zs[sk.names.index(b)]) / 8.0,
                                                                            rel=1e-12)


def test_a_renamed_disjoint_pair_gets_its_cohorts_kappa_corners():
    """KAPPA_CEILING on A: A's single beta interval reaches into basin 2 through the kappa-ceiling corner; the renamed
    pair's beta_A interval is the single's, and every other end too. Twin: without the role-keyed corners, beta_A's
    lower end stays in basin 1."""
    from sraging.inference import walker as W
    A, B = seam_cohort("A"), seam_cohort("B")
    vg = {"A": kappa_ceiling()}
    singles = {"A": seam_fit(ParameterMap.identity(A), vg=vg), "B": seam_fit(ParameterMap.identity(B), vg=vg)}
    basin1_lo = math.exp(M1[1] - math.sqrt(GOF_THR) * 0.3)
    assert _ci(singles["A"], "beta")[0] < 0.5 * basin1_lo                 # the corner reached basin 2
    joint = seam_fit(renamed(A, B), vg=vg)
    for k, single in singles.items():
        for p in SR:
            assert _ci(joint, f"{p}_{k}") == pytest.approx(_ci(single, p), rel=1e-9, nan_ok=True), (k, p)
    twin = seam_fit(renamed(A, B), vg=vg, patch=lambda m: m.setattr(W, "_kappa_corner_starts_roles",
                                                                    lambda fr, fidx, zf: []))
    assert _ci(twin, "beta_A")[0] == pytest.approx(basin1_lo, rel=0.05)


def test_a_duplicate_pairs_kappa_walk_reaches_the_doubled_threshold():
    """STEADY_KAPPA and the stalling injection: the pair's kappa profile read at twice the threshold gives A's single
    interval, its walk scale-aware (m = 2: the single's steps, a budget of 48). Twin: v0.3.3's rules on the joint
    deviance (m = 1) run out of nodes short of twice the threshold, as the ids phase's duplicate kappa did."""
    A = seam_cohort("A")
    vg = {"A": steady_kappa()}
    single = seam_fit(ParameterMap.identity(A), vg=vg, patch=stalling())
    lo_s, hi_s = _ci(single, "kappa")
    assert math.isfinite(lo_s)
    joint = seam_fit(duplicate(A), vg=vg, patch=stalling())
    rows = joint["profiles"]["kappa"]
    doubled = GOF.profile_ci([dict(value=r["value"], loglik=r["loglik"] / 2.0) for r in rows])
    assert (doubled["ci_lo"], doubled["ci_hi"]) == pytest.approx((lo_s, hi_s), rel=1e-9, nan_ok=True)
    assert joint["multiplicity"] == {p: 2 for p in SR} and joint["grid"]["kappa"]["scale"] == 2
    down = joint["grid"]["kappa"]["walk"]["down"]
    assert down["max_nodes"] == 48 and down["max_rejections"] == 48 and down["reason"] != "max_nodes"
    assert down["n_rejected"] > 0                                          # the injected stalls were rejected
    twin = seam_fit(duplicate(A), vg=vg, patch=_both(stalling(), _v033_multiplicity))
    t_rows = twin["profiles"]["kappa"]
    t_doubled = GOF.profile_ci([dict(value=r["value"], loglik=r["loglik"] / 2.0) for r in t_rows])
    assert twin["grid"]["kappa"]["walk"]["down"]["reason"] == "max_nodes" and twin["grid"]["kappa"]["scale"] == 1
    assert math.isnan(t_doubled["ci_lo"])


def test_the_eta_ladder_goes_by_the_eta_row():
    """A second basin along eta (5 nats up, across a dip; test_stages_006b's TWO_BASINS) on A of a renamed pair: the
    re-fit fires and its eta ladder climbs from the best node, each rung recorded with its coordinate (eta_A's)."""
    A, B = seam_cohort("A"), seam_cohort("B")
    e = np.zeros(4)
    e[0] = 2.1
    vg = {"A": lse([(0.0, gaussian_s(M1, [0.3] * 4)), (5.0, gaussian_s(M1 + e, [0.3] * 4))])}
    res = seam_fit(renamed(A, B), seam_config(("refit",)), vg=vg)
    rec = res["stages"]["refit"]
    assert rec["fired"]
    rungs = [r for rd in rec["rounds"] for r in rd["ladder"]]
    assert rungs and {r["coordinate"] for r in rungs} <= {"eta_A", "eta_B"}
    assert "eta_A" in {r["coordinate"] for r in rungs}


# ---- the block rule (walker.JOINT_BLOCK_RULE): a walked coordinate's node solve runs on its own block, the other
# blocks held at theta-hat's exact z. Planted (the ids record's disjoint walks, every 0.15-dex step of beta_B rejected
# where single B accepted them): the stalling injection at 1.2 nats per re-solved cohort, which one cohort's walk
# accepts (2.4 + its increment < 4) and a solve re-solving both cohorts rejects (4.8 > 4); A has KAPPA_CEILING, B
# STEADY_KAPPA (2 per dex about kappa 3).

def test_the_free_coordinates_fall_into_blocks_linked_through_shared_cohorts():
    A, B = seam_cohort("A"), seam_cohort("B")
    fr = _frame(renamed(A, B))
    assert [[fr.names[k] for k in b] for b in fr.roles.blocks] == [[f"{p}_A" for p in SR], [f"{p}_B" for p in SR]]
    i = fr.names.index("beta_A")
    fidx = [k for k in fr.free if k != i]
    assert fr.roles.outside(i, fidx) == [3, 4, 5, 6]                       # B's four, by position in fidx
    assert _frame(duplicate(A)).roles.blocks == [[0, 1, 2, 3]]
    assert _frame(duplicate(A)).roles.outside(1, [0, 2, 3]) is None        # one block: V's solve over every free
    coords = claimed("eta", "beta_A", "beta_B", "epsilon") + [Coordinate("kappa", role="fixed", value=0.5)]
    rows = {k: {"eta": "eta", "beta": f"beta_{k}", "epsilon": "epsilon", "kappa": "kappa"} for k in "AB"}
    fr = _frame(ParameterMap.joint({"A": A, "B": B}, coords=coords, rows=rows))
    assert fr.roles.blocks == [[0, 1, 2, 3]]                               # linked by the shared eta (kappa is fixed)


def test_a_renamed_disjoint_pairs_blocks_walk_as_their_single_fits():
    """Every end of the renamed pair (A: KAPPA_CEILING, B: STEADY_KAPPA; stalls of 1.2 nats per re-solved cohort) is
    its single fit's, each block's real gradient evaluations within 10 % of its single fit's, and every node stores the
    other block at theta-hat's exact z. Twin: node solves over both blocks (the block rule off) leave kappa_B's
    interval NaN on both sides (max_nodes), as the ids phase's disjoint kappa_B."""
    from sraging.inference import walker as W
    A, B = seam_cohort("A"), seam_cohort("B")
    vg = {"A": kappa_ceiling(), "B": steady_kappa(slope=2.0, kappa_hat=3.0)}
    stall = stalling(nats=1.2)
    singles = {k: seam_fit(ParameterMap.identity(c), vg=vg, patch=stall) for k, c in (("A", A), ("B", B))}
    joint = seam_fit(renamed(A, B), vg=vg, patch=stall)
    assert joint["blocks"] == [[f"{p}_A" for p in SR], [f"{p}_B" for p in SR]]
    for k, single in singles.items():
        for p in SR:
            assert _ci(joint, f"{p}_{k}") == pytest.approx(_ci(single, p), rel=1e-9, nan_ok=True), (k, p)
            assert joint["grid"][f"{p}_{k}"]["block"] == [f"{q}_{k}" for q in SR]
        n_single = single["diagnostics"]["n_grad"]
        assert abs(joint["cohorts"][k]["n_g_total"] - n_single) <= 0.1 * n_single, (k, joint["cohorts"][k], n_single)
    assert math.isfinite(_ci(singles["B"], "kappa")[0]) and math.isfinite(_ci(singles["B"], "kappa")[1])
    zh = np.asarray(joint["z_hat"])
    for q, w in joint["walked"].items():
        other = [joint["names"].index(x) for x in joint["names"] if x[-1] != q[-1]]
        centre = joint["theta"][q]
        for v, _ll, z in w["nodes"]:
            if z is not None and v != centre:
                assert np.asarray(z)[other].tobytes() == zh[other].tobytes(), (q, v)
    twin = seam_fit(renamed(A, B), vg=vg, patch=_both(stall, lambda m: m.setattr(W._Roles, "outside",
                                                                                 lambda self, i, fidx: None)))
    assert all(math.isnan(x) for x in _ci(twin, "kappa_B"))
    assert (twin["grid"]["kappa_B"]["down"], twin["grid"]["kappa_B"]["up"]) == ("max_nodes", "max_nodes")
