"""Spec 006b T020 (FR-007, FR-008; research R3, R4): jax2 1.0.1's stages and re-centring as named switches on the walker
(`sraging.inference.stages`, hooked into `sraging.inference.walker`).

THE SEAM. A planted case needs a likelihood whose basins, profiles and archive are known exactly, and a tiny real
cohort's likelihood gives none of them on demand (a second basin, a stalled node, an archive point beyond an edge are
rare and cohort-specific, and each real fit costs ~2 Mac CPU-min). So every planted case here runs the walker's real
code -- the MLE stage, the walks, repair, polish, profile_ci, the stages, the memos and the archive of
`CohortObjective` -- on an ANALYTIC log-likelihood: `CohortObjective` with its two compiled programs replaced by a
log-sum-exp of separable Gaussian basins in z = log(theta) (class `Analytic`, swapped in for the walker's
`CohortObjective`), and `fp_curvefit_seed` replaced by a fixed seed near the first basin. Each fit takes about a second.
What is planted, and how:

- refit: a second basin along eta, 5 nats higher, reached by the eta walk across a 3-nat dip (natural on the analytic
  likelihood); one 1.5 nats higher (below 1.9207: no trigger); through the seam `stages.basin_refit`, a re-fit
  result exactly 1.9207 nats up (refused: "no_gain"); and the cap: five basins along eta, each 5 nats above the last,
  with each re-fit (seam `stages.basin_refit`) returning the next basin's centre, a genuine evaluated point, so a
  signature is still there after the third accepted round. (A natural chain is not plantable on this likelihood: the
  log-sum-exp tails make the polish's far kappa-corner starts fall into the highest basin, so round 1 jumps there.)
- inner polish: through the seam `stages.inner_polish`, the inner node of each side is lowered by a few hundredths of a
  nat (a stalled warm-start chain) just before the real inner polish runs (NODE VALUE INJECTION);
- bisection: kappa's basin is wide (s = 2 in z), so the walk's steps grow to >1 dex and the crossing bracket is wider
  than 0.3 dex (natural);
- widening: two rows are added to the archive the extents read (ARCHIVE POINT INJECTION, `Analytic.planted`): an
  eta beyond its claim's upper edge and an epsilon at its box top, each within thr/2 of the best point, and a kappa
  beyond its lower edge but 2.5 nats down (not within thr/2);
- re-centring: the 1.5-nat second basin (the archive's best row beats theta-hat by ~1.5 nats; natural), and, through
  the seam `stages.recentre`, an evaluation at the second basin's exact centre made just before re-centring (an
  archive point at a stationary maximum: the polish cannot gain there).

The real-likelihood checks are elsewhere: the v033 configuration (every stage off) equals v0.3.3 byte for byte in
tests/unit/test_walker_006b.py and part 1 of tests/unit/test_profile_engine.py (`slow`); the J configuration (every
stage on, numerics v1, J's grid) fits a tiny cohort in part 2 of test_profile_engine.py (`slow`).
"""
import math
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.stats import chi2

from sraging import Cohort
from sraging.engine.grid import GridPolicy
from sraging.inference import objective as O
from sraging.inference.coords import ParameterMap
from sraging.result import canon

SR = ("eta", "beta", "epsilon", "kappa")
STAGES = ("refit", "inner_polish", "bisect", "widen", "recentre")
#: the first basin's centre (z = log theta): eta 1e-4, beta 0.1, epsilon 0.01, kappa 1
M1 = np.log(np.array([1e-4, 0.1, 0.01, 1.0]))
S = np.array([0.3, 0.3, 0.3, 0.3])
TOL = 0.5 * float(chi2.ppf(0.95, 1))            # 1.9207 nats: the re-fit's trigger and acceptance
GRID = SimpleNamespace(N=900, dt=0.01, tau_max=10.0, Gtol=1e-11, scheme="bdf2", policy="v033", policy_version=1,
                       dt_ceiling=None, L=1.0)
SEED = {"eta": 1.3e-4, "beta": 0.12, "epsilon": 0.0085, "k": 1.4}


def unit(p):
    e = np.zeros(4)
    e[SR.index(p)] = 1.0
    return e


def lse(basins, scales=S):
    """ll(z) = logsumexp_k (g_k - 0.5 sum_j ((z_j - m_kj) / s_j)^2) and its gradient; `basins` = [(m_k, g_k)]."""
    M = np.array([b[0] for b in basins], float)
    G = np.array([b[1] for b in basins], float)
    sc = np.asarray(scales, float)

    def vg(z):
        z = np.asarray(z, float)
        d = (z[None, :] - M) / sc
        q = G - 0.5 * np.sum(d * d, axis=1)
        mx = float(q.max())
        w = np.exp(q - mx)
        tot = float(w.sum())
        return mx + math.log(tot), -(w[:, None] * d / sc).sum(axis=0) / tot
    return vg


class Analytic(O.CohortObjective):
    """The seam: `CohortObjective`'s memos, box rule, counters, trace and archive, with its two programs replaced by an
    analytic log-likelihood (`VG`). `planted(rows)`: extra archive rows [(z, ll)] appended to what `archive()` reads
    (archive point injection; a callable of the real rows, so a planted ll can be set relative to them)."""

    VG = None
    PLANT = None
    MADE = []

    def __init__(self, cohort, *, numerics, grid, box, exceptions="swallow", trace=False):
        if exceptions not in O.EXCEPTIONS:
            raise AssertionError(exceptions)
        self.box = O._box(box)
        self.exceptions = exceptions
        self.names = O.SR_NAMES
        self.evaluator = SimpleNamespace(grid=GRID)
        vg = type(self).VG
        self.f = lambda z: vg(z)[0]
        self.vg = vg
        self.L = 1.0
        self.seed_theta = None
        self.pending = None
        self._f_cache, self._vg_cache = {}, {}
        for k in O.COUNTERS:
            setattr(self, k, 0)
        self.exc_counts = {}
        self.trace = [] if trace else None
        self.compile_s = 0.0
        type(self).MADE.append(self)

    def archive(self):
        rows = super().archive()
        plant = type(self).PLANT
        if plant is None:
            return rows
        return rows + [O.ArchiveRow(np.asarray(z, float).tobytes(), float(ll), "f") for z, ll in plant(rows)]


def tiny_cohort():
    return Cohort.from_arrays(np.arange(1.0, 21.0), np.ones(20, int), continuous=True, name="never-evaluated")


def config(on=(), *, ll_source="memo", exceptions="raise"):
    from sraging.inference import walker as W
    return W.Configuration(name="test", numerics="v1", grid=GridPolicy("v033"),
                           stages={s: s in on for s in STAGES}, exceptions=exceptions, ll_source=ll_source)


def run(basins, on=(), *, scales=S, plant=None, patch=None, ll_source="memo", trace=True):
    """(res, the objective): the walker on the analytic likelihood `lse(basins, scales)`."""
    from sraging.inference import walker as W

    class A(Analytic):
        VG = staticmethod(lse(basins, scales))
        PLANT = staticmethod(plant) if plant is not None else None
        MADE = []
    with pytest.MonkeyPatch.context() as m:
        m.setattr(W, "CohortObjective", A)
        m.setattr(W, "fp_curvefit_seed", lambda t, e, xc=1.0: dict(SEED))
        if patch is not None:
            patch(m)
        res = W.fit(ParameterMap.identity(tiny_cohort()), config(on, ll_source=ll_source), trace=trace)
    assert len(A.MADE) == 1
    return res, A.MADE[0]


def zhex(z):
    return [float(x).hex() for x in z]


def zbytes(z):
    return np.asarray(z, float).tobytes()


UNIMODAL = [(M1, 0.0)]
TWO_BASINS = [(M1, 0.0), (M1 + 2.1 * unit("eta"), 5.0)]              # the eta walk crosses a ~3.2-nat dip
SHALLOW = [(M1, 0.0), (M1 + 1.8 * unit("eta"), 1.5)]                 # 1.5 nats up: below the re-fit's 1.9207
CHAIN = [(M1 + 2.1 * k * unit("eta"), 5.0 * k) for k in range(5)]   # five basins along eta, 5 nats apart
WIDE_KAPPA = np.array([0.3, 0.3, 0.3, 2.0])


# ---- the stage code and its constants --------------------------------------------------------------------------

def test_constants_are_jax2_1_0_1s_verbatim():
    """E:324-328 and :335-336, and the polish gain (E:316), copied; the bisection's threshold is the fit's chi2.ppf,
    not profile_ci's 3.8415 (D14)."""
    from sraging.compat.jax2_101 import claims as JC
    from sraging.compat.jax2_101 import estimator as JE
    from sraging.inference import stages as ST
    from sraging.inference import walker as W
    for k in ("_REFIT_MAX", "_REFIT_RESEED", "_LADDER_DEX", "_LADDER_RUNGS", "_LIB_K", "_BISECT_DEX", "_BISECT_MAX",
              "_POLISH_GAIN_TOL", "_DEV_STOP"):
        assert getattr(ST, k) == getattr(JE, k), k
    assert W._POLISH_GAIN_TOL == JE._POLISH_GAIN_TOL and W._LBFGS_MLE == JE._LBFGS_MLE
    assert ST.RECENTRE_NATS == 0.01 and ST.SC_EDGE_DEX == JC.SC_EDGE_DEX
    assert W.STAGES == STAGES


def test_every_switch_off_is_the_stage_free_fit(monkeypatch):
    """With every stage off, no stage function runs (each patched to raise) and the fit is the one it was: theta,
    loglik, intervals, counters and the whole request trace, byte for byte (the v033 configuration's bytes against
    v0.3.3 are tests/unit/test_walker_006b.py's)."""
    from sraging.inference import stages as ST

    def boom(*a, **k):
        raise AssertionError("a stage ran with its switch off")

    def patch(m):
        for name in ("refit", "basin_refit", "inner_polish", "bisect_brackets", "cross_polish", "recentre", "widen",
                     "library_starts"):
            m.setattr(ST, name, boom)
    a, oa = run(TWO_BASINS, (), patch=patch, ll_source="scipy")
    b, ob = run(TWO_BASINS, (), ll_source="scipy")
    assert zhex(a["theta"]) == zhex(b["theta"]) and float(a["loglik"]).hex() == float(b["loglik"]).hex()
    assert canon(a["ci"]) == canon(b["ci"]) and a["diagnostics"]["verdicts"] == b["diagnostics"]["verdicts"]
    assert oa.trace == ob.trace and oa.counters() == ob.counters()
    st = a["stages"]
    assert st["switches"] == {s: False for s in STAGES}
    for k in ("refit", "inner_polish", "bracket_bisect", "recentre", "widening"):
        assert st[k] == {"enabled": False}, k


@pytest.mark.parametrize("off", STAGES)
def test_a_switch_off_runs_none_of_its_code(off):
    """Every other stage on, `off` off and its functions patched to raise: the fit completes, and its record says
    disabled. (Off is not "fired nothing": nothing of it runs, no state, no counter.)"""
    from sraging.inference import stages as ST
    names = {"refit": ("refit", "basin_refit", "library_starts"), "inner_polish": ("inner_polish",),
             "bisect": ("bisect_brackets", "cross_polish"), "widen": ("widen",), "recentre": ("recentre",)}[off]

    def boom(*a, **k):
        raise AssertionError(f"{off} ran with its switch off")

    def patch(m):
        for n in names:
            m.setattr(ST, n, boom)
    res, _ = run(SHALLOW, [s for s in STAGES if s != off], patch=patch)
    key = {"bisect": "bracket_bisect", "widen": "widening"}.get(off, off)
    assert res["stages"][key] == {"enabled": False}
    assert res["stages"]["switches"][off] is False


@pytest.mark.parametrize("on", ["refit", "bisect", "widen"])
def test_a_stage_that_does_not_fire_leaves_the_request_trace(on):
    """On the unimodal likelihood the re-fit has no signature, no bracket is wider than 0.3 dex and no archive point
    lies beyond an edge: the fit with the stage on makes exactly the all-off fit's requests, and gives its bytes."""
    a, oa = run(UNIMODAL, (on,), ll_source="scipy")
    b, ob = run(UNIMODAL, (), ll_source="scipy")
    assert oa.trace == ob.trace and oa.counters() == ob.counters()
    assert zhex(a["theta"]) == zhex(b["theta"]) and float(a["loglik"]).hex() == float(b["loglik"]).hex()
    assert canon(a["ci"]) == canon(b["ci"]) and canon(a["claims"]) == canon(b["claims"])
    rec = a["stages"][{"bisect": "bracket_bisect", "widen": "widening"}.get(on, on)]
    assert rec["enabled"] is True
    if on == "refit":
        assert rec["fired"] is False and rec["stop"] == "no_signature" and rec["rounds"] == []
    if on == "bisect":
        assert rec["n_nodes"] == 0 and rec["n_solves"] == 0
    if on == "widen":
        assert rec["n_changed"] == 0


@pytest.mark.parametrize("on", ["inner_polish", "recentre"])
def test_a_stage_that_does_not_gain_leaves_theta_and_the_intervals(on):
    """Inner polish solves but finds nothing (the analytic profile has no stall); re-centring finds no point 0.01 nats
    above theta-hat. theta, loglik and the intervals are the all-off fit's."""
    a, _ = run(UNIMODAL, (on,), ll_source="scipy")
    b, _ = run(UNIMODAL, (), ll_source="scipy")
    assert zhex(a["theta"]) == zhex(b["theta"]) and float(a["loglik"]).hex() == float(b["loglik"]).hex()
    assert canon(a["ci"]) == canon(b["ci"])
    if on == "inner_polish":
        assert a["stages"]["inner_polish"]["n_solves"] > 0 and a["stages"]["inner_polish"]["n_improved"] == 0
    else:
        r = a["stages"]["recentre"]
        assert r["moved"] is False and r["gap_before"] <= 0.01 and r["polish"] is None


# ---- the re-fit (E:1619-1707, :2644-2687) ----------------------------------------------------------------------------

def test_refit_fires_on_a_planted_second_basin():
    on, _ = run(TWO_BASINS, ("refit",))
    off, _ = run(TWO_BASINS, ())
    r = on["stages"]["refit"]
    assert r["fired"] is True and r["n_refit"] == 1 and r["stop"] == "converged" and len(r["rounds"]) == 1
    rd = r["rounds"][0]
    assert rd["accepted"] is True and rd["trigger_param"] == "eta" and rd["trigger_gain"] > TOL
    assert rd["ll_after"] - rd["ll_before"] > TOL
    assert abs(math.log(on["theta"][0]) - TWO_BASINS[1][0][0]) < 0.01           # theta-hat in the second basin
    assert abs(math.log(off["theta"][0]) - M1[0]) < 0.01                       # off: the first basin
    assert on["loglik"] > off["loglik"] + 4.9
    assert r["stock"]["loglik"] == pytest.approx(off["loglik"], abs=1e-9)
    assert r["tol"] == TOL and r["refit_max"] == 3 and r["reseed"] is True


def test_refit_does_not_fire_below_its_threshold():
    """A node 1.5 nats above theta-hat is recorded (the walk's gain) but is no re-fit signature (1.9207)."""
    res, _ = run(SHALLOW, ("refit",))
    r = res["stages"]["refit"]
    g = res["diagnostics"]["grid"]["eta"]
    assert g["recentred"] is True and 1.0 < g["gain_nats"] < TOL
    assert r["fired"] is False and r["stop"] == "no_signature" and r["rounds"] == []


def test_refit_accepts_only_a_gain_above_its_threshold():
    """Through the seam: a re-fit returning a point exactly 1.9207 nats up is not accepted ("no_gain"); theta-hat
    stays."""
    from sraging.inference import stages as ST
    seen = {}

    def basin_refit(obj, fr, pts_all, ll, fg, fv, bounds, nm_opts, tol):
        seen["ll"] = ll
        return -(ll + tol), np.asarray(M1 + 2.1 * unit("eta"), float), {"starts": [], "ladder": [], "n_nodes": 0}
    res, _ = run(TWO_BASINS, ("refit",), patch=lambda m: m.setattr(ST, "basin_refit", basin_refit))
    r = res["stages"]["refit"]
    assert r["fired"] is True and r["stop"] == "no_gain" and r["n_refit"] == 0
    assert r["rounds"][0]["accepted"] is False
    off, _ = run(TWO_BASINS, ())
    assert zhex(res["theta"]) == zhex(off["theta"])


def test_refit_runs_at_most_three_rounds():
    """Five basins along eta; each re-fit (seam) returns the next basin's centre, evaluated. After three accepted
    rounds a walk still sees a better basin: the loop stops at the cap."""
    from sraging.inference import stages as ST

    def next_basin(obj, fr, pts_all, ll, fg, fv, bounds, nm_opts, tol):
        z = next(np.asarray(m, float) for m, g in CHAIN if g > ll + tol)
        v, _ = obj.nll_grad(z)
        return float(v), z, {"starts": [], "ladder": [], "n_nodes": 0, "chosen": "seam"}
    res, _ = run(CHAIN, ("refit",), patch=lambda m: m.setattr(ST, "basin_refit", next_basin))
    r = res["stages"]["refit"]
    assert r["fired"] is True and r["n_refit"] == 3 and len(r["rounds"]) == 3 and r["stop"] == "cap"
    for d in r["rounds"]:
        assert d["accepted"] is True and d["trigger_gain"] > TOL and d["ll_after"] - d["ll_before"] > TOL
    assert zhex(res["z_hat"]) == zhex(CHAIN[3][0])                             # the fourth basin; the fifth is capped
    assert max(g.get("gain_nats", 0.0) for g in res["diagnostics"]["grid"].values()) > TOL   # the signature at the cap


# ---- inner polish (E:1374-1415) -----------------------------------------------------------------------------------

def test_inner_polish_improves_a_stalled_inner_node():
    """Node value injection: just before each side's inner polish, the node just inside the edge is lowered by 0.05
    nats (keeping its z). The inner polish re-solves it from the MLE's, the seed's and the edge node's nuisance and
    raises it back to the profile."""
    from sraging.inference import stages as ST
    real = ST.inner_polish
    planted = []

    def stalled(obj, fr, st, theta, i, fidx, pts, ll_ref, thr, z_mle, z_seed, sgn, library):
        pts.sort(key=lambda x: x[0])
        jmax = int(np.nanargmax([q[1] for q in pts]))
        order = list(range(jmax - 1, -1, -1)) if sgn < 0 else list(range(jmax + 1, len(pts)))
        j_out = next((j for j in order if 2.0 * (ll_ref - pts[j][1]) >= thr), None)
        if j_out is not None and order.index(j_out) > 0:
            j_in = order[order.index(j_out) - 1]
            if 2.0 * (ll_ref - (pts[j_in][1] - 0.05)) < thr:
                planted.append((fr.names[i], pts[j_in][0], pts[j_in][1]))
                pts[j_in][1] -= 0.05
        return real(obj, fr, st, theta, i, fidx, pts, ll_ref, thr, z_mle, z_seed, sgn, library)
    res, _ = run(UNIMODAL, ("inner_polish",), patch=lambda m: m.setattr(ST, "inner_polish", stalled))
    rec = res["stages"]["inner_polish"]
    assert len(planted) >= 4
    assert rec["n_improved"] == len(planted) and rec["n_solves"] >= 2 * len(planted)
    for p, v, ll0 in planted:
        node = next(n for n in res["profiles"][p]["nodes"] if n[0] == v)
        assert node[1] == pytest.approx(ll0, abs=1e-6)                         # back on the profile (was -0.05)


# ---- bracket bisection (E:1418-1543) ------------------------------------------------------------------------------

def test_bisection_adds_a_node_in_a_bracket_wider_than_0_3_dex():
    from sraging.inference import stages as ST
    thr = float(chi2.ppf(0.95, 1))
    on, _ = run([(M1, 0.0)], ("bisect",), scales=WIDE_KAPPA)
    off, _ = run([(M1, 0.0)], (), scales=WIDE_KAPPA)
    pts_off = [list(n) for n in off["profiles"]["kappa"]["nodes"]]
    widths = [ST.bracket_dex(pts_off, b) for b in ST.ci_brackets(pts_off, thr).values()]
    assert max(w for w in widths if w is not None) > 0.3                        # the walk's own bracket is wide
    rec = on["stages"]["bracket_bisect"]
    kb = rec["params"]["kappa"]
    steps = kb["lower"]["steps"] + kb["upper"]["steps"]
    total = sum(len(v[sd]["steps"]) for v in rec["params"].values() for sd in ("lower", "upper"))
    assert len(steps) >= 1 and rec["n_nodes"] == total and not any(s.get("failed") for s in steps)
    assert all(s["width_dex"] > 0.3 for s in steps) and rec["n_solves"] >= len(steps)
    new = {s["value"] for s in steps}
    assert new <= {n[0] for n in on["profiles"]["kappa"]["nodes"]}             # the midpoints are nodes
    assert not new & {n[0] for n in off["profiles"]["kappa"]["nodes"]}
    for sd in ("lower", "upper"):
        if kb[sd]["steps"]:
            assert kb[sd]["width_dex"] <= 0.3 or kb[sd]["capped"]
    assert rec["thr"] == thr and rec["thr"] != 3.8415 and rec["dex"] == 0.3 and rec["max_per_side"] == 6


# ---- widening (JC:217-308; E:2215-2306) -------------------------------------------------------------------------

def plant_rows(rows):
    """Three archive points, set relative to the best real row: eta 0.1 dex beyond its upper edge and 1 nat down;
    epsilon at its box top and 0.5 nats down; kappa beyond its lower edge but 2.5 nats down (outside thr/2)."""
    best = max(r.ll for r in rows)
    z_eta = M1.copy()
    z_eta[0] += 1.96 * 0.3 + 0.1 * math.log(10)
    z_eps = M1.copy()
    z_eps[2] = math.log(1e3)
    z_kap = M1.copy()
    z_kap[3] -= 1.96 * 0.3 + 0.2 * math.log(10)
    return [(z_eta, best - 1.0), (z_eps, best - 0.5), (z_kap, best - 2.5)]


def test_widening_changes_a_claim_with_an_archive_point_beyond_its_edge():
    """Archive point injection. eta's upper edge moves out to the planted eta; epsilon's upper side opens (the point
    is within 0.01 dex of the box: closed -> lower_bound); kappa (2.5 nats down) and beta are untouched; no point
    moves. Off: the claims are the profile's, exactly."""
    on, _ = run(UNIMODAL, ("widen",), plant=plant_rows)
    off, _ = run(UNIMODAL, (), plant=plant_rows)
    w = on["stages"]["widening"]
    recs = {r["parameter"]: r for r in w["widening"]}
    claims = {c["parameter"]: c for c in on["claims"]}
    prof = {c["parameter"]: c for c in off["claims"]}
    assert canon(w["claims_profile"]) == canon(off["claims"])
    sc = on["self_consistency"]
    planted_eta = math.exp(M1[0] + 1.96 * 0.3 + 0.1 * math.log(10))
    assert recs["eta"]["changed"] and claims["eta"]["upper"] == sc["extents"]["eta"]["qmax"]
    assert claims["eta"]["upper"] == pytest.approx(planted_eta)
    assert claims["eta"]["upper"] > prof["eta"]["upper"] and recs["eta"]["upper_moved_dex"] > 0.09
    assert claims["eta"]["lower"] == prof["eta"]["lower"] and claims["eta"]["shape"] == "closed"
    assert recs["epsilon"]["opened"] == ["upper"] and claims["epsilon"]["shape"] == "lower_bound"
    assert "upper" not in claims["epsilon"]
    assert not recs["kappa"]["changed"] and not recs["beta"]["changed"]
    assert canon(claims["kappa"]) == canon(prof["kappa"]) and canon(claims["beta"]) == canon(prof["beta"])
    for p in SR:
        if "point" in claims[p]:
            assert claims[p]["point"] == prof[p]["point"]                    # the point never moves
    assert w["n_changed"] == 2 and w["n_shape_changes"] == 1 and w["edge_dex"] == 0.01
    assert off["stages"]["widening"] == {"enabled": False}
    for p in SR:                                                             # sc_extents(store_z=True)
        assert "z_qmax" in sc["extents"][p]


# ---- re-centring (FR-008; research R3, R4) ----------------------------------------------------------------------

def test_recentring_moves_theta_hat_to_the_archive_best_row_and_polishes():
    """The 1.5-nat basin: no re-fit; the archive's best row (a walk solve) beats theta-hat by ~1.5 nats. theta-hat moves
    there (exact z bytes), one bounded L-BFGS-B from it gains and is kept; every claim's point moves with theta-hat;
    both moves are recorded; the reported loglik is the value at theta-hat's exact z."""
    on, obj = run(SHALLOW, ("refit", "recentre"))
    off, _ = run(SHALLOW, ("refit",))
    r = on["stages"]["recentre"]
    assert on["stages"]["refit"]["fired"] is False
    assert r["moved"] is True and 1.0 < r["gap_before"] < TOL
    zb = np.array(r["best"]["z"])
    assert zb.tobytes() in {row.z for row in obj.archive()}
    assert r["best"]["ll"] == pytest.approx(r["ll_before"] + r["gap_before"], abs=1e-9)
    pol = r["polish"]
    assert pol["kept"] is True and pol["gain"] > 0 and r["polish_gain"] == pol["gain"]
    assert zhex(on["z_hat"]) == zhex(pol["z"])
    assert zhex(on["theta"]) == zhex(np.exp(np.array(on["z_hat"])))
    assert abs(on["z_hat"][0] - SHALLOW[1][0][0]) < 1e-3
    assert float(on["loglik"]).hex() == float(obj.f(np.array(on["z_hat"]))).hex()
    assert on["loglik"] - off["loglik"] > 1.4
    assert r["gap_after"] <= 0.01 and on["self_consistency"]["stale"] == "none"
    for c in on["claims"]:
        if "point" in c:
            assert c["point"] == pytest.approx(on["theta"][SR.index(c["parameter"])], rel=0, abs=0)
    assert off["stages"]["recentre"] == {"enabled": False}
    assert off["self_consistency"]["gap_nats"] > 1.0 and off["self_consistency"]["stale"] == "minor"


def test_recentring_keeps_the_best_row_when_its_polish_does_not_gain():
    """Through the seam `stages.recentre`: the second basin's exact centre is evaluated just before re-centring (an
    archive point at a stationary maximum). theta-hat moves to its exact bytes; the polish cannot gain there and is
    not kept."""
    from sraging.inference import stages as ST
    real = ST.recentre
    m2 = np.asarray(SHALLOW[1][0], float)

    def recentre(obj, fr, z_hat, fg, fv, bounds):
        obj.nll(m2.copy())
        return real(obj, fr, z_hat, fg, fv, bounds)
    res, obj = run(SHALLOW, ("recentre",), patch=lambda m: m.setattr(ST, "recentre", recentre))
    r = res["stages"]["recentre"]
    assert r["moved"] is True and zbytes(r["best"]["z"]) == m2.tobytes()
    assert r["polish"]["kept"] is False and not r["polish"]["gain"] > 0
    assert zbytes(res["z_hat"]) == m2.tobytes()
    assert zhex(res["theta"]) == zhex(np.exp(m2))
    for c in res["claims"]:
        if "point" in c:
            assert c["point"] == math.exp(m2[SR.index(c["parameter"])])


def test_recentring_runs_before_the_extents_and_leaves_the_intervals():
    """Order: re-centring (and its polish), then sc_extents over the final archive, then the widening. profile_ci's
    intervals and verdicts do not change; the extents read every point the re-centring evaluated."""
    from sraging.inference import stages as ST
    calls, sizes = [], {}
    real_r, real_e, real_w = ST.recentre, ST.extents, ST.widen

    def recentre(obj, fr, *a, **k):
        calls.append("recentre")
        sizes["before"] = len(obj.archive())
        out = real_r(obj, fr, *a, **k)
        sizes["after"] = len(obj.archive())
        return out

    def extents(obj, fr, *a, **k):
        calls.append("extents")
        sizes["extents"] = len(obj.archive())
        return real_e(obj, fr, *a, **k)

    def widen(*a, **k):
        calls.append("widen")
        return real_w(*a, **k)

    def patch(m):
        m.setattr(ST, "recentre", recentre)
        m.setattr(ST, "extents", extents)
        m.setattr(ST, "widen", widen)
    on, obj = run(SHALLOW, ("recentre", "widen"), patch=patch)
    off, _ = run(SHALLOW, ("widen",))
    assert calls == ["recentre", "extents", "widen"]
    assert sizes["after"] > sizes["before"] and sizes["extents"] >= sizes["after"]
    sc = on["self_consistency"]
    assert sc["n_points"] == len(obj.archive()) == on["archive_points"]
    assert sc["ll_hat"] == on["loglik"]
    assert on["stages"]["recentre"]["moved"] is True
    assert canon(on["ci"]) == canon(off["ci"])
    assert on["diagnostics"]["verdicts"] == off["diagnostics"]["verdicts"]
    assert zhex(on["theta"]) != zhex(off["theta"])


# ---- when every MLE start fails (research R5) ---------------------------------------------------------------------

def test_all_starts_failed_runs_no_stage():
    from sraging.inference import walker as W

    def infinite(obj, fun_grad, fun_val, z0, bounds, opts, nm_opts, z_alt=None, no_nm=False):
        return float("inf"), np.asarray(z0, float), True
    res, obj = run(TWO_BASINS, STAGES, patch=lambda m: m.setattr(W, "_lbfgs", infinite))
    assert res["diagnostics"] == {"error": "all starts failed"} and math.isnan(res["loglik"])
    for k in ("refit", "inner_polish", "bracket_bisect", "recentre", "widening"):
        assert res["stages"][k] == {"enabled": True, "status": "not run", "reason": "all starts failed"}, k
    assert res["z_hat"] is None and res["self_consistency"] is None
