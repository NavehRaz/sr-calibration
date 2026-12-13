"""Spec 006b T028 (FR-026; US6; constitution X): the leverage check on profile_engine's own objective
(`sraging.inference.leverage.check_engine`), and the kappa ends from the walk.

The cohorts are tests/unit/data/small_cohort.csv (delta = 1): CLEAN is it without its first row (n = 299), PLANTED is it
with that row's death moved to age 0 (n = 300), so PLANTED without its row 1 is CLEAN, row for row. The age-0 death is
the ITP control's kind (spec 003f): the SR model gives it essentially no probability, so it pulls the fit.

By default (cheap):
- the check's flow on planted pieces (terms, refits and reduced log-likelihoods stubbed), against `check_v033` run on
  the same pieces: the same labels, ratios and costs in the same block, the engine's naming profile_engine and its
  configuration, parameter vectors by name; a flag, a stationary no_flag, a non-stationary theta-hat whose warm start
  cannot move (`not_assessed`, with the reason), both refits failing, no theta-hat, an exception;
- the reduced cohort; theta-hat's exact z; the terms, G and H on J's objective at a fixed theta;
- `walker.mle_stage`'s refusals, and its every-start-failed result against `v033_mle.mle_stage`'s;
- the kappa ends' definition and box-limited labels on planted walk nodes; the wiring (fit_v033 keeps check_v033).

`slow` (opt-in, `pytest -m slow`; Mac CPU measured 2026-11-17): one J fit of PLANTED through `profile_engine.fit`
(~5 min with its check), the MLE stage of CLEAN and its check (~1 min), the non-stationary case on CLEAN's objective
(~40 s), and `walker.mle_stage` in the v033 configuration against `v033_mle.mle_stage` on two tiny cohorts (~1 min).
"""
import ast
import math
import os

import numpy as np
import pytest

from sraging import Cohort
from sraging.errors import UnsupportedOptionError
from sraging.result import canon

pytestmark = pytest.mark.engine

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CSV = os.path.join(REPO, "tests", "unit", "data", "small_cohort.csv")
SR = ("eta", "beta", "epsilon", "kappa")
BOX = {"eta": (1e-12, 1e3), "beta": (1e-12, 1e3), "epsilon": (1e-12, 1e3), "kappa": (0.001, 300.0)}
#: near CLEAN's MLE (walker.mle_stage in J, measured 2026-11-17): a fixed theta for the derivative tests
THETA_NEAR = {"eta": 8.28e-4, "beta": 6.44e-3, "epsilon": 2.16e-3, "kappa": 1.18e-3}


def _base():
    return Cohort.from_csv(CSV, delta=1.0, name="small_cohort-delta1")


def clean() -> Cohort:
    b = _base()
    return Cohort.from_arrays(np.asarray(b.ages)[1:], np.asarray(b.events)[1:], delta=1.0, name="clean")


def planted() -> Cohort:
    b = _base()
    a, e = np.asarray(b.ages, float).copy(), np.asarray(b.events, int).copy()
    assert e[0] == 1
    a[0] = 0.0
    return Cohort.from_arrays(a, e, delta=1.0, name="planted-age0")


def J():
    from sraging.calibrators import profile_engine as PE
    return PE.J_CONFIGURATION


# ---- the flow on planted pieces (cheap) ------------------------------------------------------------------------------

def _stub_cohort(n=30):
    rng = np.random.default_rng(3)
    return Cohort.from_arrays(np.round(rng.uniform(20, 70, n)), np.ones(n, int), delta=1.0, name="stub")


Z0 = np.log([3e-3, 0.3, 0.5, 1.0])


def _plant(m, c, *, move, gain, gradient, warm_moves=True, fail=False):
    """Stubs for both checks: G puts row 3 on top, H is negative definite; the MLE stage without a row moves z by
    `move` (theta-hat's z = Z0) and gains `gain` nats there; the warm start returns its start unless `warm_moves`
    (then half way to the MLE stage's point). `gradient` at theta-hat; `fail`: both refits fail."""
    import sraging.inference.leverage as LE
    import sraging.leverage as LEV
    n = c.n
    G = np.full((n, 4), 0.01)
    G[3] = [5.0, -4.0, 3.0, 1.0]
    H = -np.diag([200.0, 150.0, 120.0, 90.0])
    terms = -np.linspace(3.0, 4.0, n)
    z_new = Z0 + np.asarray(move, float)

    def td(*a, **k):
        return {"terms": terms, "G": G, "H": H, "gradient": np.asarray(gradient, float),
                "hessian_source": "finite_difference", "inputs": {"t": np.asarray(c.ages, float), "box": BOX},
                "grid": {"policy": "stub", "policy_version": 0, "N": 1}}

    def ll(drop_row, z):
        """Without a row: -1000 at theta-hat, -1000 + gain at the MLE stage's point. On the full data: a maximum at
        theta-hat."""
        if drop_row is None:
            d = np.asarray(z, float) - Z0
            return float(-1000.0 - 0.5 * np.sum(d * d))
        d = np.asarray(z, float) - z_new
        return float(-1000.0 + gain * (1.0 - np.sum(d * d) / max(float(np.sum(np.asarray(move, float) ** 2)), 1e-300)))

    def warm_z(z0, drop_row):
        if not warm_moves:
            return np.asarray(z0, float)
        return 0.5 * (np.asarray(z0, float) + (z_new if drop_row is not None else Z0))

    def by(v):
        return {p: float(x) for p, x in zip(SR, v)}

    def failed(*a, **k):
        return {"status": "failed", "reason": "planted", "theta": None, "z": None, "cpu_s": 0.0}
    # the engine's pieces
    m.setattr(LE, "terms_and_derivatives", td)
    m.setattr(LE, "refit_mle", failed if fail else
              (lambda cohort, j, config: {"status": "ok", "reason": None, "theta": by(np.exp(z_new)), "z": by(z_new),
                                          "loglik_stage": None, "cpu_s": 0.0}))
    m.setattr(LE, "refit_warm", failed if fail else
              (lambda cohort, j, z0, config: {"status": "ok", "reason": None, "theta": by(np.exp(warm_z(z0, j))),
                                              "z": by(warm_z(z0, j)), "loglik_stage": None, "cpu_s": 0.0}))
    m.setattr(LE, "reduced_loglik", lambda cohort, j, zs, config: [ll(j, z) for z in zs])
    # check_v033's, the same pieces
    m.setattr(LEV, "terms_and_derivatives_v033", lambda cohort, z: td())
    m.setattr(LEV, "refit_mle_v033", failed if fail else
              (lambda cohort, j: {"status": "ok", "reason": None, "theta": [float(x) for x in np.exp(z_new)],
                                  "loglik_stage": None, "cpu_s": 0.0}))
    m.setattr(LEV, "refit_warm_v033", failed if fail else
              (lambda cohort, j, z0: {"status": "ok", "reason": None,
                                      "theta": [float(x) for x in np.exp(warm_z(z0, j))], "loglik_stage": None,
                                      "cpu_s": 0.0}))
    m.setattr(LEV, "reduced_loglik_v033", lambda cohort, j, zs: [ll(j, z) for z in zs])


def _both(c, **kw):
    """(check_engine, check_v033) on the same planted pieces, theta-hat = exp(Z0)."""
    from sraging.inference.leverage import check_engine
    from sraging.leverage import check_v033
    from sraging.params import SRParams
    th = SRParams(**{p: float(x) for p, x in zip(SR, np.exp(Z0))})
    with pytest.MonkeyPatch.context() as m:
        _plant(m, c, **kw)
        return (check_engine(c, th, {}, config=J(), fit_cpu_s=10.0, version="1.0.0"),
                check_v033(c, th, {}, fit_cpu_s=10.0))


#: the block's numbers both checks compute from the same pieces
SAME = ("label", "gap_sd", "share", "influence", "dropped", "n_tied_top", "ratios", "R", "ll_ref", "ll_new",
        "ll_by_start", "delta_total", "delta_nats", "labels")


def _close(x, y, where=""):
    """Equal structure; floats equal to 1e-12 relative (check_v033 carries a refit's theta and takes its log again,
    the engine keeps its z: the last ulp may differ)."""
    if isinstance(x, dict):
        assert isinstance(y, dict) and set(x) == set(y), where
        for k in x:
            _close(x[k], y[k], f"{where}.{k}")
    elif isinstance(x, (list, tuple)):
        assert isinstance(y, (list, tuple)) and len(x) == len(y), where
        for i, (u, v) in enumerate(zip(x, y)):
            _close(u, v, f"{where}[{i}]")
    elif isinstance(x, float) and not isinstance(x, bool):
        assert y == pytest.approx(x, rel=1e-12, abs=1e-300, nan_ok=True), where
    else:
        assert x == y, where


def _same_as_v033(a, b):
    assert set(b) - {"provenance"} <= set(a)
    for k in SAME:
        if k == "influence":
            x, y = dict(a[k]), dict(b[k])
            hx, hy = x.pop("hessian"), y.pop("hessian")
            _close(x, y, k)
            assert hx["free"] == dict(zip(SR, hy["free"])) and hx["active"] == [SR[i] for i in hy["active"]]
            _close({q: v for q, v in hx.items() if q not in ("free", "active")},
                   {q: v for q, v in hy.items() if q not in ("free", "active")}, "hessian")
        else:
            _close(a.get(k), b.get(k), k)
    assert a["refit"]["start"] == b["refit"]["start"]
    assert a["at_theta_hat"]["free_gradient_norm"] == b["at_theta_hat"]["free_gradient_norm"]
    assert a["at_theta_hat"]["gradient"] == dict(zip(SR, b["at_theta_hat"]["gradient"]))   # by name


def test_a_planted_influential_row_is_flagged_as_check_v033_flags_it():
    from sraging.warnings import leverage_warnings
    c = _stub_cohort()
    a, b = _both(c, move=[math.log(3.0), 0.0, 0.0, 0.0], gain=5.0, gradient=[0.0] * 4)
    assert a["label"] == b["label"] == "flag"
    assert a["dropped"] == {"row": 4, "age": float(c.ages[3]), "event": 1}
    assert a["R"]["all4"] == pytest.approx(3.0) and a["delta_total"] == pytest.approx(5.0)
    _same_as_v033(a, b)
    (w,) = leverage_warnings(a)
    assert w.code == "LEVERAGE" and "rests on one individual" in w.message and "R-9" not in w.message
    assert a["provenance"]["calibrator"] == "profile_engine" and a["provenance"]["configuration"] == "J"
    assert a["provenance"]["config"] == J().summary() and a["version"] == "1.0.0"
    assert a["refits"]["mle_stage"]["theta"].keys() == set(SR)                  # by name, never positional
    assert a["cost"]["cpu_s"] >= 0 and a["cost"]["share_of_fit"] == a["cost"]["cpu_s"] / 10.0


def test_a_stationary_theta_hat_with_no_influential_row_is_not_flagged():
    from sraging.warnings import leverage_warnings
    a, b = _both(_stub_cohort(), move=[0.01, 0.0, 0.0, 0.0], gain=0.01, gradient=[0.0] * 4, warm_moves=False)
    assert a["label"] == b["label"] == "no_flag" and leverage_warnings(a) == ()
    assert a["g0"]["status"] == "ok" and a["g0"]["g0"] == 0.0
    _same_as_v033(a, b)


def test_a_non_stationary_theta_hat_the_warm_start_cannot_leave_is_not_assessed():
    """003g's rule (Naveh Da; DV-3), as check_v033 applies it: g0 == 0 at a free gradient above G_CRIT_PER_IND per
    individual. Its stationary twin is the test above; a gradient on a coordinate at its box bound is not free."""
    from sraging.leverage_rule import G_CRIT_PER_IND
    from sraging.warnings import leverage_warnings
    c = _stub_cohort()
    a, b = _both(c, move=[0.01, 0.0, 0.0, 0.0], gain=0.01, gradient=[1.0, 0.0, 0.0, 0.0], warm_moves=False)
    assert a["label"] == b["label"] == "not_assessed"
    assert "could not move from theta-hat" in a["reason"] and "g0 = 0" in a["reason"]
    assert a["at_theta_hat"]["free_gradient_per_individual"] == pytest.approx(1.0 / c.n)
    assert 1.0 / c.n > G_CRIT_PER_IND
    _same_as_v033(a, b)
    (w,) = leverage_warnings(a)
    assert "could not assess" in w.message


def test_both_refits_failing_is_failed_never_a_pass():
    from sraging.warnings import leverage_warnings
    a, b = _both(_stub_cohort(), move=[0.0] * 4, gain=0.0, gradient=[0.0] * 4, fail=True)
    assert a["label"] == b["label"] == "failed" and a["reason"].startswith("both refits failed")
    assert leverage_warnings(a)[0].code == "LEVERAGE"


def test_no_theta_hat_and_an_exception_are_not_run_with_the_reason():
    import sraging.inference.leverage as LE
    c = _stub_cohort()
    out = LE.check_engine(c, None, {}, config=J())
    assert out["label"] == "not_run" and out["reason"] == "no theta-hat to check" and "cpu_s" in out["cost"]

    def boom(*a, **k):
        raise ZeroDivisionError("planted")
    with pytest.MonkeyPatch.context() as m:
        m.setattr(LE, "terms_and_derivatives", boom)
        out = LE.check_engine(c, {p: float(x) for p, x in zip(SR, np.exp(Z0))}, {}, config=J())
    assert out["label"] == "not_run" and out["reason"] == "ZeroDivisionError: planted"


# ---- the pure pieces (cheap) -----------------------------------------------------------------------------------------

def test_the_reduced_cohort_is_the_others_in_order():
    from sraging.inference.leverage import without_row
    p, c = planted(), clean()
    r = without_row(p, 0)
    assert np.array_equal(r.ages, c.ages) and np.array_equal(r.events, c.events)
    assert (r.delta, r.continuous, r.time_unit) == (p.delta, p.continuous, p.time_unit) and "without row 1" in r.name
    mid = without_row(p, 5)
    assert mid.n == p.n - 1 and np.array_equal(mid.ages, np.delete(np.asarray(p.ages), 5))
    assert without_row(p, None) is p
    with pytest.raises(IndexError):
        without_row(p, p.n)
    with pytest.raises(UnsupportedOptionError):
        without_row(Cohort.from_csv(CSV, delta=1.0, window=(5.0, float("inf"))), 0)


def test_theta_hats_exact_z_is_used_when_the_fit_reports_it():
    from sraging.inference.leverage import theta_z
    from sraging.params import SRParams
    z = np.log([8.28e-4, 6.44e-3, 2.16e-3, 1.18e-3]) + 1e-17
    th = SRParams(**{p: float(x) for p, x in zip(SR, np.exp(z))})
    est = {"estimate": {"params": list(SR), "theta_z": [float(x) for x in z]}}
    zz, src = theta_z(th, est)
    assert src == "estimate.theta_z" and zz.tobytes() == z.tobytes()
    other = {"estimate": {"params": list(SR), "theta_z": [float(x) + 1e-9 for x in z]}}   # not theta-hat's z
    assert theta_z(th, other)[1] == "log(theta_hat)" and theta_z(th, {})[1] == "log(theta_hat)"


def test_terms_g_and_h_on_js_objective_at_a_fixed_theta():
    """The Evaluator is the configuration's objective's: its gradient is the objective's, byte for byte; the terms sum
    to the objective's value; G's rows sum to the gradient (value march vs gradient march); H is the symmetrised
    central difference of that gradient. The reduced cohort's objective has its own grid by the same policy."""
    from sraging.inference import leverage as LE
    from sraging.leverage import FD_STEP
    c, cfg = clean(), J()
    z = np.log([THETA_NEAR[p] for p in SR])
    td = LE.terms_and_derivatives(c, z, cfg)
    obj, b = LE.objective(c, cfg)
    assert b == BOX and td["inputs"]["box"] == BOX and td["terms"].shape == (c.n,) and td["G"].shape == (c.n, 4)
    v, g = obj.nll_grad(z)
    assert np.array_equal(td["gradient"], -g)
    assert float(np.sum(td["terms"])) == pytest.approx(-v, rel=1e-12, abs=0)
    assert np.allclose(td["G"].sum(axis=0), td["gradient"], rtol=1e-3, atol=1e-3)
    H = np.zeros((4, 4))
    for k in range(4):
        zp, zm = z.copy(), z.copy()
        zp[k] += FD_STEP
        zm[k] -= FD_STEP
        H[:, k] = (-obj.nll_grad(zp)[1] + obj.nll_grad(zm)[1]) / (2 * FD_STEP)
    assert np.array_equal(td["H"], 0.5 * (H + H.T))
    assert td["grid"]["policy"] == "jax2-1.0.1" and obj.exceptions == "raise"
    # PLANTED without row 1 is CLEAN: its objective (on its own grid, by the same policy) gives CLEAN's value, exactly
    assert LE.reduced_loglik(planted(), 0, [z], cfg) == [-obj.nll(z)]


# ---- walker.mle_stage (cheap parts) ----------------------------------------------------------------------------------

def test_mle_stage_refuses_before_building():
    from sraging.inference import walker as W
    from sraging.inference.coords import ParameterMap

    def boom(*a, **k):
        raise AssertionError("built before the refusal")
    with pytest.MonkeyPatch.context() as m:
        m.setattr(W, "CohortObjective", boom)
        with pytest.raises(UnsupportedOptionError):
            W.mle_stage(ParameterMap.identity(clean()), object())
        with pytest.raises(UnsupportedOptionError):
            W.mle_stage(clean(), J())
        with pytest.raises(UnsupportedOptionError):
            W.mle_stage(ParameterMap.identity(clean()), J(), kappa_max=100.0)


def test_mle_stage_with_every_start_failing_is_v033_mles():
    """v033 configuration, every start's L-BFGS-B raising (both modules): v0.3.3 swallows it, and the result is the
    seed, loglik NaN, status "all starts failed" -- `v033_mle.mle_stage`'s. The seed (~12 s CPU) is stubbed in both,
    with one seed: what is compared is what each does with it."""
    from sraging import v033_mle
    from sraging.compat.v033 import estimator as V
    from sraging.compat.v033 import fp_curvefit as FC
    from sraging.inference import walker as W
    from sraging.inference.coords import ParameterMap

    def fail(*a, **k):
        raise RuntimeError("planted: the MLE start fails")

    def seed(t, e, xc=1.0):
        return {"eta": 8.1e-4, "beta": 6.3e-3, "epsilon": 2.2e-3, "k": 1.3e-3}
    c = clean()
    with pytest.MonkeyPatch.context() as m:
        m.setattr(W, "_lbfgs", fail)
        m.setattr(V, "_lbfgs", fail)
        m.setattr(W, "fp_curvefit_seed", seed)
        m.setattr(FC, "fp_curvefit_seed", seed)                       # v033_mle imports it at call time
        w = W.mle_stage(ParameterMap.identity(c), W.v033_configuration())
        v = v033_mle.mle_stage(c.ages, c.events, c.delta)
    assert w["status"] == v["status"] == "all starts failed" and w["z"] is None and math.isnan(w["loglik"])
    assert canon([w["theta"][p] for p in SR]) == canon(v["theta"]) == canon([8.1e-4, 6.3e-3, 2.2e-3, 1.3e-3])
    assert w["exc_counts"] == {"RuntimeError": 2} and canon(w["solver"]) == canon(v["solver"])


# ---- the kappa ends and the wiring (cheap) ---------------------------------------------------------------------------

def test_the_kappa_ends_are_walk_nodes_with_box_limited_ends_labelled():
    """profile_engine's ends come from the walker's own final kappa nodes (`kappa_walk`), with profile_v033's
    definition; an end at the kappa box edge is labelled box-limited, one inside it is not."""
    from sraging.calibrators import profile_engine as PE
    from sraging.calibrators import profile_v033 as PV
    nodes = [[0.001, -100.5, [-9.0, -3.0, -6.0, math.log(0.001)]],     # at the box floor, 0.5 below the best
             [0.01, -100.0, [-9.1, -3.1, -6.1, math.log(0.01)]],         # the best
             [1.0, -101.9, [-9.3, -3.3, -6.3, 0.0]],                       # 1.9 below: the upper end
             [10.0, -102.0, [-9.4, -3.4, -6.4, math.log(10.0)]]]          # 2.0 below: outside
    res = {"profiles": {"kappa": {"coords": SR, "walked": "kappa", "nuisance": SR[:3], "nodes": nodes}}}
    ke = PV.kappa_ends_v033(PE.kappa_walk(res), PE.BOX)
    assert ke["definition"] == PV.KAPPA_END_DEFINITION and ke["definition"].startswith("walk nodes")
    assert (ke["kappa_lo"], ke["kappa_hi"]) == (0.001, 1.0)
    assert ke["theta_lo"] == [math.exp(-9.0), math.exp(-3.0), math.exp(-6.0), 0.001]
    assert ke["box_limited_lo"] is True and ke["box_limited_hi"] is False
    nodes[0][1] = -102.5                                                    # the floor out of reach: not an end
    ke = PV.kappa_ends_v033(PE.kappa_walk(res), PE.BOX)
    assert ke["kappa_lo"] == 0.01 and ke["box_limited_lo"] is False


def _calls(fn_name):
    src = open(os.path.join(REPO, "src", "sraging", "calibrators", "profile_engine.py")).read()
    fn = next(n for n in ast.walk(ast.parse(src)) if isinstance(n, ast.FunctionDef) and n.name == fn_name)
    return [n for n in ast.walk(fn) if isinstance(n, ast.Call)]


def _name(call):
    return getattr(call.func, "id", None) or getattr(call.func, "attr", None)


def test_the_j_configuration_runs_the_engine_check_and_v033_keeps_check_v033():
    """fit (J) calls check_engine with its configuration, and leverage_warnings with no caveat (T044: G3's rates do not
    exceed 003f's null, below); fit_v033 still calls check_v033 with profile_v033's caveat (G1 and the shim patch it)."""
    j = _calls("fit")
    assert [c for c in j if _name(c) == "check_engine"] and not [c for c in j if _name(c) == "check_v033"]
    (ce,) = [c for c in j if _name(c) == "check_engine"]
    assert {k.arg for k in ce.keywords} >= {"config", "fit_cpu_s"}
    (lw,) = [c for c in j if _name(c) == "leverage_warnings"]
    assert [(k.arg, ast.unparse(k.value)) for k in lw.keywords] == [("caveat", "LEVERAGE_CAVEAT")]   # None: T044
    v = _calls("fit_v033")
    assert [c for c in v if _name(c) == "check_v033"] and not [c for c in v if _name(c) == "check_engine"]
    assert all(any(k.arg == "caveat" for k in c.keywords) for c in v if _name(c) == "leverage_warnings")



def test_g3s_leverage_rates_do_not_exceed_003fs_null_so_the_flag_carries_no_caveat():
    """T044 (C10, FR-026): the flag and refusal rates of G3's 85 J-configuration fits (the acceptance record) beside
    003f's null, its 26 median drops read from panel_003f.json itself. Neither rate exceeds the null, so the engine's
    flag message carries no caveat (profile_v033's carries R-9's): the wiring test above pins the call."""
    import json
    res = os.path.join(REPO, "tests", "acceptance", "results")
    g3 = json.load(open(os.path.join(res, "g3_006b.json")))
    assert g3["status"] == "pass" and g3["status_for_acceptance"] == "acceptance" and not g3["tree_dirty"]
    lev, null = g3["report"]["leverage"], json.load(open(os.path.join(res, "panel_003f.json")))["median_drops"]
    assert lev["null_003f"]["median_drops"] == null                                   # the record's copy is 003f's
    refusing = set(lev["refusal_labels"])
    assert refusing == {"not_assessed", "not_assessable", "failed", "not_run"}
    assert sum(lev["labels"].values()) == lev["n"] == 85 and sum(null["labels"].values()) == null["n"] == 26
    flags, refusals = lev["labels"].get("flag", 0), sum(v for k, v in lev["labels"].items() if k in refusing)
    null_refusals = sum(v for k, v in null["labels"].items() if k in refusing)
    assert (flags, refusals) == (lev["flags"], lev["refusals"]) == (0, 0)
    assert (null["flags"], null_refusals) == (0, 0)
    assert flags / lev["n"] <= null["flags"] / null["n"] and refusals / lev["n"] <= null_refusals / null["n"]
    from sraging.calibrators import profile_engine as PE
    assert PE.LEVERAGE_CAVEAT is None
    test_the_j_configuration_runs_the_engine_check_and_v033_keeps_check_v033()

# ---- slow: real fits on the tiny cohorts -----------------------------------------------------------------------------

CPU = {}


@pytest.fixture(scope="module")
def planted_fit():
    import time
    from sraging.calibrators import profile_engine as PE
    c = planted()
    c0 = time.process_time()
    r = PE.fit(c)
    CPU["planted J fit with its check"] = round(time.process_time() - c0, 1)
    CPU["planted fit alone"] = round(r.timing["cpu_s"], 1)
    CPU["planted check"] = round(r.diagnostics["leverage"]["cost"]["cpu_s"], 1)
    yield c, r
    print("\n[T028 CPU s]", CPU)


@pytest.fixture(scope="module")
def clean_mle():
    import time
    from sraging.inference import walker as W
    from sraging.inference.coords import ParameterMap
    c = clean()
    c0 = time.process_time()
    m = W.mle_stage(ParameterMap.identity(c), J())
    CPU["clean MLE stage"] = round(time.process_time() - c0, 1)
    return c, m


@pytest.mark.slow
def test_the_planted_age0_death_is_flagged_by_profile_engines_own_check(planted_fit):
    c, r = planted_fit
    lev = r.diagnostics["leverage"]
    assert r.status == "ok" and lev["label"] == "flag", (lev["label"], lev.get("reason"))
    assert lev["dropped"] == {"row": 1, "age": 0.0, "event": 1}
    assert lev["R"]["all4"] > 1.5 and lev["delta_total"] > 1.92
    assert lev["provenance"]["calibrator"] == "profile_engine" and lev["provenance"]["configuration"] == "J"
    assert lev["version"] == "1.0.0" and lev["z_source"] == "estimate.theta_z"
    assert lev["grid"]["policy"] == "jax2-1.0.1"
    assert lev["cost"]["cpu_s"] > 0 and lev["cost"]["share_of_fit"] == lev["cost"]["cpu_s"] / r.timing["cpu_s"]
    msgs = [w.message for w in r.warnings if w.code == "LEVERAGE"]
    assert len(msgs) == 1 and "without row 1 (age 0, death)" in msgs[0] and "R-9" not in msgs[0]


@pytest.mark.slow
def test_the_refit_is_profile_engines_mle_stage_on_the_cohort_without_the_row(planted_fit, clean_mle):
    """PLANTED without row 1 is CLEAN: the check's MLE-stage refit is walker.mle_stage on CLEAN, byte for byte."""
    _c, r = planted_fit
    _cc, m = clean_mle
    ref = r.diagnostics["leverage"]["refits"]["mle_stage"]
    assert m["status"] == ref["status"] == "ok"
    assert canon(ref["theta"]) == canon(m["theta"]) and canon(ref["z"]) == canon(m["z"])


@pytest.mark.slow
def test_the_same_cohort_without_it_is_not_flagged(clean_mle):
    import time
    from sraging.inference.leverage import check_engine
    from sraging.params import SRParams
    from sraging.warnings import leverage_warnings
    c, m = clean_mle
    c0 = time.process_time()
    lev = check_engine(c, SRParams(**m["theta"]), {}, config=J(), version="1.0.0")
    CPU["clean check"] = round(time.process_time() - c0, 1)
    assert lev["label"] in ("no_flag", "flat_valley_slide"), (lev["label"], lev.get("reason"))
    assert leverage_warnings(lev) == ()
    assert lev["g0"]["status"] == "ok" and lev["at_theta_hat"]["free_gradient_per_individual"] < 5e-5


@pytest.mark.slow
def test_a_non_stationary_theta_hat_is_not_assessed_on_js_objective(clean_mle):
    """CLEAN's theta-hat moved off its maximum (epsilon x e^0.01), the warm start planted not to move (the optimiser
    stuck where it began, as on v033's ITP fit): `not_assessed`, with the reason, and LEVERAGE fires."""
    import time
    import sraging.inference.leverage as LE
    from sraging.leverage_rule import G_CRIT_PER_IND
    from sraging.params import SRParams
    from sraging.warnings import leverage_warnings
    c, m = clean_mle
    th = dict(m["theta"], epsilon=m["theta"]["epsilon"] * math.exp(0.01))

    def stuck(cohort, drop_row, z0, config):
        z = {p: float(x) for p, x in zip(SR, z0)}
        return {"status": "ok", "reason": None, "theta": {p: math.exp(v) for p, v in z.items()}, "z": z,
                "loglik_stage": None, "cpu_s": 0.0}
    c0 = time.process_time()
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(LE, "refit_warm", stuck)
        lev = LE.check_engine(c, SRParams(**th), {}, config=J(), version="1.0.0")
    CPU["non-stationary check"] = round(time.process_time() - c0, 1)
    assert lev["at_theta_hat"]["free_gradient_per_individual"] > G_CRIT_PER_IND
    assert lev["g0"]["g0"] == 0.0
    assert lev["label"] == "not_assessed", (lev["label"], lev.get("reason"), lev.get("R"), lev.get("delta_total"))
    assert "could not move from theta-hat" in lev["reason"]
    assert [w.code for w in leverage_warnings(lev)] == ["LEVERAGE"]


@pytest.mark.slow
def test_the_kappa_ends_of_a_j_fit_come_from_its_walk(planted_fit):
    """The ends are the outermost final kappa nodes within 1.92 nats of the walk's best, labelled "walk nodes"; theta
    at each end is that node's full z; an end is box-limited exactly when it sits at the kappa box edge."""
    from sraging.calibrators import profile_engine as PE
    from sraging.calibrators import profile_v033 as PV
    _c, r = planted_fit
    d = r.diagnostics
    ke = d["kappa_ends"]
    assert ke["definition"] == PV.KAPPA_END_DEFINITION and ke["definition"].startswith("walk nodes")
    nodes = [(v, ll, z) for v, ll, z in d["profiles"]["kappa"]["nodes"] if z is not None and math.isfinite(ll)]
    best = max(ll for _v, ll, _z in nodes)
    inside = sorted((n for n in nodes if n[1] >= best - PV.KAPPA_END_NATS), key=lambda n: n[0])
    for end, node in (("lo", inside[0]), ("hi", inside[-1])):
        v, _ll, z = node
        assert ke[f"kappa_{end}"] == v
        assert ke[f"theta_{end}"][:3] == [math.exp(x) for x in z[:3]] and ke[f"theta_{end}"][3] == v
        edge = PE.BOX["kappa"][0 if end == "lo" else 1]
        assert ke[f"box_limited_{end}"] is (abs(v - edge) <= 1e-9 * edge)
    CPU["kappa ends"] = {k: ke[k] for k in ("kappa_lo", "kappa_hi", "box_limited_lo", "box_limited_hi")} | {
        "walk": {s: d["grid"]["kappa"][s] for s in ("down", "up")}}


@pytest.mark.slow
@pytest.mark.parametrize("kind", ["delta", "exact"])
def test_mle_stage_in_the_v033_configuration_is_v033_mles(kind):
    """`walker.mle_stage(identity, v033_configuration())` equals `v033_mle.mle_stage` (v0.3.3's MLE stage, replayed and
    bit-verified in spec 003g): theta and loglik by hex, the solver grid, L and the dt ceiling."""
    from sraging import v033_mle
    from sraging.inference import walker as W
    from sraging.inference.coords import ParameterMap
    if kind == "delta":
        c = _base()
    else:
        rng = np.random.default_rng(20261117)
        c = Cohort.from_arrays(rng.gamma(30.0, 2.0, 300), np.ones(300, int), continuous=True, name="gamma30-exact")
    w = W.mle_stage(ParameterMap.identity(c), W.v033_configuration())
    v = v033_mle.mle_stage(c.ages, c.events, c.delta)
    assert w["status"] == v["status"] == "ok" and w["loglik_program"] == "scipy"
    assert [float(w["theta"][p]).hex() for p in SR] == [float(x).hex() for x in v["theta"]]
    assert float(w["loglik"]).hex() == float(v["loglik"]).hex()
    assert canon(w["solver"]) == canon(v["solver"]) and w["L"] == v["L"] and canon(w["dt_ceiling"]) == canon(
        v["dt_ceiling"])
