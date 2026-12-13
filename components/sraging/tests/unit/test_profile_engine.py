"""Spec 006b T012 (FR-006; data-model "The FitResult"), part 1: profile_engine's v033 configuration builds its FitResult
exactly as `profile_v033.fit` does, so G1 compares like with like.

On the two tiny cohorts of tests/unit/test_walker_006b.py (delta = 1, n = 300; exact-time gamma(30, 2), n = 300),
`profile_engine.fit_v033(c).identity_view()` equals `profile_v033.fit(c).identity_view()` (status, the four reference
claims, the reference's diagnostics without timings), compared exactly (floats by hex, NaN-aware); so do theta-hat, the
loglik, the labels, the checks, the warnings, the floor report and the kappa ends, which `identity_view()` leaves out.
The fits are `slow` (opt-in; ~100-130 s CPU each, see the walker test's docstring).

By default (cheap): the module is registered (since G3, T043) and is not the default; the v033 configuration is the
walker's; entry ages, a window and a per-row delta are refused; an exception inside the walker becomes status
`error:<Type>` as profile_v033's wrapper makes it (compared to that wrapper on the same planted error).

Also `slow` (~90 s: each side compiles the objective, the floor report's refined grids and the leverage terms): with
every MLE start failing, both calibrators return status "ok", the seed as theta-hat, four "none" claims and
`all_starts_failed`, with equal identity views. The walker-level case (test_walker_006b.py) runs by default.
"""
import math
import os

import numpy as np
import pytest

from sraging import Cohort
from sraging.compat.v033 import estimator as V
from sraging.errors import UnsupportedOptionError
from sraging.result import canon

pytestmark = pytest.mark.engine

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CSV = os.path.join(REPO, "tests", "unit", "data", "small_cohort.csv")
KINDS = ("delta", "exact")


def cohort(kind) -> Cohort:
    """The walker test's two tiny cohorts."""
    if kind == "delta":
        return Cohort.from_csv(CSV, delta=1.0, name="small_cohort-delta1")
    rng = np.random.default_rng(20261117)
    t = rng.gamma(30.0, 2.0, 300)
    return Cohort.from_arrays(t, np.ones(300, int), continuous=True, name="gamma30-exact")


def both(c, patch=None):
    """(profile_engine.fit_v033(c), profile_v033.fit(c)), each under `patch(monkeypatch)` when given."""
    from sraging.calibrators import profile_engine as PE
    from sraging.calibrators import profile_v033 as PV
    with pytest.MonkeyPatch.context() as m:
        if patch is not None:
            patch(m)
        return PE.fit_v033(c), PV.fit(c)


def same_outside_identity(a, b):
    """What identity_view leaves out but the v033 configuration also reproduces (timings and provenance aside)."""
    assert (a.theta_hat is None) == (b.theta_hat is None)
    if a.theta_hat is not None:
        assert canon(a.theta_hat.as_dict()) == canon(b.theta_hat.as_dict())
    assert canon(a.loglik) == canon(b.loglik)
    assert a.theta_labels == b.theta_labels
    assert [c.to_dict() for c in a.claims] == [c.to_dict() for c in b.claims]
    assert a.checks == b.checks
    assert [(w.code, w.message) for w in a.warnings] == [(w.code, w.message) for w in b.warnings]
    for k in ("floor_report", "kappa_ends"):
        x, y = a.diagnostics.get(k), b.diagnostics.get(k)
        if k == "floor_report" and x is not None and y is not None:
            x, y = ({q: v for q, v in d.items() if q != "cost_s"} for d in (x, y))    # its timing (floors.py:141)
        assert canon(x) == canon(y), k


# ---- cheap ------------------------------------------------------------------------------------------------------------

def test_the_module_is_registered_after_g3_and_names_itself():
    """T043 (Dl): registered once G3 passed (it was not before; this test said so until then), non-default."""
    from sraging import registry
    from sraging.calibrators import profile_engine as PE
    from sraging.inference import walker as W
    assert (PE.NAME, PE.VERSION) == ("profile_engine", "1.0.0")
    assert [n for n in registry.names() if n.startswith("profile_engine")] == ["profile_engine@1.0.0"]
    assert "sraging.calibrators.profile_engine" in registry.CALIBRATOR_MODULES
    assert registry.get("profile_engine") is PE.SPEC and registry.DEFAULT != PE.NAME
    assert PE.v033_configuration() == W.v033_configuration()
    assert PE.SETTINGS_V033["configuration"] == W.v033_configuration().summary()


@pytest.mark.parametrize("kw", [dict(window=(5.0, float("inf"))), dict(entry=np.zeros(300))],
                         ids=["window", "entry"])
def test_features_are_refused(kw):
    from sraging.calibrators import profile_engine as PE
    c = Cohort.from_csv(CSV, delta=1.0, **kw)
    with pytest.raises(UnsupportedOptionError):
        PE.fit_v033(c)


def test_a_per_row_delta_is_refused():
    from sraging.calibrators import profile_engine as PE
    base = Cohort.from_csv(CSV, delta=1.0)
    c = Cohort.from_arrays(base.ages, base.events, delta=np.ones(base.n))
    with pytest.raises(UnsupportedOptionError, match="per-row delta"):
        PE.fit_v033(c)


def test_an_exception_is_a_status_as_profile_v033s_wrapper_makes_it():
    from sraging.compat.v033 import estimator
    from sraging.inference import walker as W

    def boom(*a, **k):
        raise ZeroDivisionError("planted inside the estimator")

    def patch(m):
        m.setattr(W, "fit", boom)
        m.setattr(estimator, "fit", boom)
    a, b = both(cohort("exact"), patch)
    assert a.status == b.status == "error:ZeroDivisionError"
    assert a.identity_view() == b.identity_view()
    assert a.provenance["calibrator"] == {"name": "profile_engine", "version": "1.0.0", "configuration": "v033"}


@pytest.mark.slow
def test_all_starts_failed_is_profile_v033s_result():
    """Every MLE start fails (both modules' `_lbfgs` raise; V's also for profile_v033's leverage refits, in both runs):
    status "ok", the seed as theta-hat, four "none" claims, `all_starts_failed`; equal identity views."""
    from sraging.inference import walker as W

    def fail(*a, **k):
        raise RuntimeError("planted: the MLE start fails")

    def patch(m):
        m.setattr(W, "_lbfgs", fail)
        m.setattr(V, "_lbfgs", fail)
    a, b = both(cohort("exact"), patch)
    assert a.status == b.status == "ok" and a.all_starts_failed and b.all_starts_failed
    assert [c.shape for c in a.claims] == ["none"] * 4
    assert canon(a.identity_view()) == canon(b.identity_view())
    assert math.isnan(a.loglik)
    assert "kappa_ends" not in a.diagnostics and "kappa_ends" not in b.diagnostics
    same_outside_identity(a, b)


# ---- the tiny fits (slow) ----------------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def fits():
    import time
    out, cpu = {}, {}
    for kind in KINDS:
        c0 = time.process_time()
        out[kind] = both(cohort(kind))
        cpu[kind] = {"both, with leverage": round(time.process_time() - c0, 1),
                     "fit_cpu": [round(r.timing["cpu_s"], 1) for r in out[kind]]}
    yield out
    print("\n[T012 tiny fits, CPU s: profile_engine, profile_v033]", cpu)


@pytest.mark.slow
@pytest.mark.parametrize("kind", KINDS)
def test_identity_view_equals_profile_v033s(fits, kind):
    a, b = fits[kind]
    assert a.status == b.status == "ok"
    assert canon(a.identity_view()) == canon(b.identity_view())
    assert a.identity_view()["diagnostics"].keys() == b.identity_view()["diagnostics"].keys()


@pytest.mark.slow
@pytest.mark.parametrize("kind", KINDS)
def test_the_rest_equals_too_and_provenance_names_the_configuration(fits, kind):
    a, b = fits[kind]
    same_outside_identity(a, b)
    assert "kappa_ends" in a.diagnostics
    assert a.calibrator == {"name": "profile_engine", "version": "1.0.0", "configuration": "v033"}
    assert a.provenance["configuration"]["name"] == "v033" and not any(a.provenance["configuration"]["stages"].values())
    assert a.provenance["numerics"] == b.provenance["numerics"] == "v033"
    g = {k: v for k, v in a.provenance["grid"].items() if k not in ("policy", "policy_version")}
    assert canon(g) == canon(b.provenance["grid"])
    assert (a.provenance["grid"]["policy"], a.provenance["grid"]["policy_version"]) == ("v033", 1)


# ======================================================================================================================
# Part 2 -- spec 006b T021 (FR-003, FR-009-FR-011; research R5, R6; data-model "Configuration", "The FitResult"): the J
# configuration's FitResult, `profile_engine.fit(cohort)`, called directly (registered since G3 passed, T043).
#
# By default (cheap): the configuration; the refusals by name, before anything is built; an exception's status. `slow`:
# one J fit of the delta cohort (numerics v1, J's grid, every stage on; one tiny fit, shared by the assertions) and the
# all-starts-failed case (compile, seed and the floor report).
# ======================================================================================================================

SR = ("eta", "beta", "epsilon", "kappa")


def test_the_j_configuration():
    from sraging.calibrators import profile_engine as PE
    from sraging.engine.grid import GridPolicy
    from sraging.inference import stages as ST
    from sraging.inference import walker as W
    cfg = PE.J_CONFIGURATION
    assert cfg.name == "J" and cfg.numerics == "v1" and cfg.grid == GridPolicy("jax2-1.0.1")
    assert dict(cfg.stages) == {s: True for s in W.STAGES}
    assert cfg.exceptions == "raise" and cfg.ll_source == "memo" and cfg.order is None
    assert PE.SETTINGS["configuration"] == cfg.summary() and PE.SETTINGS["stage_constants"] == ST.CONSTANTS
    assert PE.SPEC.fit is PE.fit and PE._spec() is PE.SPEC and PE.SPEC.settings == PE.SETTINGS
    test_the_module_is_registered_after_g3_and_names_itself()             # T043: registered, non-default
    assert "without a refit" not in PE.NO_COMBINATIONS                    # T044: the archive lives inside a fit only
    assert "a FitResult does not carry the archive" in PE.NO_COMBINATIONS
    from sraging.compat.v033 import claims as V033_CLAIMS
    assert PE._claims is V033_CLAIMS                                        # fit_v033's mapping, not shadowed


def _no_build(m):
    """Anything built or fitted before a refusal fails the test."""
    from sraging.inference import walker as W

    def boom(*a, **k):
        raise AssertionError("built before the refusal")
    m.setattr(W, "fit", boom)
    m.setattr(W, "CohortObjective", boom)


@pytest.mark.parametrize("make, kw, option, names", [
    (lambda: Cohort.from_csv(CSV, delta=1.0, window=(5.0, float("inf"))), {}, "window",
     ("profile_jax2_w", "profile_jax2_h")),
    (lambda: Cohort.from_csv(CSV, delta=1.0), dict(hazard=True), "hazard", ("profile_jax2_h",)),
    (lambda: Cohort.from_csv(CSV, delta=1.0), dict(free=SR + ("h_ext",)), "hazard", ("profile_jax2_h",)),
    (lambda: Cohort.from_csv(CSV, delta=1.0), dict(heterogeneity=object()), "heterogeneity", ("007b",)),
    (lambda: Cohort.from_csv(CSV, delta=1.0), dict(free=SR + ("het_v",)), "heterogeneity", ("007b",)),
    (lambda: Cohort.from_csv(CSV, delta=1.0, entry=np.zeros(300)), {}, "entry ages", ("entry ages",)),
    (lambda: Cohort.from_arrays(Cohort.from_csv(CSV, delta=1.0).ages, Cohort.from_csv(CSV, delta=1.0).events,
                                delta=np.ones(300)), {}, "per-row delta", ("per-row delta",)),
    (lambda: Cohort.from_csv(CSV, delta=1.0), dict(free=SR + ("xc",)), "xc", ("degenerate",)),
    (lambda: Cohort.from_csv(CSV, delta=1.0), dict(free=("eta", "epsilon")), "free", ("T026",)),
], ids=["window", "hazard", "hazard-free", "heterogeneity", "het_v-free", "entry", "per-row-delta", "degenerate",
        "other-free-set"])
def test_the_j_configuration_refuses_by_name(make, kw, option, names):
    from sraging.calibrators import profile_engine as PE
    c = make()
    with pytest.MonkeyPatch.context() as m:
        _no_build(m)
        with pytest.raises(UnsupportedOptionError) as ei:
            PE.fit(c, **kw)
    assert ei.value.option == option
    for n in names:
        assert n in str(ei.value), (n, str(ei.value))


def test_an_exception_in_the_j_configuration_is_a_status():
    from sraging.calibrators import profile_engine as PE
    from sraging.inference import walker as W

    def boom(*a, **k):
        raise ZeroDivisionError("planted inside the estimator")
    with pytest.MonkeyPatch.context() as m:
        m.setattr(W, "fit", boom)
        r = PE.fit(cohort("delta"))
    assert r.status == "error:ZeroDivisionError" and r.theta_hat is None and len(r.claims) == 0
    assert "planted" in r.diagnostics["exception"]
    assert r.provenance["calibrator"] == {"name": "profile_engine", "version": "1.0.0", "configuration": "J"}
    assert r.provenance["numerics"] == "v1" and r.provenance["configuration"]["grid"]["policy"] == "jax2-1.0.1"


@pytest.mark.slow
def test_all_starts_failed_in_the_j_configuration():
    """Every MLE start ends non-finite (J re-raises an exception, so a raising start is `error:<Type>` there): status
    "ok", the seed as theta-hat, `all_starts_failed`, four "none" claims; the stages, the leverage check and the kappa
    ends do not run, each naming the reason (research R5)."""
    from sraging.calibrators import profile_engine as PE
    from sraging.compat.v033.fp_curvefit import fp_curvefit_seed
    from sraging.inference import walker as W

    def infinite(obj, fun_grad, fun_val, z0, bounds, opts, nm_opts, z_alt=None, no_nm=False):
        return float("inf"), np.asarray(z0, float), True
    c = cohort("delta")
    with pytest.MonkeyPatch.context() as m:
        m.setattr(W, "_lbfgs", infinite)
        r = PE.fit(c)
    s = fp_curvefit_seed(np.asarray(c.ages, float), np.asarray(c.events, int), xc=1.0)
    assert r.status == "ok" and r.all_starts_failed and not r.clean
    assert canon(r.theta_hat.as_dict()["eta"]) == canon(s["eta"]) and canon(r.theta_hat.kappa) == canon(s["k"])
    assert [c_.shape for c_ in r.claims] == ["none"] * 4 and [c_.parameter for c_ in r.claims] == list(SR)
    assert math.isnan(r.loglik)
    d = r.diagnostics
    assert "kappa_ends" not in d
    for k in ("stages", "leverage", "kappa_ends"):
        assert "all starts failed" in d["not_run"][k]
    for k in ("refit", "inner_polish", "bracket_bisect", "widening"):
        assert d[k]["status"] == "not run" and d[k]["reason"] == "all starts failed"
    assert d["leverage"]["status"] == "not run" and d["leverage"]["label"] == "not_run"
    assert any(w.code == "LEVERAGE" for w in r.warnings)


# ---- the J fit (slow) ------------------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def j_fit():
    import time
    from sraging.calibrators import profile_engine as PE
    c = cohort("delta")
    c0 = time.process_time()
    r = PE.fit(c)
    print(f"\n[T021 J fit, CPU s: {time.process_time() - c0:.1f} (fit {r.timing['cpu_s']:.1f}); what fired: "
          f"{r.mechanisms}; gap before re-centring {r.diagnostics['estimate']['recentring'].get('gap_before')}; "
          f"shapes {[x.shape for x in r.claims]}; labels {[(x.label_info or {}).get('kind') for x in r.claims]}]")
    return c, r


@pytest.mark.slow
def test_j_theta_hat_and_loglik_at_its_exact_z(j_fit):
    """theta-hat is exp of the reported exact z; `loglik` is the value program's at that z (an independent compile of
    the same program gives the same bytes), not scipy's `fun`."""
    from sraging.engine.evaluator import Evaluator
    from sraging.engine.grid import GridPolicy
    from sraging.inference import objective as O
    c, r = j_fit
    assert r.status == "ok" and not r.all_starts_failed
    est = r.diagnostics["estimate"]
    z = np.array(est["theta_z"], float)
    assert [canon(getattr(r.theta_hat, p)) for p in SR] == [canon(x) for x in np.exp(z)]
    assert est["loglik_program"] == "f" and canon(est["loglik"]) == canon(r.loglik)
    f, _vg = Evaluator(c, free=O.SR_NAMES, numerics="v1", grid=GridPolicy("jax2-1.0.1"), scheme=O.SCHEME).objective()
    assert float(f(z)).hex() == float(r.loglik).hex()
    rc = est["recentring"]
    assert rc["enabled"] is True and isinstance(rc["moved"], bool) and rc["gap_after"] <= 0.01
    if rc["moved"]:
        assert est["theta_z"] == rc["z_after"]
    assert est["best_point"]["loglik"] == r.diagnostics["self_consistency"]["ll_best"]
    assert est["gap_nats"] == r.gap_nats == r.diagnostics["self_consistency"]["gap_nats"] and 0.0 <= r.gap_nats <= 0.01
    assert est["class"] == "none"


@pytest.mark.slow
def test_j_claims_and_labels(j_fit):
    """Four per-parameter claims (no combination claims), each point theta-hat's (clipped to the box), labels from
    labels.labels plus box-limited, saturated and widened where they apply (claims/shapes.py)."""
    from sraging.calibrators import profile_engine as PE
    c, r = j_fit
    assert [x.parameter for x in r.claims] == list(SR) and r.combinations["on"] is False
    w = {rec["parameter"]: rec for rec in r.diagnostics["widening"]["widening"]}
    for x in r.claims:
        assert x.label and x.level == 0.95
        if x.shape != "none":
            lo, hi = PE.BOX[x.parameter]
            assert x.point == min(max(getattr(r.theta_hat, x.parameter), lo), hi)
        if w[x.parameter]["changed"]:
            assert x.widening is not None and x.widening["claims_profile"]["shape"] == w[x.parameter]["shape_before"]
        else:
            assert x.widening is None
        if x.label_info is not None:
            assert x.label_info["kind"] in ("box_limited", "saturated", "widened")
        if (x.widening or {}).get("upper_moved_dex"):
            assert "edge not found" in x.label
    assert r.theta_labels.keys() >= set(SR)


@pytest.mark.slow
def test_j_diagnostics_archive_and_provenance(j_fit):
    from sraging.calibrators import profile_v033 as PV
    from sraging.inference import walker as W
    from sraging.result import CHECK_CODES
    c, r = j_fit
    d = r.diagnostics
    assert d["switches"] == {s: True for s in W.STAGES}
    assert set(d["estimate"]) >= {"theta_z", "theta_hat", "loglik", "best_point", "gap_nats", "class", "recentring"}
    assert list(d["profiles"]) == list(SR)
    for p in SR:
        nodes = d["profiles"][p]["nodes"]
        assert nodes and all(z is None or len(z) == 4 for _, _, z in nodes)
        assert set(d["grid"][p]) >= {"recentred", "down", "up", "n_nodes"}
    assert d["kappa_ends"]["definition"] == PV.KAPPA_END_DEFINITION
    kn = {v for v, _, _ in d["profiles"]["kappa"]["nodes"]}
    assert d["kappa_ends"]["kappa_lo"] in kn and d["kappa_ends"]["kappa_hi"] in kn
    assert set(d["refit"]) >= {"fired", "n_refit", "stop", "rounds"} and d["refit"]["enabled"] is True
    assert d["refit"]["stop"] in ("no_signature", "converged", "cap", "no_gain")
    assert d["inner_polish"]["enabled"] and d["inner_polish"]["n_solves"] > 0
    assert set(d["bracket_bisect"]) >= {"n_nodes", "n_solves", "params"}
    assert [x["parameter"] for x in d["widening"]["widening"]] == list(SR)
    lev = d["leverage"]                                                        # the engine's own check (T029)
    assert lev["provenance"]["calibrator"] == "profile_engine" and lev["provenance"]["configuration"] == "J"
    assert lev["label"] in ("flag", "no_flag", "flat_valley_slide", "failed", "not_assessed", "not_assessable",
                            "not_run") and lev["cost"]["cpu_s"] > 0
    sc = d["self_consistency"]
    assert r.archive_points == sc["n_points"] > 1000 and sc["ll_hat"] == r.loglik
    for p in SR:
        assert "z_qmin" in sc["extents"][p]
    assert {x.code for x in r.checks} == set(CHECK_CODES)
    ran = {x.code: x.ran for x in r.checks}
    assert ran["FLOORED_DEATHS"] and ran["BOX_EDGE"] and "floor_report" in d
    from sraging.warnings import leverage_warnings
    assert [x for x in r.warnings if x.code == "LEVERAGE"] == list(leverage_warnings(lev))   # exactly the check's
    pv = r.provenance
    assert pv["numerics"] == "v1"
    assert pv["calibrator"] == {"name": "profile_engine", "version": "1.0.0", "configuration": "J"}
    assert pv["configuration"]["stages"] == {s: True for s in W.STAGES}
    assert pv["configuration"]["grid"] == {"policy": "jax2-1.0.1", "version": 1}
    assert pv["grid"]["policy"] == "jax2-1.0.1" and pv["grid"]["N"] >= 900
    import json
    assert json.loads(r.to_json())["status"] == "ok"


def test_box_stopped_labels_the_outermost_kappa_end_whose_side_stopped_at_the_box():
    """T029 (option a): an end is box-limited when it is its side's outermost node and that side stopped at "box_edge"
    (v0.3.3's walk stops at 1.01 x lo, so the 1e-9 rule alone never fires on a real fit). Twins: an interior end, and
    a side that stopped for another reason, stay unlabelled."""
    from sraging.calibrators.profile_engine import box_stopped
    walk = {"fidx": [0, 1, 2], "pts": [[0.00101, -10.0, [0, 0, 0]], [0.5, -9.0, [0, 0, 0]], [297.0, -10.5, [0, 0, 0]]]}
    ends = {"kappa_lo": 0.00101, "kappa_hi": 297.0, "box_limited_lo": False, "box_limited_hi": False}
    got = box_stopped(ends, walk, {"down": "box_edge", "up": "box_edge"})
    assert got["box_limited_lo"] and got["box_limited_hi"]
    interior = {**ends, "kappa_hi": 0.5}
    assert not box_stopped(interior, walk, {"down": "box_edge", "up": "box_edge"})["box_limited_hi"]
    assert not box_stopped(ends, walk, {"down": "dev_stop", "up": "max_nodes"})["box_limited_lo"]
