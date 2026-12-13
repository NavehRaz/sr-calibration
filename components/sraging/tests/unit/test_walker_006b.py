"""Spec 006b T009 (research R2, R5; data-model "Configuration"): the walker in its v033 configuration is v0.3.3's
`estimator.fit` (compat/v033/estimator.py, "V"), byte for byte, on tiny cohorts.

`walker.fit(ParameterMap.identity(c), config=v033_configuration())` and the frozen `V.fit(fp_jax, ages, events, delta=,
levels=(0.95,), kappa_max=300.0)`, called as `profile_v033.fit` calls it, are run on two cohorts (one delta-recorded,
tests/unit/data/small_cohort.csv, delta = 1, n = 300; one exact-time, a seeded gamma(30, 2) sample, n = 300, whose
fit takes V's Nelder-Mead fallback and so the value path with its box check) and compared:
theta and loglik by their hex, the intervals (NaN-aware, by hex), the verdicts, `diagnostics["grid"]`, every
deterministic counter, the rest of V's diagnostics without its three timings, and the request trace, request for
request. The frozen side is traced by a subclass of V's `_Objective` that records (kind, z bytes) per request as
`CohortObjective(trace=True)` does, swapped in for the run (V is never edited). The walker's own `profiles` (the final
repaired nodes, full z) are checked against V's nodes, captured by wrapping V's `_repair` (as profile_v033's κ capture
does, for all four coordinates).

When every MLE start fails (a planted `_lbfgs`, in both modules: one raising, one returning +inf as a failed fallback
does), the v033 configuration returns V's result: the seed as theta, ci {}, loglik NaN and diagnostics
{"error": "all starts failed"}; under exceptions "raise" the planted error propagates (research R5, J's `_strict()`).

The configuration and the walker's refusals are fit-free.

Cost: a "tiny" fit is not seconds here. v0.3.3's grid is N = 900 cells by ~1,000-1,200 steps whatever n is, so each
gradient call is ~30 ms and these fits make 2,500-4,000 of them: ~100-130 s CPU per fit, four in this module. The fit
comparisons are therefore `slow` (opt-in, as every real fit in tests/unit is): `pytest -m slow tests/unit/test_walker_006b.py`.
The all-starts-failed cases (compile and seed only) and the fit-free tests run by default.
"""
import dataclasses
import math
import os
import time

import numpy as np
import pytest

from sraging import Cohort
from sraging.compat.v033 import estimator as V
from sraging.compat.v033 import fp_jax
from sraging.engine.grid import GridPolicy
from sraging.errors import UnsupportedOptionError
from sraging.inference.coords import ParameterMap
from sraging.result import canon

pytestmark = pytest.mark.engine

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CSV = os.path.join(REPO, "tests", "unit", "data", "small_cohort.csv")
SR = ("eta", "beta", "epsilon", "kappa")
KINDS = ("delta", "exact")
#: the counters V's `fit` reports (V:648-651), plus its two evaluation totals
COUNTERS = ("n_f", "n_g", "n_f_calls", "n_g_calls", "n_fallback", "n_fallback_improved", "n_alt_start", "n_restart",
            "n_restart_won", "n_restart_skipped", "n_restart_deferred", "n_restart_plateau", "n_polish",
            "n_polish_improved", "n_polish_moved", "n_polish_extend", "p1_rejections", "n_eval", "n_grad")
TIMINGS = ("compile_s", "seed_s", "mle_s")
#: CPU of each tiny fit, printed at the end (-s) for the dev line's record
CPU = {}


def cohort(kind) -> Cohort:
    if kind == "delta":
        return Cohort.from_csv(CSV, delta=1.0, name="small_cohort-delta1")
    rng = np.random.default_rng(20261117)
    t = rng.gamma(30.0, 2.0, 300)
    return Cohort.from_arrays(t, np.ones(300, int), continuous=True, name="gamma30-exact")


class _Traced(V._Objective):
    """V's `_Objective`, recording each request as CohortObjective(trace=True) does: (kind, z bytes), before the box
    check. Nothing else changes."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.trace = []

    def nll(self, z):
        self.trace.append(("f", np.asarray(z, float).tobytes()))
        return super().nll(z)

    def nll_grad(self, z):
        self.trace.append(("vg", np.asarray(z, float).tobytes()))
        return super().nll_grad(z)


def frozen_fit(c, monkeypatch, *, lbfgs=None):
    """V's `fit`, called as profile_v033 calls it, with the traced objective; returns (res, trace, nodes by
    coordinate: V's pts after `_repair`'s last call, [value, ll, nuisance z])."""
    made, nodes = [], {}
    orig_repair = V._repair

    def objective(*a, **k):
        o = _Traced(*a, **k)
        made.append(o)
        return o

    def repair(obj, theta, i, fidx, pts):
        out = orig_repair(obj, theta, i, fidx, pts)
        nodes[SR[i]] = {"fidx": list(fidx), "pts": [[float(v), float(ll), None if z is None else [float(x) for x in z]]
                                                    for v, ll, z in pts]}
        return out

    with monkeypatch.context() as m:
        m.setattr(V, "_Objective", objective)
        m.setattr(V, "_repair", repair)
        if lbfgs is not None:
            m.setattr(V, "_lbfgs", lbfgs)
        c0 = time.process_time()
        res = V.fit(fp_jax, list(c.ages), list(c.events), delta=c.delta, levels=(0.95,), kappa_max=300.0)
        cpu = time.process_time() - c0
    assert len(made) == 1
    return res, made[0].trace, nodes, cpu


def walker_fit(c, monkeypatch=None, *, lbfgs=None, config=None, trace=True):
    from sraging.inference import walker as W
    with pytest.MonkeyPatch.context() as m:
        if lbfgs is not None:
            m.setattr(W, "_lbfgs", lbfgs)
        c0 = time.process_time()
        res = W.fit(ParameterMap.identity(c), config=config or W.v033_configuration(), trace=trace)
        cpu = time.process_time() - c0
    return res, cpu


@pytest.fixture(scope="module")
def fits():
    """Both sides on both cohorts, once per module (each a tiny fit)."""
    out = {}
    with pytest.MonkeyPatch.context() as m:
        for kind in KINDS:
            c = cohort(kind)
            fr, ftrace, fnodes, fcpu = frozen_fit(c, m)
            wr, wcpu = walker_fit(c)
            CPU[kind] = {"frozen": round(fcpu, 1), "walker": round(wcpu, 1), "n": c.n}
            out[kind] = (fr, ftrace, fnodes, wr)
    yield out
    print("\n[T009 tiny fits, CPU s]", CPU)


def hexes(xs):
    return [float(x).hex() for x in xs]


# ---- the configuration (fit-free) ----------------------------------------------------------------------------------

def test_the_v033_configuration_is_v033s():
    from sraging.inference import walker as W
    cfg = W.v033_configuration()
    assert cfg.name == "v033" and cfg.numerics == "v033" and cfg.grid == GridPolicy("v033")
    assert dict(cfg.stages) == {s: False for s in ("refit", "inner_polish", "bisect", "widen", "recentre")}
    assert cfg.exceptions == "swallow" and cfg.ll_source == "scipy"
    assert cfg.order == SR == tuple(V.PARAMS)
    assert W.v033_configuration() == cfg                                          # a value, rebuilt identically


def test_v033s_constants_are_verbatim():
    """V's walk, optimiser and polish constants, copied as they are (the polish's chi2.ppf threshold included)."""
    from sraging.inference import walker as W
    for k in ("_DEV_STOP", "_DEV_MAX_STEP", "_STEP0_DEX", "_STEP_MIN_DEX", "_STEP_MAX_DEX", "_REPAIR_MIN_NATS",
              "_LBFGS_MLE", "_LBFGS_NODE", "_RESTART_GAIN_TOL", "_RESTART_BACKOFF_N", "_POLISH_GAIN_TOL",
              "_POLISH_MAX_MOVES", "_MAX_REJECTIONS"):
        assert getattr(W, k) == getattr(V, k), k
    assert W._NM_MLE == dict(maxiter=1200, xatol=1e-5, fatol=1e-4)                # V:587
    from scipy.stats import chi2
    thr = W._edge_threshold((0.95,))
    assert thr.hex() == float(chi2.ppf(0.95, 1)).hex() and thr != 3.8415          # V:598, not profile_ci's (D14)


@pytest.mark.parametrize("bad, option", [
    (dict(numerics="v2"), "numerics"), (dict(exceptions="ignore"), "exceptions"), (dict(ll_source="fun"), "ll_source"),
    (dict(grid="v033"), "grid"), (dict(stages={"refit": False}), "stages"),
    (dict(stages={"refit": 0, "inner_polish": False, "bisect": False, "widen": False, "recentre": False}), "stages"),
    (dict(stages={"refit": False, "inner_polish": False, "bisect": False, "widen": False, "recentre": False,
                  "shadow": False}), "stages"),
    (dict(order=("eta", "beta")), "order")])
def test_a_configuration_refuses_what_it_does_not_know(bad, option):
    from sraging.inference import walker as W
    with pytest.raises(UnsupportedOptionError) as ei:
        dataclasses.replace(W.v033_configuration(), **bad)
    assert ei.value.option == option


def test_the_walker_refuses_before_compiling(monkeypatch):
    """An unknown stage name and an unknown ll_source are refused, naming the bad value (the stages themselves are
    T022's, tests/unit/test_stages_006b.py). A positional map, a kappa_max that is not the map's kappa box, and (v033)
    a map out of V's order are refused. Nothing is built first."""
    from sraging.inference import walker as W
    from sraging.inference import objective as O

    def boom(*a, **k):
        raise AssertionError("an objective was built before the refusal")
    monkeypatch.setattr(W, "CohortObjective", boom)
    monkeypatch.setattr(O, "CohortObjective", boom)
    c = cohort("delta")
    pm, cfg = ParameterMap.identity(c), W.v033_configuration()
    with pytest.raises(UnsupportedOptionError, match="shadow"):
        W.fit(pm, dataclasses.replace(cfg, stages={**cfg.stages, "shadow": True}))
    with pytest.raises(UnsupportedOptionError, match="'fun'"):
        W.fit(pm, dataclasses.replace(cfg, ll_source="fun"))
    with pytest.raises(UnsupportedOptionError, match="kappa"):
        W.fit(pm, cfg, kappa_max=100.0)
    with pytest.raises(UnsupportedOptionError):
        W.fit([0.0, 0.0, 0.0, 0.0], cfg)
    with pytest.raises(UnsupportedOptionError):
        W.fit(pm, {"numerics": "v033"})
    twin = object.__new__(ParameterMap)                       # V's coordinates out of V's order (bypassing the map's
    for k, v in vars(pm).items():                             # own validation, which T026 replaces)
        object.__setattr__(twin, k, v)
    object.__setattr__(twin, "coords", (pm.coords[1], pm.coords[0], pm.coords[2], pm.coords[3]))
    with pytest.raises(UnsupportedOptionError, match="order"):
        W.fit(twin, cfg)
    windowed = Cohort.from_csv(CSV, delta=1.0, window=(5.0, float("inf")))
    with pytest.raises(UnsupportedOptionError):
        W.fit(ParameterMap.identity(windowed), cfg)


def test_first_diverging_request():
    from sraging.inference.walker import first_diverging_request
    a = [("f", b"1"), ("vg", b"2"), ("f", b"3")]
    assert first_diverging_request(a, list(a)) is None
    assert first_diverging_request(a, [("f", b"1"), ("vg", b"x"), ("f", b"3")]) == 1
    assert first_diverging_request(a, a[:2]) == 2


# ---- the fits: byte equality with V ----------------------------------------------------------------------------------

@pytest.mark.slow
@pytest.mark.parametrize("kind", KINDS)
def test_theta_loglik_ci_verdicts_grid_equal_vs(fits, kind):
    fr, _, _, wr = fits[kind]
    assert hexes(wr["theta"]) == hexes(fr["theta"])
    assert float(wr["loglik"]).hex() == float(fr["loglik"]).hex()
    assert canon(wr["ci"]) == canon(fr["ci"]) and list(wr["ci"]) == list(fr["ci"])
    assert wr["diagnostics"]["verdicts"] == fr["diagnostics"]["verdicts"]
    assert canon(wr["diagnostics"]["grid"]) == canon(fr["diagnostics"]["grid"])
    assert canon(wr["dt_ceiling"]) == canon(fr["dt_ceiling"])


@pytest.mark.slow
@pytest.mark.parametrize("kind", KINDS)
def test_every_counter_and_the_rest_of_vs_diagnostics_equal(fits, kind):
    fr, _, _, wr = fits[kind]
    fd, wd = fr["diagnostics"], wr["diagnostics"]
    assert {k: wd[k] for k in COUNTERS} == {k: fd[k] for k in COUNTERS}
    assert list(wd) == list(fd)                                         # V's keys, in V's order
    assert canon({k: v for k, v in wd.items() if k not in TIMINGS}) == \
        canon({k: v for k, v in fd.items() if k not in TIMINGS})      # profiles' rows, solver, n_profile, polish
    assert canon(wd["solver"]) == canon(fd["solver"]) and wd["polish"] is True


@pytest.mark.parametrize("kind", KINDS)
def test_the_grid_is_vs_solver_grid(kind):
    """obj.L and the grid's kwargs are V's `solver_grid` (the objective reads L from the policy's grid)."""
    c = cohort(kind)
    L, kw, ceiling = V.solver_grid(np.asarray(list(c.ages), float), np.asarray(list(c.events), int),
                                   c.delta if c.delta else None)
    g = GridPolicy("v033").grid(c, "bdf2")
    assert float(g.L).hex() == float(L).hex()
    assert (g.N, float(g.dt).hex(), float(g.tau_max).hex(), g.Gtol, g.scheme) == \
        (kw["N"], float(kw["dt"]).hex(), float(kw["tau_max"]).hex(), kw["Gtol"], kw["scheme"])
    assert canon(g.dt_ceiling) == canon(ceiling)


@pytest.mark.slow
@pytest.mark.parametrize("kind", KINDS)
def test_the_traces_match_request_for_request(fits, kind):
    from sraging.inference.walker import first_diverging_request
    _, ftrace, _, wr = fits[kind]
    assert len(wr["trace"]) == len(ftrace) > 0
    assert first_diverging_request(wr["trace"], ftrace) is None


@pytest.mark.slow
@pytest.mark.parametrize("kind", KINDS)
def test_the_profiles_are_vs_final_nodes_with_full_z(fits, kind):
    """`profiles[p]`: the final repaired nodes, full z in coordinate order; their nuisance part is V's pts, exactly."""
    fr, _, fnodes, wr = fits[kind]
    prof = wr["profiles"]
    assert list(prof) == list(SR)
    for i, p in enumerate(SR):
        pr = prof[p]
        assert tuple(pr["coords"]) == SR and pr["walked"] == p
        nuis = [SR.index(q) for q in pr["nuisance"]]
        assert nuis == fnodes[p]["fidx"] == [k for k in range(4) if k != i]
        got = [[v, ll, None if z is None else [z[k] for k in nuis]] for v, ll, z in pr["nodes"]]
        assert canon(got) == canon(fnodes[p]["pts"])
        assert canon([[v, ll] for v, ll, _ in pr["nodes"]]) == \
            canon([[r["value"], r["loglik"]] for r in fr["diagnostics"]["profiles"][p]])
        for v, _, z in pr["nodes"]:
            if z is not None:
                assert len(z) == 4 and float(z[i]).hex() == math.log(v).hex()


# ---- when every MLE start fails (research R5) -----------------------------------------------------------------------

def _raising(*a, **k):
    raise RuntimeError("planted: the MLE start fails")


def _infinite(obj, fun_grad, fun_val, z0, bounds, opts, nm_opts, z_alt=None, no_nm=False):
    return float("inf"), np.asarray(z0, float), True                  # a fallback that found nothing finite


@pytest.mark.parametrize("planted", [_raising, _infinite], ids=["raises", "returns-inf"])
def test_all_starts_failed_is_vs_result(planted):
    c = cohort("exact")
    with pytest.MonkeyPatch.context() as m:
        fr, ftrace, _, _ = frozen_fit(c, m, lbfgs=planted)
    wr, _ = walker_fit(c, lbfgs=planted)
    assert hexes(wr["theta"]) == hexes(fr["theta"])                     # the seed
    assert wr["ci"] == fr["ci"] == {}
    assert math.isnan(wr["loglik"]) and math.isnan(fr["loglik"])
    assert wr["diagnostics"] == fr["diagnostics"] == {"error": "all starts failed"}
    assert canon(wr["dt_ceiling"]) == canon(fr["dt_ceiling"])
    assert wr["profiles"] == {} and wr["trace"] == ftrace == []
    assert wr["exc_counts"] == ({"RuntimeError": 2} if planted is _raising else {})


def test_all_starts_failed_under_raise_propagates():
    """J's setting: the first planted failure re-raises at the MLE site (V:588), counted once."""
    from sraging.inference import walker as W
    cfg = dataclasses.replace(W.v033_configuration(), exceptions="raise")
    with pytest.raises(RuntimeError, match="planted"):
        walker_fit(cohort("exact"), lbfgs=_raising, config=cfg)
