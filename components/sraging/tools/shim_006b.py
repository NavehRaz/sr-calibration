"""Spec 006b T014 (FR-012; research R2): the shim, v0.3.3's frozen walker on the engine's likelihood. Never registered.

`compat.v033.estimator.fit(fj, ...)` ("V") reaches its likelihood through one call. `_Objective.__init__` (V:84-87)
calls `fj.make_loglik(t, e, L, N=..., dt=..., tau_max=..., Gtol=..., sampling_dt=...)`, with t and e the arrays the
fit received (`np.asarray(ages, float)`, `np.asarray(events, int)`) and L and the grid from V's own `solver_grid`. `fit`
then compiles each program once at z = 0 (`f(z).block_until_ready()`, `vg(z)[0].block_until_ready()`, V:566-567).
`EngineFJ.make_loglik` answers that call with the engine: the cohort built from (t, e, delta = sampling_dt; continuous
times when it is None), then `Evaluator(cohort, numerics="v033", grid=GridPolicy("v033"), scheme="bdf2")` with the SR
four free, and its `objective()` (two jitted programs, value and value-and-gradient, as `make_loglik`'s). The engine
builds its grid itself, so the shim refuses (ShimGridError, naming the field) unless its L, N, dt, tau_max and Gtol are
V's, bit for bit. Everything else (the box, the memos, the counters, the walk) is V's own code, unchanged.

`run_cohort` is the `shim` phase's work on one cohort (tools/acceptance_006b.py), in one process: profile_v033 (the
frozen walker), the shim (V on the engine) and profile_engine's v033 configuration (the copied walker), compared at the
walker's level (theta, loglik, ci, verdicts, grid, counters, dt_ceiling; floats by hex) and at G1's
(`gate_006b.g1_compare`); then the planted D14 swap in both directions (gate_006b.planted_d14), each compared with G1's
comparison against the frozen fit. The swapped fits skip the leverage check (outside G1). The cap is checked before
each fit.
"""
from __future__ import annotations

import contextlib
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (os.path.join(REPO, "src"), os.path.join(REPO, "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import gate_006b as G  # noqa: E402
from gate_006 import cpu_self_and_children  # noqa: E402

SR = G.SR
#: the grid V passes `make_loglik` (L by position, the rest by keyword) and the shim checks against the engine's
GRID_FIELDS = ("L", "N", "dt", "tau_max", "Gtol")
#: the walker-level comparison's fields, in the order the first difference is named
RES_FIELDS = ("theta", "loglik", "ci", "verdicts", "grid", "counters", "dt_ceiling")
#: the fits `run_cohort` makes, in order (the cap is checked before each)
FITS = ("v033", "shim", "engine", "swap_profile_ci", "swap_polish")


class ShimGridError(AssertionError):
    """The engine's v033 grid is not the one V passed: the shim would not be V's likelihood."""


class EngineFJ:
    """An `fj` for V's `fit` whose `make_loglik` is the engine's v033 objective. `grids` keeps each call's grid."""

    def __init__(self):
        self.grids = []

    def make_loglik(self, t, e, L, N, dt, tau_max, Gtol, sampling_dt):
        import numpy as np
        from sraging import Cohort
        from sraging.engine.evaluator import Evaluator
        from sraging.engine.grid import GridPolicy
        from sraging.inference.objective import SCHEME, SR_NAMES
        delta = None if sampling_dt is None else float(sampling_dt)
        cohort = Cohort.from_arrays(np.asarray(t, float), np.asarray(e, int), delta=delta, continuous=delta is None,
                                    name="shim")
        ev = Evaluator(cohort, free=SR_NAMES, numerics="v033", grid=GridPolicy("v033"), scheme=SCHEME)
        g = ev.grid
        want = {"L": L, "N": N, "dt": dt, "tau_max": tau_max, "Gtol": Gtol}
        got = {"L": g.L, "N": g.N, "dt": g.dt, "tau_max": g.tau_max, "Gtol": g.Gtol}
        bad = [k for k in GRID_FIELDS if G.hexed(want[k]) != G.hexed(got[k])]
        if bad:
            raise ShimGridError(f"the engine's v033 grid differs from V's on {bad}: V {[want[k] for k in bad]}, "
                                f"engine {[got[k] for k in bad]}")
        self.grids.append({**{k: G.hexed(got[k]) for k in GRID_FIELDS}, "sampling_dt": G.hexed(delta)})
        return ev.objective()


def fit(cohort, fj=None) -> dict:
    """V's `fit` on the engine's likelihood, called exactly as profile_v033 calls it: V's raw `res`."""
    from sraging.calibrators import profile_v033 as PV
    from sraging.compat.v033 import estimator as V
    from sraging.compat.v033 import runtime
    from sraging.errors import UnsupportedOptionError
    if cohort.has_features:
        raise UnsupportedOptionError("features", "the shim is v0.3.3's estimator: no entry ages, window or per-row "
                                                 "delta")
    runtime.check()
    return V.fit(fj or EngineFJ(), list(cohort.ages), list(cohort.events), delta=cohort.delta or None,
                 levels=PV.LEVELS, kappa_max=PV.KAPPA_MAX)


def res_side(res) -> dict:
    """The walker-level view of a raw `res` (V's or the walker's), hexed."""
    d = res.get("diagnostics") or {}
    ll = res.get("loglik")
    return {"theta": {p: G.hexed(float(v)) for p, v in zip(SR, res.get("theta") or [])},
            "loglik": G.hexed(None if ll is None else float(ll)), "ci": G.hexed(res.get("ci")),
            "verdicts": d.get("verdicts"), "grid": G.hexed(d.get("grid")),
            "counters": {k: G.hexed(d.get(k)) for k in G.G1_COUNTERS}, "dt_ceiling": G.hexed(res.get("dt_ceiling"))}


def res_compare(a, b) -> dict:
    return G.flat_difference(res_side(a), res_side(b), RES_FIELDS)


@contextlib.contextmanager
def returned(module, name):
    """Keep what `module.name` returns while the block runs (the wrapper calls the original; no number moves)."""
    got, orig = [], getattr(module, name)

    def wrapper(*a, **k):
        out = orig(*a, **k)
        got.append(out)
        return out
    setattr(module, name, wrapper)
    try:
        yield got
    finally:
        setattr(module, name, orig)


@contextlib.contextmanager
def leverage_skipped():
    """`leverage.check_v033` replaced by `gate_006b.no_leverage` (the planted swaps' fits: their leverage is unread)."""
    import sraging.leverage as LEV
    saved = LEV.check_v033
    LEV.check_v033 = G.no_leverage
    try:
        yield
    finally:
        LEV.check_v033 = saved


def run_cohort(cohort, *, budget=None) -> dict:
    """The shim phase on one cohort (module docstring). `complete` is False when the cap stopped it before a fit
    (`stopped_before` names it); what finished is kept."""
    from sraging.calibrators import profile_engine, profile_v033
    from sraging.compat.v033 import estimator as V
    from sraging.inference import walker
    row = {"cohort_id": cohort.name, "n": cohort.n, "fits": {}, "complete": False, "stopped_before": None}
    out = {}

    def v033():
        with returned(V, "fit") as got:
            r = profile_v033.fit(cohort)
        return r, got[0] if got else None

    def shim():
        fj = EngineFJ()
        res = fit(cohort, fj)
        row["shim_grids"] = fj.grids
        return None, res

    def engine():
        with returned(walker, "fit") as got:
            r = profile_engine.fit_v033(cohort)
        return r, got[0] if got else None

    def swapped(kind):
        def run():
            with leverage_skipped(), G.planted_d14(kind), G.polish_comparisons() as devs:
                r = profile_engine.fit_v033(cohort)
            return r, list(devs)
        return run
    for name, fn in zip(FITS, (v033, shim, engine, swapped("profile_ci"), swapped("polish"))):
        if budget is not None and budget.reached():
            budget.capped = True
            row["stopped_before"] = name
            break
        c0 = cpu_self_and_children()
        out[name] = fn()
        r = out[name][0]
        row["fits"][name] = {"cpu_s": cpu_self_and_children() - c0,
                             "status": "ok" if r is None else r.status,
                             "fit_cpu_s": None if r is None else (r.timing or {}).get("cpu_s")}
    row["complete"] = row["stopped_before"] is None
    if "v033" not in out:
        return row
    ref, ref_res = out["v033"]
    row["sides"] = {"v033": G.g1_side(ref)}
    row["res"], row["g1"] = {}, {}
    for name, key in (("shim", "shim_vs_v033"), ("engine", "engine_vs_v033")):
        if name in out:
            res = out[name][1]
            row["res"][key] = (res_compare(ref_res, res) if ref_res is not None and res is not None
                               else {"equal": False, "first_difference": "no raw res (a fit failed)"})
    if "engine" in out:
        row["sides"]["engine"] = G.g1_side(out["engine"][0])
        row["g1"]["engine_vs_v033"] = G.g1_compare(ref, out["engine"][0])
        row["identity_view_equal"] = G.identity_view_equal(ref, out["engine"][0])
    if all(k in row["res"] for k in ("shim_vs_v033", "engine_vs_v033")) and "engine_vs_v033" in row["g1"]:
        row["all_three_agree"] = (row["res"]["shim_vs_v033"]["equal"] and row["res"]["engine_vs_v033"]["equal"]
                                  and row["g1"]["engine_vs_v033"]["equal"])
    row["d14"] = {}
    power = None
    if "swap_profile_ci" in out:
        r, devs = out["swap_profile_ci"]
        power = G.d14_polish_power(devs)                    # the unswapped walk's polish comparisons
        cmp = G.g1_compare(ref, r)
        row["d14"]["profile_ci"] = {"swap": G.D14_SWAPS["profile_ci"], "g1": cmp, "fails": not cmp["equal"]}
    if "swap_polish" in out:
        cmp = G.g1_compare(ref, out["swap_polish"][0])
        row["d14"]["polish"] = {"swap": G.D14_SWAPS["polish"], "g1": cmp, "fails": not cmp["equal"], "window": power,
                                "consistent": None if power is None else (not cmp["equal"]) == power["visible"]}
    return row


def shim_verdict(rows, n_expected) -> dict:
    """pass: every cohort ran all five fits, the three walkers agree on each (walker level and G1's), and the planted
    D14 swap (profile_ci) makes G1's comparison fail on each. The literal polish swap is recorded with its window,
    never gating (it cannot fail where no polish deviance lies in the window)."""
    done = [r for r in rows if r.get("complete")]
    failures = []
    if len(done) != n_expected:
        failures.append(f"{len(done)} of {n_expected} cohorts ran all their fits"
                        + "".join(f"; {r['cohort_id']} stopped before {r['stopped_before']}" for r in rows
                                  if not r.get("complete")))
    for r in done:
        if not r.get("all_three_agree"):
            bad = {k: v["first_difference"] for k, v in {**r.get("res", {}), **r.get("g1", {})}.items()
                   if not v["equal"]}
            failures.append(f"{r['cohort_id']}: the walkers differ: {bad}")
        if not r["d14"]["profile_ci"]["fails"]:
            failures.append(f"{r['cohort_id']}: the planted D14 swap (profile_ci) is G1-equal")
    agree = len(done) == n_expected and all(r.get("all_three_agree") for r in done)
    d14 = len(done) == n_expected and all(r["d14"]["profile_ci"]["fails"] for r in done)
    literal = {r["cohort_id"]: {"fails": r["d14"]["polish"]["fails"],
                                "first_difference": r["d14"]["polish"]["g1"]["first_difference"],
                                "visible": (r["d14"]["polish"]["window"] or {}).get("visible"),
                                "nearest_distance": (r["d14"]["polish"]["window"] or {}).get("nearest_distance"),
                                "n_comparisons": (r["d14"]["polish"]["window"] or {}).get("n_comparisons"),
                                "consistent": r["d14"]["polish"]["consistent"]} for r in done}
    return {"status": "pass" if not failures else "fail", "failures": failures, "all_three_agree": agree,
            "d14_fails_on_every_cohort": d14, "d14_polish_literal": literal}
