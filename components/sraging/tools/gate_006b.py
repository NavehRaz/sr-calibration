"""Spec 006b's gate code: G1's comparison (T013) and the G1 element (T015) (FR-012, FR-018; research R2, R12;
data-model "Gate rows").

G1 asks profile_engine's v033 configuration (`profile_engine.fit_v033`) to equal `profile_v033.fit` byte for byte, in
one process. `g1_compare(a, b)` is that comparison, over two FitResults, their dicts (`to_dict()`, JSON) or the sides a
G1 row stores (`g1_side`):

- the fields, in order: status; theta-hat (eta, beta, epsilon, kappa); loglik; each claim (shape, lower, upper, point,
  level, n_components); `diagnostics["grid"]`; the deterministic counters (V's seventeen and its n_eval, n_grad);
- every float by its hex (so -0.0 is not 0.0, NaN equals NaN, an int is not its float);
- timings, provenance and sraging's own diagnostics (code line, leverage, floor report, kappa ends) are not compared;
- the result names the FIRST differing field (`theta_hat/kappa`, `claims/eta/lower`, `grid/beta/n_nodes`,
  `counters/n_polish_moved`) and counts the rest.

The planted D14 swap (register D-016; SR_algorithms Appendix A D14: the polish places an edge at chi2.ppf(0.95, 1) =
3.841458820694 while profile_ci uses its table's 3.8415) has two directions, `planted_d14(kind)`:

- "profile_ci": profile_ci's 3.8415 -> chi2.ppf on the engine side only (the walker's `GOF` is a private copy of
  `compat/v033/fp_gof.py` with that table entry). sqrt(thr) enters every interpolated interval end, so every closed or
  one-sided claim moves: G1's comparison fails on any cohort with one, at a claim bound;
- "polish": the polish's chi2.ppf -> 3.8415 (`walker._edge_threshold`), tasks.md T013's swap. It changes the walk only
  where a polish deviance 2(ll_ref - ll) lies in [3.841459, 3.8415), a window 4.1e-5 wide. `polish_comparisons()`
  records every deviance the polish compares, so `d14_polish_power` says whether this swap could be seen on a fit.
  Measured 2026-11-17 on tests/unit/data/small_cohort.csv: 57 comparisons, the nearest 0.054 below the window, so the
  swapped fit is G1-equal there (tests/unit/test_g1_compare.py).

The element (mode `g1`, on a WEXAC node, one cohort of spec 001's 40):

    gate_006b.py element g1 --panel PANEL.json --wave WAVE.txt [--index I] --data DIR --out DIR

loads the cohort's arrays from DIR/cohorts/<id>.npz (checked against library v1's manifest checksum by the v1 tester's
own `cohort_digest`, tests/oracle/v033/.../library/build.py), runs `profile_v033.fit` then `profile_engine.fit_v033` in
this one process, and writes OUT/<id>.json atomically: the G1 row (host, CPU model, both sides, equal, the first
difference, each side's CPU). On a mismatch both sides run again with their request traces (V's `_Objective` through a
recording subclass swapped in for the run, never edited; the walker with `trace=True`), and the row names the first
diverging request (`walker.first_diverging_request`). The row also keeps the engine side's walk (`engine_walk`: theta-hat's
z, the gap, the final profile nodes with full z), captured from `walker.fit`'s own result, never recomputed: spec 006b's
census reads G1's walk nodes from it (T032), and G2a reads its gap for attribution (T033). It is outside the comparison.

The other elements (spec 006b T024, T030, T033, T034, T038), the same CLI and one row per element:

    gate_006b.py element pc1|pc2|g2a|g2b|g3 --panel PANEL.json --wave WAVE.txt [--index I] --data DIR --out DIR

- `g3` (G3, FR-022, T038; the pilot's wave 0 too): one medium-pure v6 cohort, its arrays checked against the pinned v6
  manifest's checksum, fitted with profile_engine's J configuration (`profile_engine.fit`); ll at the truth (the v6
  manifest's rho / L) on the J configuration's own objective (`ll_at_truth`). The row is data-model's G3 row
  (`g3_row`); the element prints only its status and CPU, so a pilot log shows no outcome;

- `pc1` (PC1, FR-025): the v033 configuration with the re-fit on (`pc1_configuration()`), on one v6 cohort; the row
  records whether the re-fit fired, its rounds, its stop, its gain, theta-hat before and after, and the CPU;
- `g2a` (G2a, FR-020): the v033 configuration at numerics v1 (`g2_v1_configuration()`), on one of spec 001's 40; its v033
  arm is G1's engine side, so the row is the v1 arm (theta-hat, ll, claims, gap, CPU);
- `g2b` (G2b, FR-020): one census-selected cohort at both numerics in the v033 configuration, in one process.

Each fit goes through `profile_engine.fit_v033(cohort, config=..., leverage=False)` (`fit_configured`), so the
arm is mapped exactly as G1's engine side is; the leverage check (a refit, outside these comparisons) is skipped, and a
fit whose walker ran any other configuration is refused, never recorded as the asked one.
"""
from __future__ import annotations

import ast
import contextlib
import json
import math
import os
import sys
import types

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if os.path.join(REPO, "tools") not in sys.path:
    sys.path.insert(0, os.path.join(REPO, "tools"))

from gate_006 import cpu_model, cpu_self_and_children, write_atomic  # noqa: E402

SR = ("eta", "beta", "epsilon", "kappa")
#: a stored side's marker: what `g1_side` returns and a G1 row keeps
VIEW = "g1-side/1"
#: the comparison's fields, in the order the first difference is named
G1_FIELDS = ("status", "theta_hat", "loglik", "claims", "grid", "counters")
#: a claim's compared fields (the reference's, `Claim.reference_dict()`, after `parameter`)
CLAIM_KEYS = ("shape", "lower", "upper", "point", "level", "n_components")
#: V's counters (compat/v033/estimator.py:648-651, `inference.objective.COUNTERS`) and its two evaluation totals
G1_COUNTERS = ("n_f", "n_g", "n_f_calls", "n_g_calls", "n_fallback", "n_fallback_improved", "n_alt_start", "n_restart",
               "n_restart_won", "n_restart_skipped", "n_restart_deferred", "n_restart_plateau", "n_polish",
               "n_polish_improved", "n_polish_moved", "n_polish_extend", "p1_rejections", "n_eval", "n_grad")
_ABSENT = "<absent>"


# --------------------------------------------------------------------------------------------- the comparison
def hexed(x):
    """A JSON-safe, exact copy: every float as its hex, ints and bools and strings as they are, containers recursed."""
    import numpy as np
    if x is None or isinstance(x, (bool, str)):
        return x
    if isinstance(x, np.bool_):
        return bool(x)
    if isinstance(x, float):
        return x.hex()
    if isinstance(x, np.floating):
        return float(x).hex()
    if isinstance(x, (int, np.integer)):
        return int(x)
    if isinstance(x, (list, tuple, np.ndarray)):
        return [hexed(v) for v in x]
    if isinstance(x, dict):
        return {str(k): hexed(v) for k, v in x.items()}
    return repr(x)


def g1_side(r) -> dict:
    """One side of G1, hexed: a FitResult, its dict (`to_dict()` or its JSON) or a stored side (returned as it is)."""
    from sraging.result import FitResult
    if isinstance(r, dict) and r.get("view") == VIEW:
        return r
    if isinstance(r, FitResult):
        status, diag, ll = r.status, r.diagnostics or {}, r.loglik
        theta = None if r.theta_hat is None else {p: getattr(r.theta_hat, p) for p in SR}
        claims = [c.reference_dict() for c in r.claims]
    elif isinstance(r, dict) and "schema" in r and "diagnostics" in r:
        status, diag, ll = r["status"], r.get("diagnostics") or {}, r.get("loglik")
        th = r.get("theta_hat")
        theta = None if th is None else {p: th[p] for p in SR}
        raw = r.get("claims") or {}
        claims = list(raw.values()) if isinstance(raw, dict) else list(raw)
    else:
        raise TypeError(f"g1_side reads a FitResult, its dict or a stored G1 side, not {type(r).__name__}")
    return {"view": VIEW, "status": status,
            "theta_hat": None if theta is None else {p: hexed(float(theta[p])) for p in SR},
            "loglik": hexed(None if ll is None else float(ll)),
            "claims": {c["parameter"]: {k: hexed(c.get(k)) for k in CLAIM_KEYS} for c in claims},
            "grid": hexed(diag.get("grid")), "counters": {k: hexed(diag.get(k)) for k in G1_COUNTERS}}


def _flatten(x, prefix=()) -> dict:
    """{path tuple: leaf}; an empty container is a leaf of its own."""
    if isinstance(x, dict) and x:
        out = {}
        for k, v in x.items():
            out.update(_flatten(v, prefix + (k,)))
        return out
    if isinstance(x, list) and x:
        out = {}
        for i, v in enumerate(x):
            out.update(_flatten(v, prefix + (i,)))
        return out
    return {prefix: x}


def _key_rank(k):
    if isinstance(k, int):
        return (0, k, "")
    if k in SR:
        return (1, SR.index(k), "")
    if k in G1_COUNTERS:
        return (2, G1_COUNTERS.index(k), "")
    if k in CLAIM_KEYS:
        return (3, CLAIM_KEYS.index(k), "")
    return (4, 0, str(k))


def flat_difference(a: dict, b: dict, sections) -> dict:
    """Two hexed views compared leaf by leaf, `sections` (their top-level keys) first in their order, then the SR names,
    the counters and the claim fields in theirs, else by name: {equal, first_difference (a "/" path), a, b (its two
    leaves; "<absent>" where one side has none), n_differences, differences (the first 20 paths)}."""
    sections = tuple(sections)
    fa = _flatten({k: a.get(k) for k in sections})
    fb = _flatten({k: b.get(k) for k in sections})

    def rank(path):
        return (sections.index(path[0]),) + tuple(_key_rank(c) for c in path[1:])
    diffs = [p for p in sorted(set(fa) | set(fb), key=rank) if fa.get(p, _ABSENT) != fb.get(p, _ABSENT)
             or (p in fa) != (p in fb)]
    first = diffs[0] if diffs else None
    name = lambda p: "/".join(str(c) for c in p)  # noqa: E731
    return {"equal": not diffs, "first_difference": None if first is None else name(first),
            "a": None if first is None else fa.get(first, _ABSENT),
            "b": None if first is None else fb.get(first, _ABSENT),
            "n_differences": len(diffs), "differences": [name(p) for p in diffs[:20]]}


def g1_compare(a, b) -> dict:
    """G1's comparison (module docstring): equal, or the first differing field named."""
    return flat_difference(g1_side(a), g1_side(b), G1_FIELDS)


def identity_view_equal(a, b) -> bool:
    """`identity_view()` equal, floats by hex (T012's equality; recorded beside G1's, never gating)."""
    from sraging.result import canon
    return canon(a.identity_view()) == canon(b.identity_view())


# --------------------------------------------------------------------------------------- the planted D14 swap
#: profile_ci's table entry (compat/v033/fp_gof.py `_CHI2_1[0.95]`) and the polish's chi2.ppf(0.95, 1) (V:598)
D14_TABLE = 3.8415
D14_CHI2_PPF = 3.8414588206941205
D14_SWAPS = {
    "profile_ci": "profile_ci's table 3.8415 -> chi2.ppf(0.95, 1) = 3.841458820694 on the engine side (walker.GOF)",
    "polish": "the polish's chi2.ppf(0.95, 1) = 3.841458820694 -> profile_ci's 3.8415 (walker._edge_threshold)",
}


def _gof_with(table: dict):
    """A private copy of compat/v033/fp_gof.py (its source executed into a new module, nothing written or patched) with
    `_CHI2_1` updated by `table`."""
    from sraging.compat.v033 import fp_gof
    mod = types.ModuleType("gate_006b_fp_gof_d14")
    mod.__file__ = fp_gof.__file__
    with open(fp_gof.__file__) as fh:
        exec(compile(fh.read(), fp_gof.__file__, "exec"), mod.__dict__)
    mod._CHI2_1 = {**mod._CHI2_1, **table}
    return mod


@contextlib.contextmanager
def planted_d14(kind):
    """The planted D14 swap on the walker (profile_engine's side) for the duration; the frozen side is untouched."""
    from sraging.inference import walker
    if kind not in D14_SWAPS:
        raise ValueError(f"the D14 swap is one of {tuple(D14_SWAPS)}, not {kind!r}")
    if kind == "polish":
        saved = walker._edge_threshold
        walker._edge_threshold = lambda levels: D14_TABLE if max(levels) == 0.95 else saved(levels)
        try:
            yield
        finally:
            walker._edge_threshold = saved
    else:
        saved = walker.GOF
        walker.GOF = _gof_with({0.95: D14_CHI2_PPF})
        try:
            yield
        finally:
            walker.GOF = saved


class _Recorder:
    """The polish threshold, recording each deviance compared with it. `x >= thr` reaches `__le__` for a Python float x
    (float defers to an unknown type) and a NumPy scalar (`__array_ufunc__ = None` makes NumPy defer); the answer is the
    float comparison's."""

    __array_ufunc__ = None

    def __init__(self, v, seen):
        self.v, self.seen = float(v), seen

    def __le__(self, x):
        self.seen.append(float(x))
        return self.v <= float(x)

    def __ge__(self, x):
        self.seen.append(float(x))
        return self.v >= float(x)

    def __lt__(self, x):
        self.seen.append(float(x))
        return self.v < float(x)

    def __gt__(self, x):
        self.seen.append(float(x))
        return self.v > float(x)

    def __float__(self):
        return self.v


@contextlib.contextmanager
def polish_comparisons():
    """Record every deviance the walker's polish compares with its threshold (the walk is unchanged); yields the
    list."""
    from sraging.inference import walker
    seen, saved = [], walker._edge_threshold
    walker._edge_threshold = lambda levels: _Recorder(saved(levels), seen)
    try:
        yield seen
    finally:
        walker._edge_threshold = saved


def d14_polish_power(deviances) -> dict:
    """Could the "polish" swap change this fit? Only through a compared deviance in [chi2.ppf, 3.8415)."""
    lo, hi = D14_CHI2_PPF, D14_TABLE
    inw = [d for d in deviances if lo <= d < hi]
    fin = [d for d in deviances if math.isfinite(d)]
    near = min((0.0 if lo <= d < hi else (lo - d if d < lo else d - hi)) for d in fin) if fin else None
    return {"window": [lo, hi], "n_comparisons": len(deviances), "in_window": inw, "nearest_distance": near,
            "visible": bool(inw)}


def no_leverage(cohort, theta_hat, diagnostics, *, rule=None, fit_cpu_s=None) -> dict:
    """A stand-in for `leverage.check_v033` in runs whose leverage block nobody reads (it is outside identity_view and
    G1): the planted swaps and the unit tests' fits. Every refit it would make is skipped."""
    return {"label": "not_run", "reason": "skipped: a planted-swap or unit-test fit (outside G1's comparison)"}


# ------------------------------------------------------------------------------------------- the G1 element
V1_BUILD = os.path.join(REPO, "tests", "oracle", "v033", "sr_calibration_tester", "srbench", "library", "build.py")
V033_LEVELS = (0.95,)
V033_KAPPA_MAX = 300.0


#: the tester snapshot spec 006 checks v6's arrays with (tests/acceptance/test_results_006.py `cohort_digest`)
V6_BUILD = os.path.join(REPO, "tests", "oracle", "tester_f94ec2b", "srbench", "library", "build.py")


def _digest_from(build_path):
    """A tester snapshot's `cohort_digest`, compiled verbatim from its build.py (no srbench import)."""
    import hashlib
    import numpy as np
    tree = ast.parse(open(build_path).read())
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "cohort_digest")
    ns = {"hashlib": hashlib, "np": np}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), build_path, "exec"), ns)
    return ns["cohort_digest"]


def v1_cohort_digest():
    """Library v1's `cohort_digest`, compiled verbatim from the tester snapshot that built v1 (f8eaed2; no srbench
    import)."""
    return _digest_from(V1_BUILD)


def v6_cohort_digest():
    """Library v6's `cohort_digest`, from the f94ec2b snapshot (006's route: the pinned v6 manifest's checksums)."""
    return _digest_from(V6_BUILD)


def g1_cohort(cid: str, entry: dict, data_dir: str):
    """Spec 001's cohort as its claims run gave it to profile_v033 (`cohort_from_observation` of library v1's
    observation, which has no window for these 40): the .npz arrays, refused unless their digest is the manifest's,
    delta from the manifest (None: continuous times)."""
    import numpy as np
    from sraging import Cohort
    if entry.get("window") is not None:
        raise ValueError(f"{cid}: library v1 gives it a window {entry['window']}; G1's cohorts have none")
    with np.load(os.path.join(data_dir, "cohorts", f"{cid}.npz")) as z:
        ages, events = np.asarray(z["ages"], dtype=float), np.asarray(z["events"], dtype=int)
    got = v1_cohort_digest()(ages, events)
    if got != entry["digest"]:
        raise ValueError(f"{cid}: the arrays' digest {got[:12]} is not library v1's {entry['digest'][:12]}")
    delta = entry.get("delta") or None
    return Cohort.from_arrays(list(ages), list(events), delta=delta, continuous=delta is None, name=cid)


@contextlib.contextmanager
def traced_v033():
    """V's `_Objective` replaced for the duration by a subclass recording each request as `CohortObjective(trace=True)`
    does ((kind, z bytes), before the box check); V is never edited. Yields the list of the objectives made."""
    import numpy as np
    from sraging.compat.v033 import estimator as V
    made = []

    class _Traced(V._Objective):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            self.trace = []
            made.append(self)

        def nll(self, z):
            self.trace.append(("f", np.asarray(z, float).tobytes()))
            return super().nll(z)

        def nll_grad(self, z):
            self.trace.append(("vg", np.asarray(z, float).tobytes()))
            return super().nll_grad(z)
    saved = V._Objective
    V._Objective = _Traced
    try:
        yield made
    finally:
        V._Objective = saved


def _request(trace, j):
    import numpy as np
    if j is None or j >= len(trace):
        return None
    kind, z = trace[j]
    return {"kind": kind, "z": [float(x).hex() for x in np.frombuffer(z, dtype=float)]}


def traced_divergence(cohort) -> dict:
    """Both sides again with their request traces: V's `estimator.fit` as profile_v033 calls it, and the walker in its
    v033 configuration as fit_v033 calls it. The first request at which they differ (FR-018's first diverging call)."""
    from sraging.calibrators import profile_v033 as PV
    from sraging.compat.v033 import estimator as V
    from sraging.compat.v033 import fp_jax
    from sraging.inference import walker
    from sraging.inference.coords import ParameterMap
    c0 = cpu_self_and_children()
    with traced_v033() as made:
        V.fit(fp_jax, list(cohort.ages), list(cohort.events), delta=cohort.delta or None, levels=PV.LEVELS,
              kappa_max=PV.KAPPA_MAX)
    tv = made[0].trace if made else []
    res = walker.fit(ParameterMap.identity(cohort), walker.v033_configuration(), levels=PV.LEVELS,
                     kappa_max=PV.KAPPA_MAX, trace=True)
    tw = res.get("trace") or []
    j = walker.first_diverging_request(tv, tw)
    return {"first_diverging_request": j, "n_requests": {"v033": len(tv), "engine": len(tw)},
            "request": {"v033": _request(tv, j), "engine": _request(tw, j)}, "cpu_s": cpu_self_and_children() - c0}


def g1_row(cid: str, entry: dict, *, head: str, data_dir: str, trace_on_mismatch: bool = True) -> dict:
    """One G1 row (data-model "Gate rows"): profile_v033 then profile_engine's v033 configuration on the cohort in this
    process, both sides hexed, equal and the first difference, each side's CPU (this process and its children, as LSF
    counts it), identity_view's equality (recorded, not gating), and on a mismatch the first diverging request. A
    failure is a row with its error, never a silent gap."""
    import socket
    import traceback
    row = {"cohort_id": cid, "cell": "g1", "role": entry.get("role"), "n": entry.get("n"), "head": head,
           "host": socket.gethostname(), "cpu_model": cpu_model(), "lsf_jobid": os.environ.get("LSB_JOBID"),
           "lsf_index": os.environ.get("LSB_JOBINDEX"), "status": "ok"}
    try:
        import sraging
        from sraging.calibrators import profile_engine, profile_v033
        row["sraging_file"] = sraging.__file__
        row["sraging_from_deploy"] = os.path.realpath(sraging.__file__).startswith(
            os.path.realpath(os.path.join(REPO, "src")) + os.sep)
        cohort = g1_cohort(cid, entry, data_dir)
        c0 = cpu_self_and_children()
        rv = profile_v033.fit(cohort)
        c1 = cpu_self_and_children()
        with captured_walks() as walks:                      # the engine side's own walk, kept, not recomputed
            re_ = profile_engine.fit_v033(cohort)
        c2 = cpu_self_and_children()
        cmp = g1_compare(rv, re_)
        row["engine_walk"] = walk_record(walks[0] if walks else None)
        row.update({"v033": g1_side(rv), "engine": g1_side(re_), "equal": cmp["equal"],
                    "first_difference": cmp["first_difference"],
                    "difference": None if cmp["equal"] else {k: cmp[k] for k in ("a", "b", "n_differences",
                                                                                  "differences")},
                    "identity_view_equal": identity_view_equal(rv, re_),
                    "cpu_s": {"v033": c1 - c0, "engine": c2 - c1},
                    "fit_cpu_s": {"v033": (rv.timing or {}).get("cpu_s"), "engine": (re_.timing or {}).get("cpu_s")},
                    "trace": None})
        if not cmp["equal"] and trace_on_mismatch:
            try:
                row["trace"] = traced_divergence(cohort)
            except Exception as ex:  # noqa: BLE001 -- the mismatch stands; the trace's failure is named
                row["trace"] = {"error": f"{type(ex).__name__}: {ex}"}
    except Exception as ex:  # noqa: BLE001 -- a failed element is a row
        row.update({"status": "error", "error": f"{type(ex).__name__}: {ex}",
                    "traceback": traceback.format_exc()[-2000:]})
    row["element_cpu_s"] = cpu_self_and_children()
    return row


# ----------------------------------------------------------------- the configured fits (T024, T033, T034)
def derived_configuration(name, *, numerics=None, stages=None):
    """The walker's v033 configuration with `numerics` and/or some stage switches changed, under a new `name`; its
    grid, exceptions, ll_source and asserted order stay v0.3.3's."""
    import dataclasses
    from sraging.inference import walker
    base = walker.v033_configuration()
    return dataclasses.replace(base, name=name, numerics=numerics or base.numerics,
                               stages={**dict(base.stages), **dict(stages or {})})


def pc1_configuration():
    """PC1 (FR-025, research R10): the v033 configuration with the re-fit on, every other stage off."""
    return derived_configuration("v033+refit", stages={"refit": True})


def g2_v1_configuration():
    """G2's v1 arm (FR-020): the v033 configuration at numerics v1 (grid "v033", stages off, swallow, scipy)."""
    return derived_configuration("v033@v1", numerics="v1")


@contextlib.contextmanager
def captured_walks():
    """Keep what `walker.fit` returns while the block runs, with the configuration it was called with ([{config, res}],
    in call order); the walker's numbers are untouched and the module is put back."""
    from sraging.inference import walker
    got, orig = [], walker.fit

    def wrapper(pmap, config, *a, **k):
        res = orig(pmap, config, *a, **k)
        got.append({"config": config, "res": res})
        return res
    walker.fit = wrapper
    try:
        yield got
    finally:
        walker.fit = orig


def fit_configured(cohort, config):
    """(FitResult, walk) of `profile_engine.fit_v033(cohort)` run in `config` (module docstring): the arm mapped exactly
    as G1's engine side, the walker's own result kept ({config, res}; None when the walker raised and fit_v033 returned
    its error status). Refused (RuntimeError) when an ok fit's walker ran any configuration but `config`."""
    from sraging.calibrators import profile_engine
    with captured_walks() as walks:
        fr = profile_engine.fit_v033(cohort, config=config, leverage=False)
    walk = walks[0] if walks else None
    if fr.status == "ok" and (walk is None or walk["config"].summary() != config.summary()):
        ran = None if walk is None else walk["config"].summary()
        raise RuntimeError(f"profile_engine.fit_v033 did not run the configuration {config.name!r} "
                           f"({config.summary()}); its walker ran {ran}")
    return fr, walk


#: a re-fit round's fields kept in a row (its library starts are not)
_ROUND_KEYS = ("round", "accepted", "ll_before", "ll_after", "trigger_gain", "trigger_param", "refit_cpu_s", "cpu_s")


def refit_summary(rec) -> dict:
    """The walker's re-fit record (`stages.refit`'s, jax2's `basin_fix`) for a row: fired, rounds tried, rounds accepted,
    the stop, the trigger tolerance, the gain (the accepted rounds' ll_after - ll_before, summed), theta-hat and ll
    before the first round, each round without its starts, the CPU."""
    if not rec or not rec.get("enabled"):
        return {"enabled": False, "fired": False}
    rounds = list(rec.get("rounds") or [])
    acc = [r for r in rounds if r.get("accepted")]
    stock = rec.get("stock") or {}
    return {"enabled": True, "fired": bool(rec.get("fired")), "n_rounds": len(rounds),
            "n_refit": int(rec.get("n_refit") or 0), "stop": rec.get("stop"), "tol_nats": rec.get("tol"),
            "gain_nats": float(sum(r["ll_after"] - r["ll_before"] for r in acc)),
            "theta_before": stock.get("theta"), "ll_before": stock.get("loglik"),
            "rounds": [{k: r.get(k) for k in _ROUND_KEYS if k in r} for r in rounds], "cpu_s": rec.get("cpu_s")}


def walk_record(walk, *, nodes=True) -> dict | None:
    """What a row keeps of a walk ({config, res}): the configuration, theta-hat's z and ll, the archive's gap, best ll,
    class and size, the re-fit's summary and (`nodes`) every walked coordinate's final nodes as [value, ll, full z].
    Plain floats: JSON keeps a float's repr, which reads back to the same double."""
    if walk is None:
        return None
    res, sc = walk["res"], walk["res"].get("self_consistency") or {}
    out = {"configuration": walk["config"].summary(), "z_hat": res.get("z_hat"), "loglik": res.get("loglik"),
           "loglik_program": res.get("loglik_program"), "gap_nats": sc.get("gap_nats"), "ll_best": sc.get("ll_best"),
           "stale": sc.get("stale"), "archive_points": res.get("archive_points"),
           "refit": refit_summary((res.get("stages") or {}).get("refit"))}
    if nodes:
        out["nodes"] = {p: [[float(v), float(ll), None if z is None else [float(x) for x in z]]
                            for v, ll, z in prof.get("nodes") or []]
                        for p, prof in (res.get("profiles") or {}).items()}
    return out


_LIBRARY_DIGEST = {"v1": v1_cohort_digest, "v6": v6_cohort_digest}


def shipped_cohort(key: str, entry: dict, data_dir: str):
    """A shipped cohort (pc1, g2a, g2b): DATA/<entry npz, default cohorts/<cohort_id>.npz>, refused unless its digest is
    its library's manifest checksum (`entry["library"]`, "v1" or "v6"); delta from the manifest, or none when the entry
    reads the ages as exact times (`exact`: D-106's reading). A window is refused (the v033 configuration fits none)."""
    import numpy as np
    from sraging import Cohort
    cid, lib = entry.get("cohort_id", key), entry.get("library", "v1")
    if lib not in _LIBRARY_DIGEST:
        raise ValueError(f"{key}: library {lib!r} is not one of {tuple(_LIBRARY_DIGEST)}")
    if entry.get("window") is not None:
        raise ValueError(f"{key}: a window {entry['window']}; the v033 configuration fits none")
    with np.load(os.path.join(data_dir, entry.get("npz") or os.path.join("cohorts", f"{cid}.npz"))) as z:
        ages, events = np.asarray(z["ages"], dtype=float), np.asarray(z["events"], dtype=int)
    got = _LIBRARY_DIGEST[lib]()(ages, events)
    if got != entry.get("digest"):
        raise ValueError(f"{key}: the arrays' digest {got[:12]} is not library {lib}'s {str(entry.get('digest'))[:12]}")
    delta = None if entry.get("exact") else (entry.get("delta") or None)
    return Cohort.from_arrays(list(ages), list(events), delta=delta, continuous=delta is None, name=key)


def _row(cid, cell, entry, head) -> dict:
    """A row's frame: the cohort, the cell, the head, the host, the CPU model, the LSF ids, and whether sraging was
    imported from the deploy's own src (the editable-install trap)."""
    import socket
    row = {"cohort_id": cid, "cell": cell, "role": entry.get("role"), "n": entry.get("n"), "head": head,
           "host": socket.gethostname(), "cpu_model": cpu_model(), "lsf_jobid": os.environ.get("LSB_JOBID"),
           "lsf_index": os.environ.get("LSB_JOBINDEX"), "status": "ok"}
    import sraging
    row["sraging_file"] = sraging.__file__
    row["sraging_from_deploy"] = os.path.realpath(sraging.__file__).startswith(
        os.path.realpath(os.path.join(REPO, "src")) + os.sep)
    return row


def _arm(cohort, config) -> dict:
    """One configured fit as a row's arm: the hexed side (G1's view), the walk (no nodes), the fit's and the arm's CPU.
    A fit whose status is not ok raises, so the row is an error row."""
    c0 = cpu_self_and_children()
    fr, walk = fit_configured(cohort, config)
    if fr.status != "ok":
        raise RuntimeError(f"{config.name}: {fr.status}: {(fr.diagnostics or {}).get('exception')}")
    return {"fr": fr, "walk": walk, "side": g1_side(fr), "walk_record": walk_record(walk, nodes=False),
            "fit_cpu_s": (fr.timing or {}).get("cpu_s"), "cpu_s": cpu_self_and_children() - c0}


def _failed(row, ex):
    import traceback
    row.update({"status": "error", "error": f"{type(ex).__name__}: {ex}", "traceback": traceback.format_exc()[-2000:]})


def pc1_row(cid: str, entry: dict, *, head: str, data_dir: str) -> dict:
    """PC1's row (T024): the v033 configuration with the re-fit on, on one v6 cohort. PASS reads `refit.fired`."""
    row = _row(cid, "pc1", entry, head)
    cfg = pc1_configuration()
    row["configuration"] = cfg.summary()
    try:
        a = _arm(shipped_cohort(cid, entry, data_dir), cfg)
        th = {p: float(v) for p, v in zip(SR, a["walk"]["res"]["theta"])}
        rf = a["walk_record"]["refit"]
        row.update({"side": a["side"], "walk": a["walk_record"], "refit": rf,
                    "theta_before": rf.get("theta_before") or th, "theta_after": th,
                    "loglik": a["walk"]["res"].get("loglik"), "fit_cpu_s": a["fit_cpu_s"], "cpu_s": a["cpu_s"]})
    except Exception as ex:  # noqa: BLE001 -- a failed element is a row (the phase then runs the backup)
        _failed(row, ex)
    row["element_cpu_s"] = cpu_self_and_children()
    return row


def g2a_row(cid: str, entry: dict, *, head: str, data_dir: str) -> dict:
    """G2a's row (T033): one of spec 001's 40 at numerics v1 in the v033 configuration (its v033 arm is G1's row)."""
    row = _row(cid, "g2a", entry, head)
    cfg = g2_v1_configuration()
    row["configuration"] = cfg.summary()
    try:
        a = _arm(shipped_cohort(cid, entry, data_dir), cfg)
        row.update({"side": a["side"], "walk": a["walk_record"], "fit_cpu_s": a["fit_cpu_s"], "cpu_s": a["cpu_s"]})
    except Exception as ex:  # noqa: BLE001 -- a failed element is a row
        _failed(row, ex)
    row["element_cpu_s"] = cpu_self_and_children()
    return row


def g2b_row(cid: str, entry: dict, *, head: str, data_dir: str) -> dict:
    """G2b's row (T034): one census-selected cohort (as the census read it) at numerics v033 then v1, in the v033
    configuration, in this one process."""
    from sraging.inference import walker
    row = _row(cid, "g2b", entry, head)
    row.update(library=entry.get("library"), exact=bool(entry.get("exact")), arms={})
    try:
        cohort = shipped_cohort(cid, entry, data_dir)
        for arm, cfg in (("v033", walker.v033_configuration()), ("v1", g2_v1_configuration())):
            a = _arm(cohort, cfg)
            row["arms"][arm] = {"configuration": cfg.summary(), "side": a["side"], "walk": a["walk_record"],
                                "fit_cpu_s": a["fit_cpu_s"], "cpu_s": a["cpu_s"]}
    except Exception as ex:  # noqa: BLE001 -- a failed element is a row
        _failed(row, ex)
    row["element_cpu_s"] = cpu_self_and_children()
    return row


def pc2_row(cid: str, entry: dict, *, head: str, data_dir: str) -> dict:
    """PC2's row (T030): the ITP example with its age-0 death (DATA/itp_plus_age0.csv, delta 1, days, as spec 006's
    `itp_control` reads it) in the J configuration (`profile_engine.fit`), with the leverage block's label, the dropped
    row's age, R and Delta where the block has them, the fit's status and CPU."""
    row = _row(cid, "pc2", entry, head)
    try:
        from sraging import Cohort
        from sraging.calibrators import profile_engine
        cohort = Cohort.from_csv(os.path.join(data_dir, f"{cid}.csv"), delta=1.0, time_unit="days")
        row["n"] = cohort.n
        c0 = cpu_self_and_children()
        fit = profile_engine.fit(cohort)
        row["fit_cpu_s"] = cpu_self_and_children() - c0
        lev = (fit.diagnostics or {}).get("leverage") or {}
        row.update({"fit_status": fit.status, "label": lev.get("label"), "reason": lev.get("reason"),
                    "dropped_age": (lev.get("dropped") or {}).get("age"), "R": lev.get("R"),
                    "delta_total": lev.get("delta_total"), "delta_nats": lev.get("delta_nats"),
                    "leverage_cpu_s": (lev.get("cost") or {}).get("cpu_s")})
        row["leverage"] = json.loads(json.dumps(lev, default=str))
    except Exception as ex:  # noqa: BLE001 -- a failed element is a row
        _failed(row, ex)
    row["element_cpu_s"] = cpu_self_and_children()
    return row


# ------------------------------------------------------------------------------------------ the G3 element (T038)
#: the fields a G3 row needs before G3 can pair it (`g3_row_missing`); read as present / absent, never as an outcome
G3_REQUIRED = ("claims", "theta_hat", "ll_hat", "ll_truth", "recentring", "stages", "leverage", "fit_cpu_s",
               "element_cpu_s")
#: a G3 claim's fields kept in the row (the pairing reads shape, lower, upper and point)
G3_CLAIM_KEYS = ("shape", "lower", "upper", "point", "level", "label", "label_info", "widening")


def _jsonable(o):
    import numpy as np
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.generic):
        return o.item()
    return str(o)


def _plain(x):
    """A JSON-plain copy (tuples to lists, numpy arrays and scalars to lists and numbers, anything else by its str);
    a float keeps its repr, which reads back to the same double."""
    return json.loads(json.dumps(x, default=_jsonable, allow_nan=True))


def truth_theta(entry: dict) -> dict:
    """The generating theta of a v6 cohort from its manifest spec, as `acceptance_006b._truth` reads it for the
    stored records: eta = rho_eta / L^2, beta = rho_beta / L, epsilon = rho_eps / L, kappa (L = L_phys)."""
    L = float(entry["L_phys"])
    return {"eta": entry["rho_eta"] / L / L, "beta": entry["rho_beta"] / L, "epsilon": entry["rho_eps"] / L,
            "kappa": float(entry["kappa"])}


def ll_at_truth(cohort, theta: dict) -> dict:
    """ll at the truth on the J configuration's own objective (R-T): a `CohortObjective` built as the walker builds the
    J configuration's (numerics v1, `GridPolicy("jax2-1.0.1")`, the identity map's box, exceptions "raise"), its value
    program at the truth's exact z = log(theta) read by `stages.ll_at` (the value memo or one value call; the
    value-and-gradient program only where the box check refuses z), the same reading as the fit's ll(theta-hat)."""
    import time
    import numpy as np
    from sraging.calibrators import profile_engine as PE
    from sraging.inference import objective, stages
    from sraging.inference.coords import ParameterMap
    c0 = time.process_time()
    cfg = PE.J_CONFIGURATION
    box = {c.name: c.box for c in ParameterMap.identity(cohort).coords}
    obj = objective.CohortObjective(cohort, numerics=cfg.numerics, grid=cfg.grid, box=box, exceptions=cfg.exceptions)
    z = np.log(np.array([float(theta[p]) for p in SR], dtype=float))
    ll, program = stages.ll_at(obj, z)
    return {"loglik": float(ll), "program": program, "theta": {p: float(theta[p]) for p in SR},
            "z": [float(x) for x in z], "in_box": all(box[p][0] <= float(theta[p]) <= box[p][1] for p in SR),
            "configuration": cfg.summary() if hasattr(cfg, "summary") else str(cfg),
            "cpu_s": time.process_time() - c0}


def _g3_claims(fr) -> dict:
    return {c.parameter: {k: _plain(c.to_dict().get(k)) for k in G3_CLAIM_KEYS} for c in fr.claims if c.parameter in SR}


def _g3_stages(fr) -> dict:
    """The stage counts R-S reads (`bisect` nodes, `inner_polish` improved, `widen` changed), as `acceptance_006b.
    _stages` reads J's record, plus whether the re-fit fired, its rounds and whether re-centring moved theta-hat."""
    m = fr.mechanisms or {}
    d = fr.diagnostics or {}
    widened = m.get("widened")
    return {"bisect": int(m.get("bisect_nodes") or 0), "inner_polish": int(m.get("inner_polish_improved") or 0),
            "widen": int(len(widened) if widened is not None else ((d.get("widening") or {}).get("n_changed") or 0)),
            "refit_fired": bool((m.get("refit") or {}).get("fired")),
            "refit_rounds": int((m.get("refit") or {}).get("rounds") or 0), "recentred": bool(m.get("recentred"))}


def _g3_leverage(lev: dict) -> dict:
    return {"label": lev.get("label"), "flag": lev.get("label") == "flag", "reason": lev.get("reason"),
            "dropped": _plain(lev.get("dropped")), "R": lev.get("R"), "delta_total": lev.get("delta_total"),
            "delta_nats": lev.get("delta_nats")}


def g3_row(cid: str, entry: dict, *, head: str, data_dir: str) -> dict:
    """G3's row (T038; data-model "Gate rows", G3): one medium-pure v6 cohort (its shipped arrays checked against the
    pinned v6 manifest's checksum, `shipped_cohort`) fitted with profile_engine's J configuration (`profile_engine.fit`,
    unregistered), plus ll at the truth (`ll_at_truth`). The row: the claims per parameter (shape, lower, upper,
    point, labels), theta-hat, ll(theta-hat) and its program, ll(truth), the estimate (best point, gap, class), the
    re-centring record, the stage counts, J's N beside the fit's, the kappa ends, the leverage label and flag (the
    whole block kept apart), the CPU (`fit_cpu_s`: the FitResult's own count, the walker's; `fit_call_cpu_s`: the
    whole call with the leverage check and the floor report; `leverage_cpu_s`; `ll_truth_cpu_s`; `element_cpu_s`),
    host, CPU model, `sraging_from_deploy`, the deploy's `code_digest`, the phase (pilot or g3) and J's stored side as
    shipped (`j_stored`, for the record; G3 pairs with the pinned records themselves). A fit whose status is not ok is
    recorded as `fit_status` (the element worked); an element that fails is an error row."""
    row = _row(cid, "g3", entry, head)
    row.update(phase=entry.get("phase"), code_digest=entry.get("code_digest"), dev=bool(entry.get("dev")),
               cluster_key=entry.get("cluster_key"), j_stored=_plain(entry.get("j")))
    try:
        from sraging.calibrators import profile_engine
        truth = truth_theta(entry)
        row["truth"] = truth
        cohort = shipped_cohort(cid, entry, data_dir)
        row["n"] = getattr(cohort, "n", row.get("n"))
        c0 = cpu_self_and_children()
        fr = profile_engine.fit(cohort)
        row["fit_call_cpu_s"] = cpu_self_and_children() - c0
        row["fit_status"] = fr.status
        row["fit_cpu_s"] = (fr.timing or {}).get("cpu_s")
        diag = fr.diagnostics or {}
        if fr.status != "ok":
            row["fit_error"] = str(diag.get("exception"))[:500]
        else:
            est = diag.get("estimate") or {}
            lev = diag.get("leverage") or {}
            row.update({"claims": _g3_claims(fr),
                        "theta_hat": None if fr.theta_hat is None else {p: float(getattr(fr.theta_hat, p))
                                                                        for p in SR},
                        "ll_hat": None if fr.loglik is None else float(fr.loglik),
                        "ll_hat_program": est.get("loglik_program"),
                        "estimate": _plain({k: v for k, v in est.items() if k != "recentring"}),
                        "recentring": _plain(est.get("recentring")), "gap_nats": fr.gap_nats,
                        "all_starts_failed": bool(fr.all_starts_failed), "stages": _g3_stages(fr),
                        "N": (fr.mechanisms or {}).get("N"), "kappa_ends": _plain(diag.get("kappa_ends")),
                        "leverage": _g3_leverage(lev), "leverage_block": _plain(lev),
                        "leverage_cpu_s": (lev.get("cost") or {}).get("cpu_s"),
                        "archive_points": fr.archive_points})
        t0 = cpu_self_and_children()
        row["ll_truth"] = _plain(ll_at_truth(cohort, truth))
        row["ll_truth_cpu_s"] = cpu_self_and_children() - t0
    except Exception as ex:  # noqa: BLE001 -- a failed element is a row
        _failed(row, ex)
    row["element_cpu_s"] = cpu_self_and_children()
    return row


def g3_row_missing(row: dict) -> list[str]:
    """What keeps a G3 row from being paired: ["status"] for an element that failed; else "fit_status" for a fit whose
    status is not ok, plus each required field (G3_REQUIRED) that is absent (four claims for `claims`, a number for
    `ll_truth`). [] when the row is complete. Mechanics only: no value is judged."""
    if row.get("status") != "ok":
        return ["status"]
    out = [] if row.get("fit_status") == "ok" else ["fit_status"]
    for k in G3_REQUIRED:
        v = row.get(k)
        if k == "claims":
            bad = not isinstance(v, dict) or set(v) != set(SR)
        elif k == "ll_truth":
            bad = not isinstance(v, dict) or not isinstance(v.get("loglik"), (int, float))
        else:
            bad = v is None
        if bad:
            out.append(k)
    return out


MODES = ("g1", "pc1", "pc2", "g2a", "g2b", "g3")
#: each mode's row function, looked up at call time
ROW_FUNCS = {"g1": "g1_row", "pc1": "pc1_row", "pc2": "pc2_row", "g2a": "g2a_row", "g2b": "g2b_row", "g3": "g3_row"}


def _said(row) -> str:
    if row.get("status") != "ok":
        return f"error {row.get('error')}"
    if row.get("cell") == "g1":
        return f"equal {row.get('equal')}, first difference {row.get('first_difference')}"
    if row.get("cell") == "pc1":
        return f"re-fit fired {(row.get('refit') or {}).get('fired')}"
    if row.get("cell") == "pc2":
        return f"leverage {row.get('label')}, dropped age {row.get('dropped_age')}"
    if row.get("cell") == "g3":                       # status and CPU only: the pilot's rows are read for CPU (T038)
        return f"fit {row.get('fit_status')}, {row.get('fit_cpu_s') or 0.0:.0f} fit CPU-s"
    return "fitted"


def element_main(argv=None):
    """On a WEXAC node: `gate_006b.py element <mode> --panel P --wave W [--index I] --data DIR --out DIR` (mode g1, pc1,
    pc2, g2a or g2b). The I-th cohort of the wave file (1-based; default $LSB_JOBINDEX) and its row written to
    OUT/<cohort>.json, unless it is there already (a resubmitted wave skips what finished)."""
    import argparse
    ap = argparse.ArgumentParser(prog="gate_006b.py element")
    ap.add_argument("mode", choices=MODES)
    ap.add_argument("--panel", required=True)
    ap.add_argument("--wave", required=True)
    ap.add_argument("--index", type=int, default=None, help="1-based (default: $LSB_JOBINDEX)")
    ap.add_argument("--data", required=True, help="the shipped arrays: DATA/cohorts/<id>.npz")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    panel = json.load(open(a.panel))
    ids = [ln.strip() for ln in open(a.wave) if ln.strip()]
    cid = ids[(a.index if a.index is not None else int(os.environ["LSB_JOBINDEX"])) - 1]
    path = os.path.join(a.out, f"{cid}.json")
    if os.path.exists(path):
        print(f"{cid}: already written; skipped")
        return
    os.makedirs(a.out, exist_ok=True)
    row = globals()[ROW_FUNCS[a.mode]](cid, panel["cohorts"][cid], head=panel["head"], data_dir=a.data)
    write_atomic(path, row)
    print(f"{cid}: {a.mode} {row['status']}, {_said(row)}, {row['element_cpu_s']:.0f} CPU-s")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "element":
        sys.path[:0] = [os.path.join(REPO, "src")]            # the deploy's own src before any installed sraging
        element_main(sys.argv[2:])
    else:
        sys.exit("usage: gate_006b.py element g1|pc1|pc2|g2a|g2b|g3 --panel P --wave W [--index I] --data DIR "
                 "--out DIR")
