"""The leverage check on profile_engine's own objective (spec 006b T029; FR-026; constitution X; algorithms §13).

`check_engine` is `sraging.leverage.check_v033`'s flow on the engine in the fit's CONFIGURATION, with 003f's rule
unchanged (`sraging.leverage_rule.RULE`), and the same output shape, so `warnings.leverage_warnings`, the CLI and the
FitResult's consumers read it as they read profile_v033's:

- **terms, G and H** at theta-hat on an `Evaluator` built as the configuration's `CohortObjective` builds its own (the
  configuration's numerics and grid policy, the SR four free in v0.3.3's order, bdf2): ℓ_i, G = ∂ℓ_i/∂z by forward mode
  through the value march, and the total's Hessian by central differences of the value-and-gradient program (step
  `sraging.leverage.FD_STEP`), as `terms_and_derivatives_v033` does;
- **the refits** of the cohort without the top-influence row: profile_engine's own MLE stage
  (`walker.mle_stage`, the seed and the two starts of `walker.fit`, stopping before the profiles) and a warm start
  (the walker's bounded L-BFGS-B, `walker._lbfgs` with the MLE stage's options, from theta-hat). Each runs on the
  reduced cohort's own objective: its own grid by the same policy rule, the identity map's box, the configuration's
  exceptions setting;
- **every Δ** by the reduced objective's value at the exact z (`stages.ll_at`: the value program; its gradient
  program's value only where the value path's box check refuses a point an ulp outside the box);
- **g0**, the warm start's gain at theta-hat on the full data, and 003g's `not_assessed` (Naveh Da; DV-3), as for v033.

Reused by import from `sraging.leverage` (a claims-closure file, never edited from here): `influence`, `shifts`,
`ranking`, `share`, `gap_sd`, `_compare`, `label`, `not_assessed`, `_failed_reason`, `_z`, `_bounds`, `FD_STEP`,
`WARM_GAIN_TOL` and the quantity sets. Parameter vectors in the block are by name (constitution VIII); positional z
exists only at the jit and scipy boundary and at the reused functions' (PARAMS order).

The check never changes the fit: theta-hat, claims and the likelihood stay as they were. It never raises: a failure is
a labelled result. Its CPU is recorded in `cost`.
"""
from __future__ import annotations

import math
import platform
import time

import numpy as np

from sraging.cohort import Cohort
from sraging.engine.evaluator import Evaluator
from sraging.errors import UnsupportedOptionError
from sraging.inference import stages as S
from sraging.inference import walker as W
from sraging.inference.coords import SLOTS, ParameterMap, comparison_window
from sraging.inference.objective import SCHEME, SR_NAMES, CohortObjective
from sraging.leverage import (FD_STEP, PARAMS, QUANTITIES, QUANTITY_SETS, WARM_GAIN_TOL, _bounds, _compare,
                              _cpu_model, _failed_reason, _z, gap_sd, influence, label, not_assessed, ranking, share,
                              shifts)

#: the calibrator whose fits this check reads (named, not imported: the inference layer imports no calibrator)
CALIBRATOR = "profile_engine"
#: the check's own version (the block's `check_version`; `version` is the calibrator's, as in check_v033's block)
CHECK_VERSION = "006b/1"
#: the identity map's kappa box top (`ParameterMap.identity`; profile_engine's KAPPA_MAX)
KAPPA_MAX = 300.0

if tuple(PARAMS) != tuple(SR_NAMES):            # the reused pieces read z in PARAMS order: the objective's
    raise ImportError(f"sraging.leverage.PARAMS {PARAMS} is not the objective's order {SR_NAMES}")


def _by_name(vec) -> dict:
    return {p: float(x) for p, x in zip(PARAMS, vec)}


def _vec(by_name) -> np.ndarray:
    return np.asarray([float(by_name[p]) for p in PARAMS], float)


# ----------------------------------------------------------------------------------------- the reduced cohort
def without_row(cohort, drop_row):
    """The cohort without data row `drop_row` (0-based; None: the cohort itself): the other rows in order, the same
    delta (or continuous), name and time unit. A cohort with entry ages, a window or a per-row delta is refused (no
    configuration fits one)."""
    if drop_row is None:
        return cohort
    if cohort.has_features:
        raise UnsupportedOptionError("cohort", "the engine's leverage check drops a row of a plain cohort only (no "
                                     "entry ages, window or per-row delta)")
    j = int(drop_row)
    if not 0 <= j < cohort.n:
        raise IndexError(f"row {j} is not a row of a cohort of {cohort.n}")
    keep = np.arange(cohort.n) != j
    return Cohort.from_arrays(np.asarray(cohort.ages, float)[keep], np.asarray(cohort.events, int)[keep],
                              delta=cohort.delta, continuous=cohort.continuous,
                              name=f"{cohort.name} without row {j + 1}", time_unit=cohort.time_unit)


def box(cohort) -> dict:
    """The identity map's box by name (v0.3.3's `box_for(300)`), as the walker fits it."""
    return {c.name: c.box for c in ParameterMap.identity(cohort).coords}


def objective(cohort, config, drop_row=None):
    """(the configuration's CohortObjective on the cohort without `drop_row`, its box): its own grid by the
    configuration's policy, its numerics and exceptions setting."""
    c = without_row(cohort, drop_row)
    b = box(c)
    return CohortObjective(c, numerics=config.numerics, grid=config.grid, box=b, exceptions=config.exceptions), b


# ------------------------------------------------------------------------------------------ terms, G and H
def terms_and_derivatives(cohort, z, config) -> dict:
    """ℓ_i at z on the configuration's Evaluator (built as its CohortObjective builds it), G = ∂ℓ_i/∂z (forward mode
    through the value march) and the total's Hessian (central differences of the value-and-gradient program, step
    FD_STEP, symmetrised), as `leverage.terms_and_derivatives_v033` does at numerics v033."""
    import jax
    import jax.numpy as jnp
    ev = Evaluator(cohort, free=SR_NAMES, numerics=config.numerics, grid=config.grid, scheme=SCHEME)
    z = np.asarray(z, float)
    zz = jnp.asarray(z)
    terms = np.asarray(ev._terms(zz)[0], float)
    G = np.asarray(jax.jacfwd(lambda x: ev._terms(x)[0])(zz), float)
    H = np.zeros((z.size, z.size))
    for k in range(z.size):
        zp, zm = z.copy(), z.copy()
        zp[k] += FD_STEP
        zm[k] -= FD_STEP
        H[:, k] = (np.asarray(ev._vg(jnp.asarray(zp))[1]) - np.asarray(ev._vg(jnp.asarray(zm))[1])) / (2 * FD_STEP)
    H = 0.5 * (H + H.T)
    grad = np.asarray(ev._vg(jnp.asarray(z))[1], float)
    g = ev.grid
    return {"terms": terms, "G": G, "H": H, "gradient": grad, "hessian_source": "finite_difference",
            "inputs": {"t": np.asarray(cohort.ages, float), "box": box(cohort)},
            "grid": {"policy": g.policy, "policy_version": g.policy_version, "N": g.N}}


# ------------------------------------------------------------------- terms, G and H on any input layout (spec 007)
def evaluator_terms_and_derivatives(ev, x) -> dict:
    """Spec 007 T035 (research R9): `terms_and_derivatives`' recipe on an Evaluator already built, over ITS layout's
    inputs x (`ev.layout.names`: the SR four, then any free segment slot's log m): ℓ_i at x, G = ∂ℓ_i/∂x (forward mode
    through the value march), the total's Hessian over x (central differences of the value-and-gradient program, step
    FD_STEP, symmetrised) and the total's gradient. On an Evaluator built as `terms_and_derivatives` builds its own (the
    SR four free, no segments) it is that function's computation; `terms_and_derivatives` itself is unchanged."""
    import jax
    import jax.numpy as jnp
    names = tuple(ev.layout.names)
    x = np.asarray(x, float)
    if x.shape != (len(names),):
        raise ValueError(f"x must be a vector of the evaluator's {len(names)} inputs {names}, got shape {x.shape}")
    xx = jnp.asarray(x)
    terms = np.asarray(ev._terms(xx)[0], float)
    G = np.asarray(jax.jacfwd(lambda v: ev._terms(v)[0])(xx), float)
    H = np.zeros((x.size, x.size))
    for k in range(x.size):
        xp, xm = x.copy(), x.copy()
        xp[k] += FD_STEP
        xm[k] -= FD_STEP
        H[:, k] = (np.asarray(ev._vg(jnp.asarray(xp))[1]) - np.asarray(ev._vg(jnp.asarray(xm))[1])) / (2 * FD_STEP)
    H = 0.5 * (H + H.T)
    grad = np.asarray(ev._vg(jnp.asarray(x))[1], float)
    g = ev.grid
    return {"terms": terms, "G": G, "H": H, "gradient": grad, "hessian_source": "finite_difference",
            "inputs": {"names": names, "t": np.asarray(ev.cohort.ages, float)},
            "grid": {"policy": g.policy, "policy_version": g.policy_version, "N": g.N}}


def segmented_terms_and_derivatives(cohort, x, config, *, window, slots=SLOTS, evaluator=None) -> dict:
    """Spec 007 T035 (FR-021; research R9): a cohort's per-individual terms and their derivatives with respect to its
    OWN inputs x = (its SR log theta in v0.3.3's order, then each slot's log m) on a SegmentedCohortObjective's
    Evaluator: the SR four and `slots` free, the slots on the one `window` [t0, t1) (`objective.window_segments`), the
    configuration's numerics and grid policy, bdf2. `evaluator`: an Evaluator already built so (the comparison's
    compiled SegmentedCohortObjective's, which saves building the mesh again); it is checked against the cohort, the
    numerics, the inputs and the window, and refused by name when it differs. Returns `evaluator_terms_and_derivatives`'
    block, its `inputs` naming the slots and the window."""
    from sraging.inference.objective import SegmentedCohortObjective, window_segments
    slots = tuple(slots)
    names = SR_NAMES + slots
    win = comparison_window(window)
    if evaluator is None:
        evaluator = Evaluator(cohort, free=names, numerics=config.numerics, grid=config.grid, scheme=SCHEME,
                              segments=window_segments(win, slots))
    else:
        if isinstance(evaluator, SegmentedCohortObjective):
            evaluator = evaluator.evaluator
        if evaluator.cohort is not cohort:
            raise UnsupportedOptionError("evaluator", "the evaluator given was built on another cohort")
        if tuple(evaluator.layout.names) != names:
            raise UnsupportedOptionError("slots", f"the evaluator's inputs {tuple(evaluator.layout.names)} are not the "
                                         f"SR four and the slots {slots}")
        if evaluator.numerics != config.numerics:
            raise UnsupportedOptionError("numerics", f"the evaluator's numerics {evaluator.numerics!r} are not the "
                                         f"configuration's {config.numerics!r}")
        segs = evaluator.segments
        if segs is None or any(s.window is None or tuple(float(v) for v in s.window) != win for s in segs):
            raise UnsupportedOptionError("window", f"the evaluator's segments are not on the window {win}")
    out = evaluator_terms_and_derivatives(evaluator, x)
    out["inputs"].update(slots=slots, window=win)
    return out


# --------------------------------------------------------------------------------------------------- the refits
def refit_mle(cohort, drop_row, config) -> dict:
    """profile_engine's own MLE stage (`walker.mle_stage` in the configuration) on the cohort without `drop_row`."""
    c0 = time.process_time()
    try:
        r = W.mle_stage(ParameterMap.identity(without_row(cohort, drop_row)), config, kappa_max=KAPPA_MAX)
    except Exception as ex:  # noqa: BLE001 -- a failed refit is a result, never a silent "no flag"
        return {"status": "failed", "reason": f"{type(ex).__name__}: {str(ex)[:300]}", "theta": None, "z": None,
                "cpu_s": time.process_time() - c0}
    ok = r["status"] == "ok"
    return {"status": "ok" if ok else "failed", "reason": None if ok else r["status"],
            "theta": r["theta"] if ok else None, "z": r["z"] if ok else None, "loglik_stage": r.get("loglik"),
            "exc_counts": r.get("exc_counts"), "cpu_s": time.process_time() - c0}


def refit_warm(cohort, drop_row, z0, config) -> dict:
    """The walker's bounded L-BFGS-B (`walker._lbfgs`, the MLE stage's options and fallbacks) on the configuration's
    objective of the cohort without `drop_row` (None: the whole cohort, for g0), from z0 = theta-hat."""
    c0 = time.process_time()
    try:
        obj, b = objective(cohort, config, drop_row)
        bounds = [(math.log(b[p][0]), math.log(b[p][1])) for p in PARAMS]
        v, z, plateau = W._lbfgs(obj, obj.nll_grad, obj.nll, np.asarray(z0, float), bounds, W._LBFGS_MLE,
                                 dict(W._NM_MLE))
    except Exception as ex:  # noqa: BLE001 -- recorded; the other start may still stand
        return {"status": "failed", "reason": f"{type(ex).__name__}: {str(ex)[:300]}", "theta": None, "z": None,
                "cpu_s": time.process_time() - c0}
    ok = bool(np.isfinite(v))
    z = np.asarray(z, float)
    return {"status": "ok" if ok else "failed", "reason": None if ok else "non-finite objective",
            "theta": _by_name(np.exp(z)), "z": _by_name(z), "loglik_stage": float(-v), "plateau": bool(plateau),
            "n_grad": int(obj.n_g), "exc_counts": dict(obj.exc_counts), "cpu_s": time.process_time() - c0}


def reduced_loglik(cohort, drop_row, zs, config) -> list:
    """The configuration's objective of the cohort without `drop_row` at each z, at its exact bytes (`stages.ll_at`):
    a value, never an optimiser's stored one."""
    obj, _b = objective(cohort, config, drop_row)
    return [S.ll_at(obj, np.asarray(z, float))[0] for z in zs]


def g0(cohort, z, config) -> dict:
    """The warm start's gain at theta-hat on the FULL data (spec 003b FR-010.1), as `leverage.g0_v033`: the gain by
    the objective's value at the warm start's exact z. `_lbfgs` never returns a point worse than its start; a negative
    is recorded as it is (`below_start`)."""
    w = refit_warm(cohort, None, z, config)
    if w["status"] != "ok":
        return {"status": "failed", "reason": w["reason"], "cpu_s": w.get("cpu_s")}
    ll0, llw = reduced_loglik(cohort, None, [z, _vec(w["z"])], config)
    return {"status": "ok", "g0": llw - ll0, "below_start": bool(llw - ll0 < 0), "theta": w["theta"], "ll_ref": ll0,
            "ll_warm": llw, "cpu_s": w.get("cpu_s")}


def _drop(cohort, j, z, ages, events, rule, config) -> dict:
    """One drop: `leverage._drop_v033`'s rule on the configuration's refits and objective. The better refit by the
    reduced objective (the MLE stage unless the warm start beats it by more than WARM_GAIN_TOL) against theta-hat."""
    d = {"row": int(j) + 1, "age": float(ages[j]), "event": int(events[j])}
    refits = {"mle_stage": refit_mle(cohort, j, config), "warm": refit_warm(cohort, j, z, config)}
    d["refits"] = refits
    ok = {k: _vec(r["z"]) for k, r in refits.items() if r["status"] == "ok"}
    if not ok:
        d["refit"] = dict(refits["mle_stage"], start="mle_stage")
        return d
    lls = reduced_loglik(cohort, j, [z] + list(ok.values()), config)
    ll_ref, by = lls[0], dict(zip(ok, lls[1:]))
    fin = {k: v for k, v in by.items() if math.isfinite(v)}
    if "mle_stage" in fin and not ("warm" in fin and fin["warm"] > fin["mle_stage"] + WARM_GAIN_TOL):
        start = "mle_stage"
    elif fin:
        start = max(fin, key=fin.get)
    else:
        start = "mle_stage" if "mle_stage" in ok else "warm"
    d["refit"] = dict(refits[start], start=start)
    d.update(_compare(z, ok[start]))
    d.update(ll_ref=ll_ref, ll_new=by[start], ll_by_start=by)
    d["delta_total"] = by[start] - ll_ref
    d["delta_nats"] = d["delta_total"] / (ages.size - 1)
    d["labels"] = {s: label(d["R"][s], d["delta_total"], ratio=rule["ratio"],
                            delta_total_nats=rule["delta_total_nats"], fail_nats=rule["fail_nats"])
                   for s in QUANTITY_SETS}
    return d


# ------------------------------------------------------------------------------------------------------ the check
def theta_z(theta_hat, diagnostics):
    """(z, source): theta-hat's exact z when the fit reports it (`diagnostics.estimate.theta_z`) and exp of it is
    theta-hat, value for value; log theta-hat otherwise."""
    th = theta_hat.as_dict() if hasattr(theta_hat, "as_dict") else dict(theta_hat)
    est = (diagnostics or {}).get("estimate") or {}
    zs = est.get("theta_z")
    if zs is not None and len(zs) == len(PARAMS) and list(est.get("params") or PARAMS) == list(PARAMS):
        z = np.asarray(zs, float)
        ex = np.exp(z)                          # vectorised, as the walker makes theta from z (stages.theta_of)
        if all(float(ex[k]) == float(th[p]) for k, p in enumerate(PARAMS)):
            return z, "estimate.theta_z"
    return _z(theta_hat, False), "log(theta_hat)"


def check_engine(cohort, theta_hat, diagnostics, *, config, rule=None, fit_cpu_s=None, version=None) -> dict:
    """The leverage result of data-model.md (spec 003f) for one profile_engine fit in `config`, by 003f's rule: the
    influence ranking from the configuration's terms, then the top-influence row dropped and refitted. `version`: the
    calibrator's (the block's `version`, as check_v033's). Never raises: a failure is a labelled result."""
    from sraging.leverage_rule import RULE
    rule = dict(RULE if rule is None else rule)
    c0 = time.process_time()
    cfg = config.summary() if hasattr(config, "summary") else None
    out = {"version": version, "check_version": CHECK_VERSION, "label": "not_run", "reason": None, "rule": rule,
           "provenance": {"calibrator": CALIBRATOR, "version": version,
                          "configuration": getattr(config, "name", None), "config": cfg,
                          "host": platform.node(), "machine": platform.machine(), "cpu": _cpu_model(),
                          "library": None,
                          "terms": f"the engine at numerics {getattr(config, 'numerics', None)} on the "
                                   f"{getattr(getattr(config, 'grid', None), 'name', None)!r} grid policy",
                          "refits": "profile_engine's MLE stage (walker.mle_stage) and the walker's L-BFGS-B warm "
                                    "start, each on the reduced cohort's own grid by the same policy"}}
    try:
        if theta_hat is None:
            out.update(label="not_run", reason="no theta-hat to check")
            return out
        if not isinstance(config, W.Configuration):
            raise UnsupportedOptionError("config", f"config must be a walker Configuration, got "
                                         f"{type(config).__name__}")
        if cohort.has_features:
            raise UnsupportedOptionError("cohort", "the engine's leverage check fits a plain cohort only (no entry "
                                         "ages, window or per-row delta)")
        ages, events = np.asarray(cohort.ages, float), np.asarray(cohort.events, int)
        out["gap_sd"] = gap_sd(ages, events)
        z, out["z_source"] = theta_z(theta_hat, diagnostics)
        td = terms_and_derivatives(cohort, z, config)
        if td["terms"].size != ages.size:
            raise RuntimeError("the engine's terms do not keep the cohort's rows")
        out["grid"] = td["grid"]
        out["share"] = share(td["terms"], ages, events)
        lo, hi = _bounds(td["inputs"]["box"], False)
        inf = influence(td["G"], td["H"], z, lo, hi)
        sh = shifts(inf["DZ"], z)
        ranks = {s: ranking(sh, s) for s in QUANTITY_SETS}

        def who(j):                                 # rows are 1-based data rows, as in the floor report
            return {"row": int(j) + 1, "age": float(ages[j]), "event": int(events[j]),
                    "shift": {q: float(sh[q][j]) for q in QUANTITIES}}
        out["influence"] = {s: {"top": who(r["top"]), "median": who(r["median"]), "n_tied_top": r["n_tied"]}
                            for s, r in ranks.items()}
        hes = {k: inf[k] for k in ("eigenvalues", "min_eigenvalue", "min_relative", "n_negative", "condition",
                                   "n_cut", "n_kept", "rel_cut")}
        hes["free"] = {p: bool(inf["free"][k]) for k, p in enumerate(PARAMS)}
        hes["active"] = [PARAMS[k] for k in inf["active"]]
        hes["source"] = td["hessian_source"]
        out["influence"]["hessian"] = hes
        free = [k for k in range(z.size) if inf["free"][k]]
        out["at_theta_hat"] = {
            "log_distance_to_bounds": {p: [float(z[k] - lo[k]), float(hi[k] - z[k])] for k, p in enumerate(PARAMS)},
            "gradient": _by_name(td["gradient"]),
            "free_gradient_norm": float(np.linalg.norm(td["gradient"][free]))}
        out["at_theta_hat"]["free_gradient_per_individual"] = out["at_theta_hat"]["free_gradient_norm"] / cohort.n
        if inf["n_kept"] == 0:
            out.update(label="not_assessable", reason="no information direction survives the cut: the influence "
                                                      "ranking is empty, so no individual can be named")
            return out
        j = ranks[rule["quantities"]]["top"]
        main = _drop(cohort, j, z, ages, events, rule, config)
        out.update(dropped={k: main[k] for k in ("row", "age", "event")}, refit=main["refit"],
                   refits=main["refits"], n_tied_top=ranks[rule["quantities"]]["n_tied"])
        if "labels" not in main:
            out.update(label="failed", reason=f"both refits failed: {_failed_reason(main)}")
            return out
        out.update({k: main[k] for k in ("ratios", "R", "ll_ref", "ll_new", "ll_by_start", "delta_total",
                                         "delta_nats", "labels")})
        out["label"] = main["labels"][rule["quantities"]]
        if out["label"] == "failed":
            out["reason"] = _failed_reason(main)
        out["g0"] = g0(cohort, z, config)
        gn = out["at_theta_hat"]["free_gradient_norm"]
        if not_assessed(out["label"], out["g0"], gn, cohort.n):        # spec 003g FR-011 (Naveh Da; DV-3)
            from sraging.leverage_rule import G_CRIT_PER_IND
            out.update(label="not_assessed",
                       reason=f"the optimiser could not move from theta-hat: its warm start on the full data stopped "
                              f"where it began (g0 = 0) at a free-gradient norm of {gn:.3g} over {cohort.n} "
                              f"individuals ({gn / cohort.n:.3g} per individual > {G_CRIT_PER_IND:g}), so a refit "
                              f"without one row cannot be compared with it")
    except Exception as ex:  # noqa: BLE001 -- recorded; the fit is untouched
        out.update(label="not_run", reason=f"{type(ex).__name__}: {str(ex)[:300]}")
    finally:
        cpu = time.process_time() - c0
        out["cost"] = {"cpu_s": cpu, "share_of_fit": (cpu / fit_cpu_s) if fit_cpu_s else None}
    return out
