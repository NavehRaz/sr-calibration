"""One comparison, end to end (spec 007 FR-010–FR-020, FR-034; tasks T022, T027; research R4–R10).

`run_comparison(design)` takes a checked ComparisonDesign (sraging.compare.effects.design) and returns a
ComparisonResult:

1. the control alone (its MLE stage), the start of the null and the reference for Δℓ_C;
2. joint mode (the default, reported): the family fitted jointly (compare.family); fixed mode (on request): the arm's
   models at θ̂_C and at both κ ends (compare.fixed), the θ̂_C run reported, with its METHOD label;
3. the decision (compare.decide), with the omnibus's calibration source;
4. the intervals (compare.claims.intervals_to_run): each δ walked by the walker's joint profile stage in its model's
   map, where that δ is the one claimed coordinate (θ_C and the other effects nuisance), read at 3.8415 into a claim;
5. the leverage check on both cohorts (compare.leverage, T036);
6. labels (MODEL, CODE, METHOD) and provenance.

Calibration and coverage (FR-014, FR-018): NULL_CELL holds the null cell's design and the omnibus size N1 measured
there. A joint comparison at exactly that design reads "measured at a male-control ITP design, size 11/475" and
"coverage measured at: …"; every other design reads "not measured at this design" and "experimental".
"""
from __future__ import annotations

import dataclasses
import math
import platform
import sys

import numpy as np

from sraging.compare import claims as CL
from sraging.compare import decide as D
from sraging.compare import engine as EN
from sraging.compare import family as F
from sraging.compare import fixed as FX
from sraging.compare.result import ComparisonResult
from sraging.compat.v033.fp_gof import profile_ci
from sraging.inference import walker as W
from sraging.inference.coords import ParameterMap

#: the null cell's design and measured omnibus size (FR-014, FR-018), as spec 007's N1 measured them
#: (tests/acceptance/results/n1_007.json, 2026-12-05; test_results_007 checks these against the record): joint X 11 of
#: 475 against chi2_5's 0.95 point (R-F fails low, a MODEL fact: the size is stated, never "alpha = 0.05"); the coverage
#: of delta = 0 by a single's interval in its own model at R-C's 440/475 for eta, beta, epsilon and A (kappa reported)
NULL_CELL = {"label": "a male-control ITP design", "size": "11/475",
             "design": {"control": "C2010_M", "n_C": 300, "n_arm": 150, "window": [273.9375, math.inf], "delta": 1.0,
                        "time_unit": "days"}}


def _cohort_dict(c) -> dict:
    ages, ev = np.asarray(c.ages), np.asarray(c.events)
    return {"name": c.name, "n": int(ages.size), "n_censored": int(np.sum(ev == 0)), "delta": c.delta,
            "time_unit": getattr(c, "time_unit", None)}


def design_dict(d) -> dict:
    return {"control": _cohort_dict(d.control), "arm": _cohort_dict(d.arm), "window": [float(d.window[0]),
                                                                                      float(d.window[1])],
            "mode": d.mode, "directions": list(d.directions), "n_C": int(np.asarray(d.control.ages).size),
            "n_arm": int(np.asarray(d.arm.ages).size), "delta": d.arm.delta, "time_unit": getattr(d.arm, "time_unit",
                                                                                                   None)}


def calibration_source(dd: dict) -> str:
    if NULL_CELL and dd["mode"] == "joint" and CL.design_matches(dd, NULL_CELL["design"]):
        return f"measured at {NULL_CELL['label']}, size {NULL_CELL['size']}"
    return D.NOT_MEASURED


def _profile_map(d, model_set, direction, theta_C=None) -> ParameterMap:
    """The model's map with δ_direction the one claimed coordinate: θ_C and the model's other effects nuisance."""
    pm = d.map(D.ordered(model_set), theta_C=theta_C)
    want = f"delta_{direction}"
    coords = tuple(dataclasses.replace(c, role="claimed") if c.name == want
                   else (dataclasses.replace(c, role="nuisance") if c.role in ("effect", "claimed") else c)
                   for c in pm.coords)
    return dataclasses.replace(pm, coords=coords)


#: an interval end is refined on the profile itself after the walk (T031, Naveh 2026-11-27): profile_ci's
#: √deviance-vs-log-value interpolant assumes an interior quadratic maximum and reads a box-edge maximum's ends early
#: (K1's δ_A: 0.013 in δ; parity's 20 box-edge ends: all inward, up to 0.019 in log m)
END_TOL_NATS = 1e-3
END_MAX_EVALS = 16
THRESHOLD_NATS = 1.920729410347062           # 3.8415 / 2: profile_ci's 95 % threshold in ℓ


def bracket(nodes, end, side, thr):
    """The walker's nodes [value, loglik, full z | None] around a finite `end` on `side` ("lo" or "hi") of the profile's
    maximum: (inside node, outside node), adjacent, with loglik >= thr inside and < thr outside; None when the nodes do
    not bracket it."""
    pts = sorted((n for n in nodes if n[1] is not None and math.isfinite(n[1])), key=lambda n: n[0])
    if not pts:
        return None
    k = max(range(len(pts)), key=lambda j: pts[j][1])
    seq = pts[k:] if side == "hi" else pts[:k + 1][::-1]
    for a, b in zip(seq, seq[1:]):
        if a[1] >= thr > b[1]:
            return a, b
    return None


def refine_end(prof, inside, outside, thr, *, tol=END_TOL_NATS, max_evals=END_MAX_EVALS) -> dict:
    """The root of prof(v) − thr between an inside node and an outside node, in log v, on FRESH profile values
    (Illinois regula falsi): `prof(value, z_start) -> (loglik, z)`. A bracket end whose fresh value lands on the wrong
    side is moved outward (the outside end, up to 4 steps of its bracket width) or reported. Returns {value, loglik,
    residual_nats, n_evals, status}."""
    n = 0
    xa, xb = math.log(inside[0]), math.log(outside[0])
    la, za = prof(inside[0], inside[2])
    lb, zb = prof(outside[0], outside[2])
    n += 2
    if not (math.isfinite(la) and la >= thr):
        return {"value": None, "loglik": la, "residual_nats": None, "n_evals": n, "status": "inside node not inside"}
    step = xb - xa
    while math.isfinite(lb) and lb >= thr and n < max_evals:
        if abs(xb + step) > 2.9958:                       # the effect box, ln 20
            return {"value": None, "loglik": lb, "residual_nats": None, "n_evals": n, "status": "no crossing in box"}
        xa, la, za = xb, lb, zb
        xb += step
        lb, zb = prof(math.exp(xb), za)
        n += 1
    if not (math.isfinite(lb) and lb < thr):
        return {"value": None, "loglik": lb, "residual_nats": None, "n_evals": n, "status": "outside node not outside"}
    fa, fb, side_ = la - thr, lb - thr, 0
    x, lx = xa, la
    while n < max_evals:
        x = xb - fb * (xb - xa) / (fb - fa)
        lx, zx = prof(math.exp(x), za if abs(x - xa) <= abs(x - xb) else zb)
        n += 1
        fx = lx - thr
        if not math.isfinite(fx):
            return {"value": None, "loglik": lx, "residual_nats": None, "n_evals": n, "status": "non-finite profile"}
        if abs(fx) <= tol or abs(xb - xa) <= 1e-6:
            return {"value": math.exp(x), "loglik": lx, "residual_nats": fx, "n_evals": n, "status": "ok"}
        if fx * fb < 0:
            xa, fa, za = xb, fb, zb
            side_ = 0
        else:
            fa = fa / 2.0 if side_ == -1 else fa
            side_ = -1
        xb, fb, zb = x, fx, zx
    return {"value": math.exp(x), "loglik": lx, "residual_nats": lx - thr, "n_evals": n, "status": "max evals"}


def refine_ends(pr0, nodes, solver_factory) -> tuple:
    """profile_ci's result with each finite end refined on the profile (`refine_end`), from the walker's nodes; the
    unrefined ends are kept by the caller. `solver_factory()` builds the walker's node solve once, on first need."""
    pr, out = dict(pr0), {}
    if not nodes or not any(n[2] is not None for n in nodes):
        return pr, {"status": "not run", "reason": "the walk carries no nodes with their z"}
    thr = max(n[1] for n in nodes if n[1] is not None and math.isfinite(n[1])) - THRESHOLD_NATS
    solver = None
    for side in ("lo", "hi"):
        e = pr0.get(f"ci_{side}")
        if e is None or not math.isfinite(e):
            continue
        b = bracket(nodes, e, side, thr)
        if b is None:
            out[side] = {"status": "no bracket", "from_profile_ci": e}
            continue
        solver = solver or solver_factory()
        r = refine_end(solver, b[0], b[1], thr)
        out[side] = {**r, "from_profile_ci": e, "bracket": [b[0][0], b[1][0]]}
        if r["status"] in ("ok", "max evals") and r["value"] is not None:
            pr[f"ci_{side}"] = r["value"]
    return pr, {"status": "ok", "threshold": thr, "ends": out}


def profile_effect(d, config, direction, model_name, *, theta_C=None, kappa_max=300.0) -> dict:
    """δ_direction's interval in `model_name`'s map, by the walker's joint profile stage (FR-016)."""
    S = D.from_name(model_name, d.directions)
    pm = _profile_map(d, S, direction, theta_C)
    res = W.fit(pm, config, kappa_max=kappa_max)
    name = f"delta_{direction}"
    if res.get("status") != "ok":
        return {"status": res.get("status"), "pr": {"verdict": "insufficient", "ci_lo": float("nan"),
                                                     "ci_hi": float("nan")}, "delta_hat": float("nan")}
    nodes = (res.get("profiles") or {}).get(name) or []
    rows = [{"value": float(n["value"]), "loglik": float(n["loglik"])} for n in nodes] if nodes and isinstance(
        nodes[0], dict) else [{"value": float(v), "loglik": float(ll)} for v, ll, *_ in nodes]
    pr0 = profile_ci(rows) if rows else {"verdict": "insufficient", "ci_lo": float("nan"), "ci_hi": float("nan")}
    walked = ((res.get("walked") or {}).get(name) or {}).get("nodes") or []
    z_hat = res.get("z_hat")
    pr, refinement = (refine_ends(pr0, walked, lambda: W.profile_value_solver(pm, config, name, z_hat=z_hat))
                      if rows and z_hat is not None else (dict(pr0), {"status": "not run", "reason": "no walk"}))
    theta = res.get("theta") or {}
    m_hat = float(theta[name]) if name in theta else float("nan")
    return {"status": "ok", "pr": pr, "pr_nodes": pr0, "end_refinement": refinement,
            "delta_hat": math.log(m_hat) if m_hat > 0 else float("nan"),
            "loglik": res.get("loglik"), "walker_ci": (res.get("ci") or {}).get(f"{name}@0.95")}


def _provenance(config) -> dict:
    from sraging import provenance as P
    return {"comparator": {"name": EN.NAME, "version": EN.VERSION}, "configuration": config.summary(),
            "deviation_from_J": EN.DEVIATION_FROM_J, "numerics": config.numerics, "grid_policy": config.grid.name,
            "stages": dict(config.stages), "package": {"version": P._version("sraging"), **P._git()},
            "libraries": {"python": sys.version.split()[0], **{k: P._version(k) for k in ("numpy", "scipy", "jax")}},
            "host": {"platform": platform.platform(), "node": platform.node()}}


def run_comparison(d, config=None, *, kappa_max=300.0) -> ComparisonResult:
    config = config or EN.J_MINUS_WIDEN
    dd = design_dict(d)
    ca = W.mle_stage(ParameterMap.identity(d.control), config, kappa_max=kappa_max)
    if ca["status"] != "ok":
        return ComparisonResult(status="search_failed", design=dd, hypotheses={}, control_alone={"status": ca["status"]},
                                decision={}, effects=[], fixed=None, leverage={"control": {}, "arm": {}},
                                coverage=CL.EXPERIMENTAL, labels=[{"kind": "CODE", "text": "the control-alone fit "
                                                                    f"failed: {ca['status']}"}],
                                provenance=_provenance(config))
    theta_hat = dict(ca["theta"])
    labels = []
    fixed_block, theta_fixed = None, None
    if d.mode == "joint":
        fam = F.fit_family(d, config, control_alone={"theta": theta_hat}, kappa_max=kappa_max)
        labels.append({"kind": "METHOD", "text": "joint mode (reported): θ_C estimated with the arm, every model on one "
                                                 "mesh; configuration J minus widen (" + EN.DEVIATION_FROM_J + ")"})
    else:
        ends = FX.kappa_ends(d.control, config, kappa_max=kappa_max)
        fx = FX.fit_fixed(d, config, theta_hat=theta_hat, kappa_ends=ends, kappa_max=kappa_max)
        fam = fx["runs"]["theta_C_hat"]
        theta_fixed = theta_hat
        fixed_block = {"kappa_ends": fx["kappa_ends"], "decisions": fx["decisions"],
                       "runs": {k: {n: {kk: r.get(kk) for kk in ("loglik", "arm_loglik", "Lambda", "status")}
                                    for n, r in v["models"].items()} for k, v in fx["runs"].items()},
                       "method_label": fx["method_label"]}
        labels.append(fx["method_label"])
    if fam["rt"]["n"]:
        labels.append({"kind": "CODE", "text": f"R-T: {fam['rt']['n']} model(s) came back below the null or their "
                                               f"start and were refitted once: {fam['rt']['violations']}"})
    models = fam["models"]
    ok = all(r["status"] == "ok" for r in models.values())
    decision = None
    if ok:
        ll = {D.from_name(n, d.directions): r["loglik"] for n, r in models.items()}
        decision = D.decide(ll, directions=d.directions, calibration_source=calibration_source(dd))
    effects = []
    if decision is not None:
        for p, model_name in CL.intervals_to_run(decision, d.intervals, d.directions):
            pe = profile_effect(d, config, p, model_name, theta_C=theta_fixed, kappa_max=kappa_max)
            label = CL.EXPERIMENTAL if d.mode == "fixed" else CL.claim_label(dd, model_name,
                                                                             (NULL_CELL or {}).get("design"))
            note = None
            if p == "beta":
                c = CL.effect_claim(p, model_name, pe["delta_hat"], pe["pr"], label=label)
                note = CL.beta_negligible_note(beta_C_hat=theta_hat["beta"],
                                               beta_floor=W._Frame(ParameterMap.identity(d.control)).box["beta"][0],
                                               delta_hi=c["hi"])
            effects.append(CL.effect_claim(p, model_name, pe["delta_hat"], pe["pr"], label=label, note=note))
    from sraging.compare import leverage as LV
    lev = LV.comparison_leverage(d, config, models, decision, theta_C=theta_fixed) if ok else {
        "control": {"status": "not run", "reason": "the family's search failed"}, "arm": {"status": "not run"}}
    coverage = CL.EXPERIMENTAL if d.mode == "fixed" else CL.coverage_label(dd, (NULL_CELL or {}).get("design"))
    hyps = {n: {k: r.get(k) for k in ("loglik", "control_loglik", "arm_loglik", "Lambda", "delta_l_C", "status",
                                       "fitted", "start_from", "restarts", "rt_violation", "cpu_s", "slot_values",
                                       "theta_C")} for n, r in models.items()}
    return ComparisonResult(status="ok" if ok else "search_failed", design=dd, hypotheses=hyps,
                            control_alone={"theta": theta_hat, "loglik": fam["control_alone"]["loglik"]},
                            decision=decision.to_dict() if decision else {}, effects=effects, fixed=fixed_block,
                            leverage=lev, coverage=coverage, labels=labels, provenance=_provenance(config))
