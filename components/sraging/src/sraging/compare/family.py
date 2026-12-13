"""The family of a comparison: its models fitted jointly, in order, on one mesh (spec 007 FR-010, FR-013; research R3,
R4).

`fit_family(design, config)` fits every model of the design's family (17 windowed, 12 chronic; or `models`, a subset,
for the null cell) in order of size. Each model starts from the best fitted model it contains, with its extra effects
at δ = 0: that point is feasible and has the smaller model's ℓ, so the larger model's ℓ̂ cannot be lower and Λ ≥ 0 holds
by construction up to search error. R-T (CODE before statistics): a model whose ℓ̂ comes back more than `rt_tol` below
the null or below its own start is refitted once, from the null's embedding with its start as the fallback, keeps the
better value, and is flagged.

Every model's map carries the arm's five slots on the one window (R3), and every model's JointObjective shares the two
cohorts' compiled objectives (`shared`), so a comparison compiles each cohort once. The control alone is fitted once
(joint mode) for Δℓ_C = ℓ̂_C,alone − the control's term at each fit; both are read on the shared control objective, so
they come from one program. In fixed mode θ_C is held at `theta_C` (the control-alone θ̂_C or a κ end; FR-012): the null
is evaluated, not fitted, and the other models fit the effects only.

Two starts where one start was measured to fall short (Naveh 2026-11-28, T048; the null cell's wave 0): the joint null
also starts from the pooled cohort's θ̂ (the arm alone's when the deltas differ), and every model with at least
SECOND_START_MIN effects (the ceiling) also starts from the null's embedding; the better fit is kept (the second only
when better by more than SECOND_START_TOL). n0's r030: the null from the control alone came back 6.45 nats below the
truth's ℓ; r048: the ceiling from the best single came back 1.01 nats (WEXAC) and 0.028 nats (Mac) short of the maximum
five other starts agree on.
"""
from __future__ import annotations

import math
import time

import numpy as np

from sraging.compare import decide as D
from sraging.errors import UnsupportedOptionError
from sraging.inference import walker as W
from sraging.inference.coords import SR_NAMES, ParameterMap
from sraging.inference.objective import JointObjective

RT_TOL = 0.01                                            # nats (the null cell's R-T; FR-024)
SECOND_START_MIN = 3                                     # effects: the ceiling (a 17-model family has no triples)
SECOND_START_TOL = 1e-6                                  # nats: the second start replaces the first only above this


def _log_theta(theta: dict) -> np.ndarray:
    return np.log(np.array([float(theta[p]) for p in SR_NAMES]))


def _start(pm, base_z: dict) -> dict:
    """A start over the map's free coordinates from a fitted model's named z: θ_C's from it, each effect's from it when
    that model had the effect, else 0."""
    free = [c.name for c in pm.coords if c.role != "fixed"]
    return {p: float(base_z.get(p, 0.0)) for p in free}


def second_null_cohort(design):
    """The joint null's second start's cohort: the control and the arm pooled (one delta), or the arm alone when the
    two cohorts' deltas differ."""
    from sraging import Cohort
    c, a = design.control, design.arm
    if float(np.asarray(c.delta)) != float(np.asarray(a.delta)):
        return a, "arm alone"
    return Cohort.from_arrays(np.concatenate([np.asarray(c.ages, float), np.asarray(a.ages, float)]),
                              np.concatenate([np.asarray(c.events, int), np.asarray(a.events, int)]),
                              delta=c.delta, name="pooled", time_unit=c.time_unit), "pooled"


def fit_family(design, config, *, models=None, theta_C=None, shared=None, make_objective=None, control_alone=None,
               pooled=None, rt_tol=RT_TOL, kappa_max=300.0) -> dict:
    """The design's models, fitted (module docstring). Returns {directions, mode, control_alone {theta, loglik},
    models {name: record}, rt {violations, n}, compile_s}; a record carries loglik, control_loglik, arm_loglik, z
    (named), theta_C, slot_values (the arm's m), Lambda (against the null), delta_l_C, status, fitted, start_from,
    restarts, rt_violation, cpu_s and mle_s."""
    dirs = tuple(design.directions)
    fam = list(models) if models is not None else D.family(dirs)
    if frozenset() not in fam:
        raise UnsupportedOptionError("models", "the family's fits need the null model (every Λ is against it)")
    fixed = design.mode == "fixed"
    if fixed and theta_C is None:
        raise UnsupportedOptionError("theta_C", "fixed mode holds θ_C at a given value (the control-alone θ̂_C or a κ "
                                     "end; FR-012): pass theta_C")
    if not fixed and theta_C is not None:
        raise UnsupportedOptionError("theta_C", "theta_C is fixed mode's; joint mode estimates θ_C with the arm")

    def pmap(S):
        return design.map(D.ordered(S), theta_C=theta_C if fixed else None)

    tc = time.perf_counter()
    if shared is None:
        jo = JointObjective(pmap(frozenset(dirs)), numerics=config.numerics, grid=config.grid,
                            exceptions=config.exceptions)
        shared = {"control": jo.objectives[0], "arm": jo.objectives[1]}
    compile_s = time.perf_counter() - tc
    if make_objective is None:
        def make_objective(pm):
            return JointObjective(pm, numerics=config.numerics, grid=config.grid, exceptions=config.exceptions,
                                  objectives=shared)
    if control_alone is None:
        if fixed:
            control_alone = {"theta": dict(theta_C)}
        else:
            m = W.mle_stage(ParameterMap.identity(design.control), config, kappa_max=kappa_max)
            if m["status"] != "ok":
                raise RuntimeError(f"the control-alone fit failed ({m['status']}): no start for the null")
            control_alone = {"theta": dict(m["theta"])}
    ca_theta = {p: float(control_alone["theta"][p]) for p in SR_NAMES}
    ca = {"theta": ca_theta, "loglik": -float(shared["control"].nll(_log_theta(ca_theta)))}
    second = None                                        # the joint null's second start (module docstring)
    if not fixed and frozenset() in fam:
        if pooled is None:
            co, what = second_null_cohort(design)
            m2 = W.mle_stage(ParameterMap.identity(co), config, kappa_max=kappa_max)
            pooled = {"theta": dict(m2["theta"]), "from": what} if m2["status"] == "ok" else None
        if pooled is not None:
            second = (pooled.get("from", "pooled"), {p: float(pooled["theta"][p]) for p in SR_NAMES})

    records, zs = {}, {}
    violations = []
    order = sorted(fam, key=lambda S: (len(S), D.family(dirs).index(S) if S in D.family(dirs) else 99))
    for S in order:
        nm = D.name(S, dirs)
        pm = pmap(S)
        obj = make_objective(pm)
        fr = W._Frame(pm)
        c0 = time.process_time()
        if not fr.free:                                   # fixed mode's null: evaluated at θ_C, nothing to fit
            z_hat = fr.base.copy()
            out = {"status": "ok", "z_hat": z_hat, "loglik": -float(obj.nll(z_hat)), "mle_s": 0.0}
            start_from, restarts, fitted, starts = None, 0, False, []
        else:
            alt = []
            if not S:
                start_from = floor_from = "control alone"
                z0 = _start(pm, dict(zip(SR_NAMES, _log_theta(ca_theta))))
                if second is not None:
                    alt.append((second[0], _start(pm, dict(zip(SR_NAMES, _log_theta(second[1]))))))
            else:
                subs = [T for T in records_sets(records, dirs) if T < S]
                T = max(subs, key=lambda T: records[D.name(T, dirs)]["loglik"])
                start_from = floor_from = D.name(T, dirs)
                z0 = _start(pm, zs[start_from])
                if len(S) >= SECOND_START_MIN and "null" in zs and start_from != "null":
                    alt.append(("null embedding", _start(pm, zs["null"])))
            out = W.joint_mle_stage(pm, config, z0=z0, obj=obj, kappa_max=kappa_max)
            starts = [{"from": start_from, "status": out["status"], "loglik": out.get("loglik")}]
            for nm_alt, z_alt0 in alt:
                o2 = W.joint_mle_stage(pm, config, z0=z_alt0, obj=obj, kappa_max=kappa_max)
                starts.append({"from": nm_alt, "status": o2["status"], "loglik": o2.get("loglik")})
                if o2["status"] == "ok" and (out["status"] != "ok" or o2["loglik"] > out["loglik"] + SECOND_START_TOL):
                    out, start_from, z0 = o2, nm_alt, z_alt0
            restarts, fitted = 0, True
            ll0 = records[floor_from]["loglik"] if S else None
            low = (out["status"] != "ok" or (S and (out["loglik"] < records["null"]["loglik"] - rt_tol
                                                     or out["loglik"] < ll0 - rt_tol)))
            if low and S:
                violations.append(nm)
                again = W.joint_mle_stage(pm, config, z0=_start(pm, zs["null"]), z_alt=z0, obj=obj,
                                          kappa_max=kappa_max)
                restarts = 1
                if again["status"] == "ok" and (out["status"] != "ok" or again["loglik"] > out["loglik"]):
                    out = again
        cpu = time.process_time() - c0
        if out["status"] != "ok":
            records[nm] = {"status": out["status"], "fitted": fitted, "start_from": start_from, "restarts": restarts,
                           "starts": starts, "rt_violation": nm in violations, "loglik": float("nan"), "cpu_s": cpu}
            continue
        z_hat = np.asarray(out["z_hat"], float)
        zs[nm] = {p: float(z_hat[k]) for k, p in enumerate(pm.names)}
        ll_c = -float(shared["control"].nll(pm.cohort_log_theta(z_hat, 0)))
        ll_t = -float(shared["arm"].nll(pm.cohort_inputs(z_hat, 1)))
        records[nm] = {"status": "ok", "fitted": fitted, "loglik": float(out["loglik"]), "control_loglik": ll_c,
                       "arm_loglik": ll_t, "z": zs[nm], "theta_C": dict(zip(SR_NAMES, np.exp(pm.cohort_log_theta(z_hat, 0)).tolist())),
                       "slot_values": pm.slot_values(z_hat).get("arm"), "delta_l_C": ca["loglik"] - ll_c,
                       "start_from": start_from, "starts": starts, "restarts": restarts, "rt_violation": nm in violations,
                       "cpu_s": cpu, "mle_s": float(out.get("mle_s", 0.0))}
    null_ll = records["null"]["loglik"]
    for nm, r in records.items():
        r["Lambda"] = None if nm == "null" or not math.isfinite(r["loglik"]) else 2.0 * (r["loglik"] - null_ll)
    return {"directions": dirs, "mode": design.mode, "control_alone": ca, "models": records,
            "rt": {"violations": violations, "n": len(violations)}, "compile_s": compile_s,
            "theta_C_fixed": dict(theta_C) if fixed else None}


def records_sets(records: dict, dirs) -> list:
    """The fitted models (status ok) as direction sets."""
    return [D.from_name(nm, dirs) for nm, r in records.items() if r.get("status") == "ok"]
