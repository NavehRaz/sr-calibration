"""The leverage check on both cohorts of a comparison (spec 007 FR-021, T036; research R9; data-model "LeverageBlock";
constitution X's 003f rule).

For the REPORTED model -- the decision's selected set's (`decide.name(selected)`), or the null H_∅ when no change was
detected or there is no decision -- at its fitted z (`models[name]["z"]`), for each cohort j (control, arm):

1. **terms**: cohort j's ℓ_i, G_j = ∂ℓ_i/∂x_j and H_j over its OWN inputs x_j = A_j z + b_j
   (`ParameterMap.cohort_inputs`), on the comparison's compiled per-cohort objective: the control's plain one (its SR
   log θ; `inference.leverage.evaluator_terms_and_derivatives`), the arm's segmented one (its SR log θ, then the five
   slots' log m on the window; `inference.leverage.segmented_terms_and_derivatives`).
2. **influence**: the joint one-step shift ΔZ_i = -I⁻¹ A_jᵀ g_i, I = -Σ_k A_kᵀ H_k A_k the joint information on the
   free coordinates (a fixed coordinate, or one at its box bound, never moves): the closure's `influence` on G_j A_j
   and the joint H. The shifts are carried to the flag quantities of θ_C (the control's rows) and of θ_T after t0
   (log θ_T = log θ_C + log m on the four SR names: the arm's SR rows plus its seg:η..seg:κ rows; A's m moves no θ) by
   the closure's `shifts`. An individual's score is its larger move of the two (`ranking` on the larger-magnitude
   shift per quantity), and the most influential individual is `ranking`'s top under the rule's quantity set.
3. **the drop**: that individual is removed from cohort j (`inference.leverage.without_row`), the other cohort is kept
   as it was, and the reported model is refitted jointly, twice, on the reduced pair's JointObjective (the other
   cohort's compiled objective reused): the joint MLE stage from the standard start (STANDARD_START) and a warm start
   from θ̂'s exact z (`walker.joint_mle_stage`: the MLE stage's L-BFGS-B options and fallbacks). Every value is the
   reduced objective's at the exact z (`stages.ll_at`); the joint MLE stage is kept unless the warm start beats it by
   more than WARM_GAIN_TOL (`inference.leverage._drop`'s rule).
4. **the flag**: X's 003f rule (`sraging.leverage_rule.RULE` through the closure's `label`), R the larger of θ_C's and
   θ_T's ratio over the rule's quantities (η/ε, r̄/η, η, ε) and the gain in total nats on the reduced objective: "flag"
   when R > 1.5 and the gain > 1.92, "flat_valley_slide" when R > 1.5 at a smaller gain, "failed" when the refit ends
   more than 0.1 nats below θ̂ (never a pass). The δ moves (before, after, ratio) are reported and never flagged: no
   rule for δ moves is validated. The decision is not re-tested (FR-021): only the reported model is refitted.

Fixed mode (`theta_C` given): θ_C is held at the control-alone fit, so no control individual enters the reported fit's
free coordinates; the control's block says so (FIXED_CONTROL) and the arm's check runs on the effects alone (θ_C's
ratios are 1).

Each block (`LEVERAGE_FIELDS`): status ("ok" | "failed" | "not run" | "not_assessable"), reason, label, flag (True
exactly when the label is "flag"; False is never a pass on its own, read `status`), index (the 0-based row of the
dropped individual in its cohort), row (1-based), age, event, influence, share, gap_sd, refit_from ("joint_mle" |
"warm"), moved ({theta_C, theta_T: ratios and R per quantity set; R: the larger}), gain_nats, delta_moves, refits,
cpu_s (the block's own drop) and setup_cpu_s (the objectives and derivatives both blocks share, stated in each; do not
add them). The check never changes the comparison and never raises: a failure is a labelled block.
"""
from __future__ import annotations

import dataclasses
import math
import time
from collections.abc import Mapping

import numpy as np

from sraging.compare import decide as D
from sraging.inference import leverage as IL
from sraging.inference import stages as S
from sraging.inference import walker as W
from sraging.inference.coords import SR_NAMES
from sraging.inference.objective import INERT_BOX, CohortObjective, JointObjective, SegmentedCohortObjective
from sraging.leverage import (QUANTITIES, QUANTITY_SETS, WARM_GAIN_TOL, _compare, gap_sd, influence, label, ranking,
                              share, shifts)

#: the check's version (each block's `check_version`)
CHECK_VERSION = "007/1"
#: the comparison map's cohort labels, in its order
LABELS = ("control", "arm")
#: the arm's slots that move theta (seg:A changes the clock's rate, not theta)
THETA_SLOTS = tuple(f"seg:{p}" for p in SR_NAMES)
#: the refits, by the name a block's `refit_from` gives
REFIT_STARTS = ("joint_mle", "warm")
#: the joint MLE stage's start (each block's `standard_start`)
STANDARD_START = ("the walker's joint MLE stage start, walker.JOINT_START_RULE (as walker.fit starts a joint map), on "
                  "the reduced pair's map of the reported model: each cohort's single MLE stage mapped into z by least "
                  "squares on log theta, each effect at its box's middle (delta = 0), the curve-fit seeds mapped "
                  "likewise as the fallback start (z_alt); it reads nothing of theta-hat")
#: the control's block in fixed mode
FIXED_CONTROL = ("fixed mode holds theta_C at the control-alone fit (theta_C given): the reported fit's free "
                 "coordinates are the arm's effects, which no control individual enters, so no control individual can "
                 "be dropped and refitted in it; the control's leverage in fixed mode is the control-alone fit's, which "
                 "this check does not run")
#: every block carries these keys (data-model "LeverageBlock")
LEVERAGE_FIELDS = ("cohort", "check_version", "model", "status", "reason", "label", "flag", "index", "row", "age",
                   "event", "influence", "share", "gap_sd", "refit_from", "moved", "gain_nats", "delta_moves", "refits",
                   "rule", "standard_start", "cpu_s", "setup_cpu_s")


# ---------------------------------------------------------------------------------------------- the reported model
def reported_model(design, decision) -> str:
    """The decision's selected set's model name, or "null" (H_∅) when no change was detected or there is no decision.
    `decision`: a `decide.Decision` or its `to_dict()`."""
    if decision is None:
        return "null"
    sel = decision.get("selected") if isinstance(decision, Mapping) else getattr(decision, "selected", ())
    return D.name(frozenset(sel or ()), design.directions)


def model_map(design, name, *, theta_C=None):
    """The model's map on the design (fixed mode: theta_C held at `theta_C`)."""
    return design.map(D.ordered(D.from_name(name, design.directions)), theta_C=theta_C)


# --------------------------------------------------------------------------------- the projection through A_j^T
def cohort_matrix(pm, j) -> np.ndarray:
    """Cohort j's rows of A (its SR rows, then its slot rows): x_j = A_j z + b_j."""
    return np.asarray(pm.A[list(pm.cohort_rows(j))], float)


def _arm(pm) -> int:
    return pm.labels.index("arm")


def theta_T_matrix(pm) -> np.ndarray:
    """4 x len(z): log theta_T after t0 is this matrix times z (plus b): the arm's SR rows plus its seg:p rows for p in
    the SR four (seg:A moves no theta)."""
    j = _arm(pm)
    nr = len(SR_NAMES)
    B = np.array(pm.A[nr * j:nr * j + nr], float)
    for r, s_ in enumerate(THETA_SLOTS):
        if s_ in pm.slots[j]:
            B[r] += pm.A[pm.slot_rows[j][pm.slots[j].index(s_)]]
    return B


def theta_C_log(pm, z) -> np.ndarray:
    """log theta_C at z: the control's SR rows (term by term, `ParameterMap.cohort_log_theta`)."""
    return pm.cohort_log_theta(np.asarray(z, float), pm.labels.index("control"))


def theta_T_log(pm, z) -> np.ndarray:
    """log theta_T after t0 at z: the arm's SR log theta plus its seg:eta..seg:kappa slots' log m."""
    j = _arm(pm)
    x = pm.cohort_inputs(np.asarray(z, float), j)
    out = np.array(x[:len(SR_NAMES)], float)
    for r, s_ in enumerate(THETA_SLOTS):
        if s_ in pm.slots[j]:
            out[r] = out[r] + x[len(SR_NAMES) + pm.slots[j].index(s_)]
    return out


def joint_hessian(pm, hessians: Mapping) -> np.ndarray:
    """sum_k A_k^T H_k A_k over the cohorts given ({label: H_k over that cohort's inputs})."""
    n = len(pm.coords)
    H = np.zeros((n, n))
    for j, lab in enumerate(pm.labels):
        Hk = hessians.get(lab)
        if Hk is not None:
            A = cohort_matrix(pm, j)
            H += A.T @ np.asarray(Hk, float) @ A
    return H


def influence_bounds(pm, z):
    """(lo, hi) in z for the closure's `influence`: each coordinate's box, a fixed coordinate pinned at its z (lo = hi),
    so it is never free."""
    zb = pm.z_bounds()
    z = np.asarray(z, float)
    lo = np.array([float(z[k]) if c.role == "fixed" else zb[c.name][0] for k, c in enumerate(pm.coords)])
    hi = np.array([float(z[k]) if c.role == "fixed" else zb[c.name][1] for k, c in enumerate(pm.coords)])
    return lo, hi


def cohort_influence(pm, z, j, G, H_z, *, set_name="all4") -> dict:
    """Cohort j's individuals' joint shifts (module docstring, step 2): {influence (the closure's block), DZ (n_j x
    len(z)), shift {theta_C, theta_T: {quantity: per individual}}, rank (`ranking` on the larger move of the two)}."""
    z = np.asarray(z, float)
    lo, hi = influence_bounds(pm, z)
    inf = influence(np.asarray(G, float) @ cohort_matrix(pm, j), H_z, z, lo, hi)
    DZ = inf["DZ"]
    nr = len(SR_NAMES)
    jc = pm.labels.index("control")
    sC = shifts(DZ @ np.asarray(pm.A[nr * jc:nr * jc + nr], float).T, theta_C_log(pm, z))
    sT = shifts(DZ @ theta_T_matrix(pm).T, theta_T_log(pm, z))
    comb = {q: np.where(np.abs(sC[q]) >= np.abs(sT[q]), sC[q], sT[q]) for q in QUANTITIES}
    return {"influence": inf, "DZ": DZ, "shift": {"theta_C": sC, "theta_T": sT},
            "rank": ranking(comb, set_name) if DZ.shape[0] else None}


def moved(pm, z_ref, z_new) -> dict:
    """The refit's moves: the closure's `_compare` on theta_C and on theta_T after t0; R per set, the larger."""
    c = _compare(theta_C_log(pm, z_ref), theta_C_log(pm, z_new))
    t = _compare(theta_T_log(pm, z_ref), theta_T_log(pm, z_new))
    return {"theta_C": c, "theta_T": t, "R": {s: max(c["R"][s], t["R"][s]) for s in QUANTITY_SETS}}


def delta_moves(pm, z_ref, z_new) -> dict:
    """Each effect's move (reported, never flagged): before and after in z (delta = log m), the move, and its ratio."""
    out = {}
    for k, c in enumerate(pm.coords):
        if c.is_effect:
            a, b = float(z_ref[k]), float(z_new[k])
            out[c.name] = {"before": a, "after": b, "move": b - a, "ratio": math.exp(b - a), "m_before": math.exp(a),
                           "m_after": math.exp(b), "pinned": c.role == "fixed"}
    return out


# ------------------------------------------------------------------------------------- objectives and derivatives
def shared_objectives(pm, config) -> dict:
    """Each cohort's compiled objective for the model's map, by label (the JointObjective's own: inert boxes, the arm's
    segmented on the window), reusable by every JointObjective on the same cohorts."""
    jo = JointObjective(pm, numerics=config.numerics, grid=config.grid, exceptions=config.exceptions)
    return dict(zip(pm.labels, jo.objectives))


def cohort_derivatives(pm, z, j, objective, config) -> dict:
    """Cohort j's terms, G and H over its own inputs at z, on its own objective (step 1)."""
    x = pm.cohort_inputs(np.asarray(z, float), j)
    if pm.slots[j]:
        return IL.segmented_terms_and_derivatives(pm.cohorts[j], x, config, window=pm.window, slots=pm.slots[j],
                                                  evaluator=objective.evaluator)
    return IL.evaluator_terms_and_derivatives(objective.evaluator, x)


def without_index(design, j, index):
    """The design with data row `index` (0-based) removed from cohort j; the other cohort is the same object."""
    lab = LABELS[j]
    return dataclasses.replace(design, **{lab: IL.without_row(getattr(design, lab), int(index))})


def _cohort_objective(cohort, slots, window, config):
    if slots:
        return SegmentedCohortObjective(cohort, numerics=config.numerics, grid=config.grid, window=window, slots=slots,
                                        box={p: INERT_BOX for p in SR_NAMES + tuple(slots)},
                                        exceptions=config.exceptions)
    return CohortObjective(cohort, numerics=config.numerics, grid=config.grid, box={p: INERT_BOX for p in SR_NAMES},
                           exceptions=config.exceptions)


def reduced_objective(pm_red, config, shared, j):
    """The reduced pair's JointObjective: cohort j's objective built on its reduced cohort, the other cohort's compiled
    one (`shared`) reused when it was built on the same cohort object."""
    objs = {}
    for k, lab in enumerate(pm_red.labels):
        o = (shared or {}).get(lab)
        if k != j and o is not None and o.evaluator.cohort is pm_red.cohorts[k]:
            objs[lab] = o
        else:
            objs[lab] = _cohort_objective(pm_red.cohorts[k], pm_red.slots[k], pm_red.window, config)
    return JointObjective(pm_red, numerics=config.numerics, grid=config.grid, exceptions=config.exceptions,
                          objectives=objs)


# --------------------------------------------------------------------------------------------------- the refits
def _failed(ex, c0) -> dict:
    return {"status": "failed", "reason": f"{type(ex).__name__}: {str(ex)[:300]}", "z": None,
            "cpu_s": time.process_time() - c0}


def _record(r, c0, **extra) -> dict:
    ok = r.get("status") == "ok" and r.get("z_hat") is not None
    return {"status": "ok" if ok else "failed", "reason": None if ok else r.get("status"),
            "z": np.asarray(r["z_hat"], float) if ok else None, "loglik_stage": r.get("loglik"),
            "plateau": r.get("plateau"), "cpu_s": time.process_time() - c0, **extra}


def refit_joint_mle(pm_red, config, obj) -> dict:
    """The joint MLE stage on the reduced pair from the standard start (STANDARD_START)."""
    c0 = time.process_time()
    try:
        start = W._joint_start(pm_red, W._Frame(pm_red), config)
        r = W.joint_mle_stage(pm_red, config, z0=start["z0"], z_alt=start["z_seed"], obj=obj)
    except Exception as ex:  # noqa: BLE001 -- a failed refit is a result, never a silent "no flag"
        return _failed(ex, c0)
    return _record(r, c0, start={"z0": dict(start["z0"]), "z_seed": dict(start["z_seed"])})


def refit_warm(pm_red, config, obj, z_hat) -> dict:
    """The walker's bounded L-BFGS-B (`joint_mle_stage`, the MLE stage's options) on the reduced pair from theta-hat."""
    c0 = time.process_time()
    try:
        z0 = {pm_red.coords[k].name: float(z_hat[k]) for k in W._Frame(pm_red).free}
        r = W.joint_mle_stage(pm_red, config, z0=z0, obj=obj)
    except Exception as ex:  # noqa: BLE001 -- recorded; the other start may still stand
        return _failed(ex, c0)
    return _record(r, c0)


def drop_refit(design, config, pm, name, j, index, z_hat, *, theta_C, shared, rule) -> dict:
    """Step 3 and 4 for one drop: both refits of the reported model without cohort j's row `index`, the better one by
    the reduced objective at the exact z, its moves, gain and labels."""
    pm_red = model_map(without_index(design, j, index), name, theta_C=theta_C)
    obj = reduced_objective(pm_red, config, shared, j)
    refits = {"joint_mle": refit_joint_mle(pm_red, config, obj), "warm": refit_warm(pm_red, config, obj, z_hat)}
    out = {"refits": {k: {kk: (dict(zip(pm.names, v.tolist())) if kk == "z" and v is not None else v)
                          for kk, v in r.items()} for k, r in refits.items()}}
    ok = {k: r["z"] for k, r in refits.items() if r["status"] == "ok"}
    if not ok:
        return out
    ll_ref = S.ll_at(obj, z_hat)[0]
    by = {k: S.ll_at(obj, z)[0] for k, z in ok.items()}
    fin = {k: v for k, v in by.items() if math.isfinite(v)}
    if "joint_mle" in fin and not ("warm" in fin and fin["warm"] > fin["joint_mle"] + WARM_GAIN_TOL):
        start = "joint_mle"
    elif fin:
        start = max(fin, key=fin.get)
    else:
        start = "joint_mle" if "joint_mle" in ok else "warm"
    mv = moved(pm, z_hat, ok[start])
    gain = by[start] - ll_ref
    labels = {s: label(mv["R"][s], gain, ratio=rule["ratio"], delta_total_nats=rule["delta_total_nats"],
                       fail_nats=rule["fail_nats"]) for s in QUANTITY_SETS}
    out.update(start=start, moved=mv, gain=gain, ll_ref=ll_ref, ll_new=by[start], ll_by_start=by, labels=labels,
               delta_moves=delta_moves(pm, z_hat, ok[start]), n_reduced=int(pm_red.cohorts[j].n))
    return out


# ------------------------------------------------------------------------------------------------------ the check
def _block(lab, name, rule) -> dict:
    b = {k: None for k in LEVERAGE_FIELDS}
    b.update(cohort=lab, check_version=CHECK_VERSION, model=name, status="not run", flag=False, rule=dict(rule),
             standard_start=STANDARD_START)
    return b


def _hessian_record(pm, inf) -> dict:
    hes = {k: inf[k] for k in ("eigenvalues", "min_eigenvalue", "min_relative", "n_negative", "condition", "n_cut",
                               "n_kept", "rel_cut")}
    hes["free"] = {c.name: bool(inf["free"][k]) for k, c in enumerate(pm.coords)}
    hes["source"] = "finite_difference per cohort over its own inputs, joined through A (sum_k A_k^T H_k A_k)"
    return hes


def _cohort_block(blk, design, config, pm, name, j, z_hat, td, H_z, *, theta_C, shared, rule) -> None:
    co = pm.cohorts[j]
    ages, events = np.asarray(co.ages, float), np.asarray(co.events, int)
    terms = np.asarray(td["terms"], float)
    if terms.size != ages.size:
        raise RuntimeError(f"the {blk['cohort']}'s terms ({terms.size}) do not keep its rows ({ages.size})")
    blk["n"] = int(ages.size)
    blk["gap_sd"] = gap_sd(ages, events)
    blk["share"] = share(terms, ages, events)
    ci = cohort_influence(pm, z_hat, j, td["G"], H_z, set_name=rule["quantities"])
    inf = ci["influence"]
    hes = _hessian_record(pm, inf)
    if inf["n_kept"] == 0 or ci["rank"] is None:
        blk.update(status="not_assessable", influence={"hessian": hes},
                   reason="no information direction survives the cut on the free coordinates: the influence ranking "
                          "is empty, so no individual can be named")
        return
    r = ci["rank"]
    top = int(r["top"])
    sh = ci["shift"]

    def who(i):
        return {"index": int(i), "row": int(i) + 1, "age": float(ages[i]), "event": int(events[i]),
                "score": float(r["score"][i]),
                "shift": {th: {q: float(sh[th][q][i]) for q in QUANTITIES} for th in ("theta_C", "theta_T")}}
    blk.update(index=top, row=top + 1, age=float(ages[top]), event=int(events[top]))
    blk["influence"] = {"set": rule["quantities"], "score": float(r["score"][top]), "n_tied_top": int(r["n_tied"]),
                        "top": who(top), "median": who(int(r["median"])), "hessian": hes}
    dr = drop_refit(design, config, pm, name, j, top, z_hat, theta_C=theta_C, shared=shared, rule=rule)
    blk["refits"] = dr["refits"]
    if "labels" not in dr:
        why = "; ".join(f"{k}: {v.get('reason')}" for k, v in dr["refits"].items())
        blk.update(status="failed", label="failed", flag=False, reason=f"both refits failed: {why}")
        return
    lab = dr["labels"][rule["quantities"]]
    blk.update(refit_from=dr["start"], moved=dr["moved"], gain_nats=dr["gain"], ll_ref=dr["ll_ref"],
               ll_new=dr["ll_new"], ll_by_start=dr["ll_by_start"], labels=dr["labels"], label=lab, flag=lab == "flag",
               delta_moves=dr["delta_moves"], n_reduced=dr["n_reduced"], status="ok")
    if lab == "failed":
        g = dr["gain"]
        blk.update(status="failed",
                   reason=("a non-finite ratio or log-likelihood" if not math.isfinite(g) else
                           f"the best refit without row {top + 1} ended {-g:.3g} nats below theta-hat on the reduced "
                           f"pair's own objective: the optimiser stopped short, so the move is not a measurement"))


def comparison_leverage(design, config, models, decision, *, theta_C=None, rule=None) -> dict:
    """X's 003f check on each cohort of the comparison, in the reported model (module docstring). `models`: the
    family's records by name (each with its fitted z by name); `decision`: the Decision (or its dict, or None);
    `theta_C`: fixed mode's held theta_C. Returns {"control": block, "arm": block}. Never raises."""
    from sraging.leverage_rule import RULE
    rule = dict(RULE if rule is None else rule)
    c_setup = time.process_time()
    name = None
    try:
        name = reported_model(design, decision)
    except Exception as ex:  # noqa: BLE001
        blocks = {lab: _block(lab, None, rule) for lab in LABELS}
        for b in blocks.values():
            b.update(status="failed", reason=f"no reported model: {type(ex).__name__}: {str(ex)[:300]}")
        return blocks
    blocks = {lab: _block(lab, name, rule) for lab in LABELS}
    rec = (models or {}).get(name)
    if rec is None or rec.get("status") != "ok":
        why = (f"the reported model {name!r} was not fitted" if rec is None
               else f"the reported model {name!r} has status {rec.get('status')!r}")
        for b in blocks.values():
            b.update(status="not run", reason=why)
        return blocks
    fixed = theta_C is not None
    if fixed:
        blocks["control"].update(status="not run", reason=FIXED_CONTROL)
    todo = [j for j, lab in enumerate(LABELS) if not (fixed and lab == "control")]
    try:
        zd = rec.get("z")
        if not isinstance(zd, Mapping):
            raise ValueError(f"the reported model {name!r} carries no fitted z by name")
        pm = model_map(design, name, theta_C=theta_C)
        z_hat = np.array([float(zd[c.name]) for c in pm.coords])
        shared = shared_objectives(pm, config)
        need = range(len(LABELS)) if not fixed else todo     # fixed: the control's rows read only the fixed theta_C
        tds = {LABELS[j]: cohort_derivatives(pm, z_hat, j, shared[LABELS[j]], config) for j in need}
        H_z = joint_hessian(pm, {lab: td["H"] for lab, td in tds.items()})
        g_z = sum(cohort_matrix(pm, LABELS.index(lab)).T @ np.asarray(td["gradient"], float)
                  for lab, td in tds.items())
        free = [k for k, c in enumerate(pm.coords) if c.role != "fixed"]
        at_hat = {"gradient": {c.name: float(g_z[k]) for k, c in enumerate(pm.coords)},
                  "free_gradient_norm": float(np.linalg.norm(g_z[free])) if free else 0.0}
    except Exception as ex:  # noqa: BLE001 -- recorded; the comparison is untouched
        setup = time.process_time() - c_setup
        for j in todo:
            blocks[LABELS[j]].update(status="failed", reason=f"{type(ex).__name__}: {str(ex)[:300]}",
                                     setup_cpu_s=setup)
        return blocks
    setup = time.process_time() - c_setup
    for b in blocks.values():
        b["setup_cpu_s"] = setup
    if not free:
        for j in todo:
            blocks[LABELS[j]].update(status="not run", reason=f"the reported model {name!r} has no free coordinate "
                                                              f"(fixed mode's null at theta_C): nothing to refit")
        return blocks
    for j in todo:
        blk = blocks[LABELS[j]]
        c0 = time.process_time()
        blk["at_theta_hat"] = at_hat
        try:
            _cohort_block(blk, design, config, pm, name, j, z_hat, tds[LABELS[j]], H_z, theta_C=theta_C,
                          shared=shared, rule=rule)
        except Exception as ex:  # noqa: BLE001 -- recorded; the comparison is untouched
            blk.update(status="failed", flag=False, reason=f"{type(ex).__name__}: {str(ex)[:300]}")
        finally:
            blk["cpu_s"] = time.process_time() - c0
    return blocks
